// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, DecodedContainer, ImageDim, IrModule, IrOp, IsaLifterSlot, RegisterContract,
    ResourceBinding, ResourceKind, ResourceRef, ShaderStage, WaveSize,
};

use crate::decoder::{DecodedProgram, Gfx10InstKind, decode_program};
use crate::descriptor_track::{DescriptorFetchKind, find_descriptor_fetch_pcs};
use crate::opcodes::{
    SOPP_OP_ENDPGM, VOP_ADD_CO_CI_U32, VOP_CNDMASK_B32, VOP_FMAC_F32, VOP_MAX_F32, VOP_MOV_B32,
    VOP_NOP, VOP_READFIRSTLANE_B32, VOP_SUB_CO_CI_U32, VOP_SUBREV_CO_CI_U32, VOP1_BASE,
    VOP3_ADD_CO_U32, VOP3_BCNT_U32_B32, VOP3_FMA_F32, VOP3_LSHLREV_B64, VOP3_MBCNT_HI_U32_B32,
    VOP3_MBCNT_LO_U32_B32, VOP3_MED3_F32, VOP3_MUL_HI_I32, VOP3_MUL_HI_U32, VOP3_MUL_LO_U32,
    VOP3_PACK_B32_F16, VOP3_READLANE_B32, VOP3_SUB_CO_U32, VOP3_SUBREV_CO_U32, VOP3_WRITELANE_B32,
    VOP3P_DOT2_I32_I16, VOP3P_FMA_MIX_F32, VOP3P_PK_ADD_F16, VOP3P_PK_FMA_F16, VOP3P_PK_MUL_F16,
};
use crate::operand::{
    SMEM_SOFFSET_NULL, SRC_DPP8_FI0, SRC_DPP8_FI1, SRC_DPP16, SRC_LITERAL, SRC_SDWA, SrcOperand,
};
use crate::register;
use crate::vop_arity::{vop_src_count, vop3p_src_count};
use crate::wave_detect::detect_effective_wave_size;

const SRC_SGPR0: u16 = 0;
const SRC_EXEC_HI: u16 = 127;
const SRC_VGPR0: u16 = 256;
const SRC_VGPR1: u16 = 257;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn vop1(op_offset: u8, vdst: u8, src0: u16) -> u32 {
    (0x3Fu32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op_offset) << 9)
        | u32::from(src0 & 0x1FF)
}

fn vop3(op: u16, vdst: u8, clamp: bool, s0: u16, s1: u16, s2: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | u32::from(vdst);
    let w1 = (u32::from(s2 & 0x1FF) << 18) | (u32::from(s1 & 0x1FF) << 9) | u32::from(s0 & 0x1FF);
    [w0, w1]
}

fn vop3p(op: u8, vdst: u8, s0: u16, s1: u16, s2: u16) -> [u32; 2] {
    let w0 = (0x33u32 << 26) | (u32::from(op & 0x7F) << 16) | u32::from(vdst);
    let w1 = (u32::from(s2 & 0x1FF) << 18) | (u32::from(s1 & 0x1FF) << 9) | u32::from(s0 & 0x1FF);
    [w0, w1]
}

fn smem_load_x8(sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (0x03u32 << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    [
        w0,
        (u32::from(SMEM_SOFFSET_NULL) << 25) | (offset & 0x001F_FFFF),
    ]
}

fn mimg(op: u8, dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 1);
    let w1 = (u32::from((srsrc / 4) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

fn decode_words(words: &[u32]) -> DecodedProgram {
    match decode_program(&words_to_bytes(words), WaveSize::Wave32) {
        Ok(program) => program,
        Err(err) => panic!("expected words to decode cleanly, got {err}"),
    }
}

fn lift_compute(words: &[u32]) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 8,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x10u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected compute shader to lift cleanly, got {err}"),
    }
}

fn vop_nop_vop1_op() -> u8 {
    let Ok(op) = u8::try_from(VOP_NOP - VOP1_BASE) else {
        panic!("VOP_NOP offset must fit in u8");
    };
    op
}

fn assert_follows_with_mov(program: &DecodedProgram, first_len: usize, expected_vdst: u8) {
    assert_eq!(program.instructions.len(), 3);
    assert_eq!(program.instructions[0].byte_len, first_len);
    assert_eq!(program.instructions[1].pc, first_len);
    assert!(matches!(
        program.instructions[1].kind,
        Gfx10InstKind::Vop {
            op: VOP_MOV_B32,
            vdst,
            ..
        } if vdst == expected_vdst
    ));
}

#[test]
fn reports_exact_source_counts_across_vopc_vop1_vop2_vop3_and_vop3p() {
    assert_eq!(vop_src_count(VOP_NOP), 0);
    for op in [VOP_MOV_B32, VOP_READFIRSTLANE_B32] {
        assert_eq!(vop_src_count(op), 1);
    }
    for op in 0x164..=0x168 {
        assert_eq!(vop_src_count(op), 2);
    }
    for op in [
        0x01,
        VOP_MAX_F32,
        VOP_FMAC_F32,
        VOP3_MUL_LO_U32,
        VOP3_MUL_HI_U32,
        0x16B,
        VOP3_MUL_HI_I32,
        0x174,
        VOP3_LSHLREV_B64,
        VOP3_ADD_CO_U32,
        VOP3_SUB_CO_U32,
        VOP3_SUBREV_CO_U32,
        VOP3_PACK_B32_F16,
        VOP3_READLANE_B32,
        VOP3_WRITELANE_B32,
        0x362,
        VOP3_BCNT_U32_B32,
        VOP3_MBCNT_LO_U32_B32,
        VOP3_MBCNT_HI_U32_B32,
    ] {
        assert_eq!(vop_src_count(op), 2);
    }
    for op in [
        VOP_CNDMASK_B32,
        VOP_ADD_CO_CI_U32,
        VOP_SUB_CO_CI_U32,
        VOP_SUBREV_CO_CI_U32,
        VOP3_FMA_F32,
        VOP3_MED3_F32,
    ] {
        assert_eq!(vop_src_count(op), 3);
    }
    for op in [0x01, 0x04, 0x05, 0x06, VOP3P_PK_ADD_F16, VOP3P_PK_MUL_F16] {
        assert_eq!(vop3p_src_count(op), 2);
    }
    for op in [VOP3P_PK_FMA_F16, VOP3P_DOT2_I32_I16, VOP3P_FMA_MIX_F32] {
        assert_eq!(vop3p_src_count(op), 3);
    }
}

#[test]
fn v_nop_does_not_read_s0_or_break_s_load_dwordx8_descriptor_tracking() {
    let fetch = smem_load_x8(0, 8, 0x40);
    let nop_vop1 = vop1(0x00, 0, SRC_SGPR0);
    let nop_vop3 = vop3(VOP_NOP, 0, false, SRC_SGPR0, SRC_SGPR0, SRC_SGPR0);
    let load = mimg(0x00, 0xF, 1, 4, 0, 0);
    let words = [
        fetch.as_slice(),
        &[nop_vop1],
        &nop_vop3,
        &load,
        &[sopp(SOPP_OP_ENDPGM, 0)],
    ]
    .concat();

    let program = decode_words(&words);
    for inst in &program.instructions[1..=2] {
        assert!(matches!(
            inst.kind,
            Gfx10InstKind::Vop {
                op: VOP_NOP,
                src0: SrcOperand::Null,
                src1: None,
                src2: None,
                ..
            }
        ));
    }
    let fetches = find_descriptor_fetch_pcs(&program);
    assert_eq!(fetches.get(&0), Some(&DescriptorFetchKind::Resource32));
}

#[test]
fn two_source_vop3_and_vop3p_leave_unused_src2_none_and_preserve_descriptor_tracking() {
    let fetch = smem_load_x8(0, 8, 0x40);
    let max_clamp = vop3(VOP_MAX_F32, 2, true, SRC_VGPR0, SRC_VGPR1, SRC_SGPR0);
    let mov_vop3 = vop3(VOP_MOV_B32, 3, false, SRC_VGPR0, SRC_SGPR0, SRC_SGPR0);
    let pk_add = vop3p(VOP3P_PK_ADD_F16, 4, SRC_VGPR0, SRC_VGPR1, SRC_SGPR0);
    let load = mimg(0x00, 0xF, 1, 8, 0, 0);
    let words = [
        fetch.as_slice(),
        &max_clamp,
        &mov_vop3,
        &pk_add,
        &load,
        &[sopp(SOPP_OP_ENDPGM, 0)],
    ]
    .concat();

    let program = decode_words(&words);
    assert!(matches!(
        program.instructions[1].kind,
        Gfx10InstKind::Vop {
            op: VOP_MAX_F32,
            src0: SrcOperand::Vgpr(0),
            src1: Some(SrcOperand::Vgpr(1)),
            src2: None,
            ..
        }
    ));
    assert!(matches!(
        program.instructions[2].kind,
        Gfx10InstKind::Vop {
            op: VOP_MOV_B32,
            src0: SrcOperand::Vgpr(0),
            src1: None,
            src2: None,
            ..
        }
    ));
    assert!(matches!(
        program.instructions[3].kind,
        Gfx10InstKind::Vop3p {
            op: VOP3P_PK_ADD_F16,
            src0: SrcOperand::Vgpr(0),
            src1: SrcOperand::Vgpr(1),
            src2: None,
            ..
        }
    ));
    let fetches = find_descriptor_fetch_pcs(&program);
    assert_eq!(fetches.get(&0), Some(&DescriptorFetchKind::Resource32));
}

#[test]
fn three_source_vop3_and_vop3p_preserve_src2_and_detect_s0_reads() {
    let fetch = smem_load_x8(0, 8, 0x40);
    let load = mimg(0x00, 0xF, 1, 4, 0, 0);
    for op in [VOP_CNDMASK_B32, VOP3_FMA_F32, VOP3_MED3_F32] {
        let inst = vop3(op, 2, false, SRC_VGPR0, SRC_VGPR1, SRC_SGPR0);
        let words = [fetch.as_slice(), &inst, &load, &[sopp(SOPP_OP_ENDPGM, 0)]].concat();
        let program = decode_words(&words);
        assert!(matches!(
            program.instructions[1].kind,
            Gfx10InstKind::Vop {
                op: decoded_op,
                src2: Some(SrcOperand::Sgpr(0)),
                ..
            } if decoded_op == op
        ));
        assert!(!find_descriptor_fetch_pcs(&program).contains_key(&0));
    }

    let pk_fma = vop3p(VOP3P_PK_FMA_F16, 2, SRC_VGPR0, SRC_VGPR1, SRC_SGPR0);
    let words = [fetch.as_slice(), &pk_fma, &load, &[sopp(SOPP_OP_ENDPGM, 0)]].concat();
    let program = decode_words(&words);
    assert!(matches!(
        program.instructions[1].kind,
        Gfx10InstKind::Vop3p {
            op: VOP3P_PK_FMA_F16,
            src2: Some(SrcOperand::Sgpr(0)),
            ..
        }
    ));
    assert!(!find_descriptor_fetch_pcs(&program).contains_key(&0));
}

#[test]
fn unused_exec_hi_operand_slots_do_not_force_wave64() {
    let nop_exec_hi = vop1(vop_nop_vop1_op(), 0, SRC_EXEC_HI);
    let nop_vop3_exec_hi = vop3(VOP_NOP, 0, false, SRC_EXEC_HI, SRC_EXEC_HI, SRC_EXEC_HI);
    let mov_vop3_exec_hi = vop3(VOP_MOV_B32, 1, false, SRC_VGPR0, SRC_EXEC_HI, SRC_EXEC_HI);
    let max_exec_hi = vop3(VOP_MAX_F32, 2, true, SRC_VGPR0, SRC_VGPR1, SRC_EXEC_HI);
    let pk_add_exec_hi = vop3p(VOP3P_PK_ADD_F16, 3, SRC_VGPR0, SRC_VGPR1, SRC_EXEC_HI);
    let words = [
        [nop_exec_hi].as_slice(),
        &nop_vop3_exec_hi,
        &mov_vop3_exec_hi,
        &max_exec_hi,
        &pk_add_exec_hi,
        &[sopp(SOPP_OP_ENDPGM, 0)],
    ]
    .concat();
    let decoded = decode_words(&words);
    assert_eq!(
        detect_effective_wave_size(&decoded, WaveSize::Wave32),
        WaveSize::Wave32
    );

    let active_vop3 = vop3(VOP_CNDMASK_B32, 2, false, SRC_VGPR0, SRC_VGPR1, SRC_EXEC_HI);
    let active_vop3p = vop3p(VOP3P_PK_FMA_F16, 2, SRC_VGPR0, SRC_VGPR1, SRC_EXEC_HI);
    for pair in [active_vop3, active_vop3p] {
        let prog = decode_words(&[pair[0], pair[1], sopp(SOPP_OP_ENDPGM, 0)]);
        assert_eq!(
            detect_effective_wave_size(&prog, WaveSize::Wave32),
            WaveSize::Wave64
        );
    }
}

#[test]
fn two_source_vop3_and_vop3p_consume_literal_for_unused_src2_without_decoding_operand() {
    let mov = vop1(0x01, 5, SRC_VGPR0);
    let end = sopp(SOPP_OP_ENDPGM, 0);
    let max_lit = 0x1234_5678u32;
    let max = vop3(VOP_MAX_F32, 2, false, SRC_VGPR0, SRC_VGPR1, SRC_LITERAL);
    let max_prog = decode_words(&[max[0], max[1], max_lit, mov, end]);
    assert_follows_with_mov(&max_prog, 12, 5);
    assert!(matches!(
        max_prog.instructions[0].kind,
        Gfx10InstKind::Vop {
            op: VOP_MAX_F32,
            src2: None,
            literal: Some(raw),
            ..
        } if raw == max_lit
    ));

    let pk_lit = 0x8765_4321u32;
    let pk = vop3p(VOP3P_PK_ADD_F16, 3, SRC_VGPR0, SRC_VGPR1, SRC_LITERAL);
    let packed_prog = decode_words(&[pk[0], pk[1], pk_lit, mov, end]);
    assert_follows_with_mov(&packed_prog, 12, 5);
    assert!(matches!(
        packed_prog.instructions[0].kind,
        Gfx10InstKind::Vop3p {
            op: VOP3P_PK_ADD_F16,
            src2: None,
            ..
        }
    ));
}

#[test]
fn three_source_vop3_and_vop3p_consume_literal_for_src2() {
    let mov = vop1(0x01, 5, SRC_VGPR0);
    let end = sopp(SOPP_OP_ENDPGM, 0);
    let fma_lit = 0x3F80_0000u32;
    let fma = vop3(VOP3_FMA_F32, 2, false, SRC_VGPR0, SRC_VGPR1, SRC_LITERAL);
    let fma_prog = decode_words(&[fma[0], fma[1], fma_lit, mov, end]);
    assert_follows_with_mov(&fma_prog, 12, 5);
    assert!(matches!(
        fma_prog.instructions[0].kind,
        Gfx10InstKind::Vop {
            op: VOP3_FMA_F32,
            src2: Some(SrcOperand::Literal(lit)),
            literal: Some(raw),
            ..
        } if lit == fma_lit && raw == fma_lit
    ));

    let pk_lit = 0x3C00_3C00u32;
    let pk_fma = vop3p(VOP3P_PK_FMA_F16, 3, SRC_VGPR0, SRC_VGPR1, SRC_LITERAL);
    let packed_prog = decode_words(&[pk_fma[0], pk_fma[1], pk_lit, mov, end]);
    assert_follows_with_mov(&packed_prog, 12, 5);
    assert!(matches!(
        packed_prog.instructions[0].kind,
        Gfx10InstKind::Vop3p {
            op: VOP3P_PK_FMA_F16,
            src2: Some(SrcOperand::Literal(lit)),
            ..
        } if lit == pk_lit
    ));
}

#[test]
fn v_nop_skips_literal_but_consumes_dpp_and_sdwa_extension_words() {
    let nop_op = vop_nop_vop1_op();
    let mov_next = vop1(0x01, 7, SRC_VGPR0);
    let cases: &[(u16, Option<u32>, usize)] = &[
        (SRC_LITERAL, None, 4),
        (SRC_SDWA, Some(0x0000_0100), 8),
        (SRC_DPP16, Some(0x0000_0100), 8),
        (SRC_DPP8_FI0, Some(0x0000_0100), 8),
        (SRC_DPP8_FI1, Some(0x0000_0100), 8),
    ];
    for &(marker, trailing, expected_len) in cases {
        let mut words = vec![vop1(nop_op, 0, marker)];
        words.extend(trailing);
        words.extend([mov_next, sopp(SOPP_OP_ENDPGM, 0)]);
        let prog = decode_words(&words);
        assert_follows_with_mov(&prog, expected_len, 7);
        assert!(matches!(
            prog.instructions[0].kind,
            Gfx10InstKind::Vop {
                op: VOP_NOP,
                src0: SrcOperand::Null,
                ..
            }
        ));
    }
}

#[test]
fn compute_shader_tracks_three_distinct_image_descriptors_across_v_nop_and_vop3_max() {
    let fetch0 = smem_load_x8(0, 8, 0x40);
    let nop = vop1(0x00, 0, SRC_SGPR0);
    let load_2d = mimg(0x00, 0xF, 1, 4, 0, 0);
    let fetch1 = smem_load_x8(0, 8, 0x80);
    let max_clamp = vop3(VOP_MAX_F32, 4, true, 256 + 4, 256 + 5, SRC_SGPR0);
    let load_3d = mimg(0x00, 0xF, 2, 8, 0, 0);
    let fetch2 = smem_load_x8(0, 8, 0xC0);
    let max_combine = vop3(VOP_MAX_F32, 8, true, 256 + 4, 256 + 8, SRC_SGPR0);
    let store_2d = mimg(0x08, 0xF, 1, 8, 0, 0);

    let words = [
        fetch0.as_slice(),
        &[nop],
        &load_2d,
        &fetch1,
        &max_clamp,
        &load_3d,
        &fetch2,
        &[nop],
        &max_combine,
        &store_2d,
        &[sopp(SOPP_OP_ENDPGM, 0)],
    ]
    .concat();

    let module = lift_compute(&words);
    let image_ops: Vec<(u32, ImageDim, bool)> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(texture_binding),
                dim,
                ..
            } => Some((texture_binding, dim, false)),
            IrOp::ImageStore {
                texture: ResourceRef::Binding(texture_binding),
                dim,
                ..
            } => Some((texture_binding, dim, true)),
            _ => None,
        })
        .collect();
    assert_eq!(
        image_ops,
        vec![
            (2, ImageDim::D2, false),
            (4, ImageDim::D3, false),
            (6, ImageDim::D2, true),
        ]
    );
    assert_eq!(
        module.bindings,
        vec![
            ResourceBinding::new(1, 2, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(1, 4, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(3, 6, ResourceKind::StorageTexture, BindingCount::Fixed(1)),
        ]
    );
}
