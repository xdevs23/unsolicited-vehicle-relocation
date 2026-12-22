// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IrModule, IsaLifterSlot, RegisterContract, ShaderError, ShaderStage,
    UserSgprLayout, WaveSize,
};

use crate::cfg_scalar_effects::inst_scalar_effects;
use crate::cfg_scalar_liveness::{BIT_SCC, BIT_VCC_LO};
use crate::decoder::{Gfx10InstKind, decode_program};
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, VOP_ADD_F16, VOP_ADD_F32, VOP_ADD_NC_U32, VOP_CNDMASK_B32,
    VOP_CVT_F32_F64, VOP_CVT_F64_F32, VOP_MOV_B32, VOP_MOVRELD_B32, VOP_MOVRELS_B32,
    VOP_MOVRELSD_B32, VOP_READFIRSTLANE_B32, VOP_SUB_NC_U32, VOP_SUBREV_NC_U32, VOP_SWAP_B32,
};
use crate::operand::SdwaDstUnused::{Pad, Preserve, Sext};
use crate::operand::SdwaSel::{Byte0, Byte1, Byte2, Byte3, Dword, Word0, Word1};
use crate::operand::{OutputModifier, SRC_SDWA, ScalarDst, SdwaDstUnused, SdwaSel, SrcOperand};
use crate::program_scan::program_writes_exec;
use crate::register;
use crate::tests_cfg_long_jump::vop2;
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sopp, vop1};
use crate::tests_inline_samplers::{sop1_lit, words_to_bytes};
use crate::tests_ir_eval::{f32_to_f16, vop1_mov_lit};
use crate::tests_wave_eval::eval_wave;

const VOPC_LT_F64: u8 = 0x21;
const VOPC_EQ_U16: u8 = 0xAA;
const VOPC_LT_U32: u8 = 0xC1;
const VOPCX_LT_U32: u8 = 0xD1;
const SDST_VCC_LO: u8 = 106;
const SDST_EXEC_LO: u8 = 126;

const fn sel_bits(sel: SdwaSel) -> u8 {
    match sel {
        Byte0 => 0,
        Byte1 => 1,
        Byte2 => 2,
        Byte3 => 3,
        Word0 => 4,
        Word1 => 5,
        Dword => 6,
    }
}

const fn unused_bits(unused: SdwaDstUnused) -> u8 {
    match unused {
        Pad => 0,
        Sext => 1,
        Preserve => 2,
    }
}

const fn omod_bits(omod: OutputModifier) -> u32 {
    match omod {
        OutputModifier::None => 0,
        OutputModifier::Mul2 => 1,
        OutputModifier::Mul4 => 2,
        OutputModifier::Div2 => 3,
    }
}

#[derive(Clone, Copy)]
struct SrcSpec(u32);

impl SrcSpec {
    const fn sext(self) -> Self {
        Self(self.0 | (1 << 3))
    }

    fn mods(self, abs: bool, neg: bool) -> Self {
        Self(self.0 | (u32::from(neg) << 4) | (u32::from(abs) << 5))
    }
}

fn vg(sel: SdwaSel) -> SrcSpec {
    SrcSpec(u32::from(sel_bits(sel)))
}

fn sg(sel: SdwaSel) -> SrcSpec {
    SrcSpec(u32::from(sel_bits(sel)) | (1 << 7))
}

fn sdwa_raw(src0: u8, dst_sel: u8, dst_unused: u8, s0: SrcSpec, s1: SrcSpec) -> u32 {
    u32::from(src0)
        | (u32::from(dst_sel & 0x7) << 8)
        | (u32::from(dst_unused & 0x3) << 11)
        | (s0.0 << 16)
        | (s1.0 << 24)
}

fn sdwa_word(
    src0: u8,
    dst_sel: SdwaSel,
    dst_unused: SdwaDstUnused,
    clamp: bool,
    omod: OutputModifier,
    s0: SrcSpec,
    s1: SrcSpec,
) -> u32 {
    sdwa_raw(src0, sel_bits(dst_sel), unused_bits(dst_unused), s0, s1)
        | (u32::from(clamp) << 13)
        | (omod_bits(omod) << 14)
}

fn sdwa(src0: u8, dst_sel: SdwaSel, dst_unused: SdwaDstUnused, s0: SrcSpec, s1: SrcSpec) -> u32 {
    sdwa_raw(src0, sel_bits(dst_sel), unused_bits(dst_unused), s0, s1)
}

fn sdwa_dw(src0: u8, s0: SrcSpec, s1: SrcSpec) -> u32 {
    sdwa(src0, Dword, Pad, s0, s1)
}

fn sdwa_mov(src0: u8, dst_sel: SdwaSel, dst_unused: SdwaDstUnused, s0: SrcSpec) -> u32 {
    sdwa(src0, dst_sel, dst_unused, s0, vg(Dword))
}

fn sdwab(src0: u8, sd: bool, sdst: u8, s0: SrcSpec, s1: SrcSpec) -> u32 {
    u32::from(src0)
        | (u32::from(sdst & 0x7F) << 8)
        | (u32::from(sd) << 15)
        | (s0.0 << 16)
        | (s1.0 << 24)
}

fn vopc(op: u8, src0: u16, src1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(src1) << 9) | u32::from(src0 & 0x1FF)
}

fn sop1_mov_lit(sdst: u8, lit: u32) -> [u32; 2] {
    sop1_lit(SOP1_OP_MOV_B32, sdst, lit)
}

fn push_vop2_store(words: &mut Vec<u32>, op: u16, vdst: u8, src1: u8, ctrl: u32, off: u16) {
    words.extend_from_slice(&[vop2(op, vdst, src1, SRC_SDWA), ctrl]);
    words.extend_from_slice(&mubuf_store_dword(vdst, off));
}

fn push_sgpr_store(words: &mut Vec<u32>, vdst: u8, sgpr: u8, off: u16) {
    words.push(vop1(VOP_MOV_B32, vdst, u16::from(sgpr)));
    words.extend_from_slice(&mubuf_store_dword(vdst, off));
}

fn try_lift_compute(words: &[u32], wave_size: WaveSize) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 10,
            input_vgpr_count: 3,
            wave_size,
            workgroup_size: [wave_size.lanes(), 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x66u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, None)
}

#[test]
fn lowers_integer_sdwa_bytes_words_sext_scalar_operands_and_unsigned_clamp() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(1, 0x12F0_3456));
    words.extend_from_slice(&vop1_mov_lit(10, 0xFFFF_FFFE));
    words.extend_from_slice(&vop1_mov_lit(11, 3));
    words.extend_from_slice(&sop1_mov_lit(12, 0xAABB_CCDD));
    words.extend_from_slice(&sop1_mov_lit(13, 0x0002_0005));

    let cl = |src0, s0, s1| sdwa_word(src0, Dword, Pad, true, OutputModifier::None, s0, s1);
    let (add, sub, subr) = (VOP_ADD_NC_U32, VOP_SUB_NC_U32, VOP_SUBREV_NC_U32);
    let cases = [
        (add, 1u8, sdwa_dw(1, vg(Byte2), vg(Byte3)), 0xF0 + 0x12),
        (add, 1, sdwa_dw(1, vg(Word0), vg(Word1)), 0x3456 + 0x12F0),
        (
            add,
            1,
            sdwa_dw(1, vg(Byte2).sext(), vg(Byte0)),
            (-16i32).cast_unsigned().wrapping_add(0x56),
        ),
        (add, 13, sdwa_dw(12, sg(Byte1), sg(Word1)), 0xCC + 0x0002),
        (add, 132, sdwa_dw(1, vg(Byte1), sg(Dword)), 0x34 + 4),
        (add, 132, cl(1, vg(Byte0), sg(Dword)), 0x56 + 4),
        (add, 133, cl(10, vg(Dword), sg(Dword)), u32::MAX),
        (sub, 138, cl(11, vg(Dword), sg(Dword)), 0),
        (subr, 11, cl(138, sg(Dword), vg(Dword)), 0),
        (sub, 131, cl(138, sg(Dword), sg(Dword)), 7),
    ];
    for (idx, (op, src1, ctrl, _)) in cases.iter().enumerate() {
        let vdst = 16 + u8::try_from(idx).unwrap_or(0);
        push_vop2_store(
            &mut words,
            *op,
            vdst,
            *src1,
            *ctrl,
            u16::try_from(idx * 4).unwrap_or(0),
        );
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    let stores = eval_wave(&module, u64::from(u32::MAX), [0, 0, 0]);
    for (idx, (_, _, _, expected)) in cases.iter().enumerate() {
        let off = u32::try_from(idx * 4).unwrap_or(0);
        assert_eq!(stores[&off][0], *expected);
    }
}

#[test]
fn lowers_v_mov_b32_sdwa_sext_dst_unused_modes_and_exec_masking() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(1, 0x0085_807F));
    let mov_cases = [
        (sdwa_mov(1, Dword, Pad, vg(Byte2).sext()), 0xFFFF_FF85),
        (sdwa_mov(1, Byte1, Pad, vg(Byte2)), 0x0000_8500),
        (sdwa_mov(1, Byte1, Sext, vg(Byte2)), 0xFFFF_8500),
        (sdwa_mov(1, Byte1, Preserve, vg(Byte2)), 0xAABB_85DD),
        (sdwa_mov(1, Word1, Pad, vg(Word0)), 0x807F_0000),
        (sdwa_mov(1, Word1, Sext, vg(Word0)), 0x807F_0000),
        (sdwa_mov(1, Word1, Preserve, vg(Word0)), 0x807F_CCDD),
    ];
    for (idx, (ctrl, _)) in mov_cases.iter().enumerate() {
        let vdst = 2 + u8::try_from(idx).unwrap_or(0);
        let off = u16::try_from(idx * 4).unwrap_or(0);
        words.extend_from_slice(&vop1_mov_lit(vdst, 0xAABB_CCDD));
        words.extend_from_slice(&[vop1(VOP_MOV_B32, vdst, SRC_SDWA), *ctrl]);
        words.extend_from_slice(&mubuf_store_dword(vdst, off));
    }

    words.extend_from_slice(&vop1_mov_lit(9, 0x1122_3344));
    words.extend_from_slice(&sop1_mov_lit(SDST_EXEC_LO, 0x0000_0005));
    words.extend_from_slice(&[
        vop1(VOP_MOV_B32, 9, SRC_SDWA),
        sdwa_mov(1, Byte1, Pad, vg(Byte2)),
    ]);
    words.extend_from_slice(&sop1_mov_lit(SDST_EXEC_LO, u32::MAX));
    words.extend_from_slice(&mubuf_store_dword(9, 28));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    let stores = eval_wave(&module, u64::from(u32::MAX), [0, 0, 0]);
    for (idx, (_, expected)) in mov_cases.iter().enumerate() {
        let off = u32::try_from(idx * 4).unwrap_or(0);
        assert_eq!(stores[&off][0], *expected);
    }
    assert_eq!(
        &stores[&28][..4],
        &[0x8500, 0x1122_3344, 0x8500, 0x1122_3344]
    );
}

#[test]
fn lowers_float_f32_and_f16_sdwa_modifiers_inline_f16_and_cndmask() {
    let mut words = Vec::new();
    let f32_mods = sdwa_word(
        1,
        Dword,
        Pad,
        true,
        OutputModifier::Mul2,
        vg(Dword).mods(true, true),
        vg(Dword).mods(true, false),
    );
    words.extend_from_slice(&vop1_mov_lit(1, 0.25_f32.to_bits()));
    words.extend_from_slice(&vop1_mov_lit(2, (-0.5_f32).to_bits()));
    push_vop2_store(&mut words, VOP_ADD_F32, 3, 2, f32_mods, 0);

    words.extend_from_slice(&vop1_mov_lit(4, 2.0_f32.to_bits()));
    push_vop2_store(&mut words, VOP_ADD_F32, 5, 4, f32_mods, 4);

    let packed_f16 = (u32::from(f32_to_f16(1.5)) << 16) | u32::from(f32_to_f16(2.25));
    words.extend_from_slice(&vop1_mov_lit(6, packed_f16));
    words.extend_from_slice(&vop1_mov_lit(7, 0x0000_BEEF));
    let f16_add = sdwa(6, Word1, Preserve, vg(Word1), vg(Word0));
    push_vop2_store(&mut words, VOP_ADD_F16, 7, 6, f16_add, 8);

    words.extend_from_slice(&vop1_mov_lit(8, 0xDEAD_0000));
    let f16_imm = sdwa(242, Word0, Preserve, sg(Word0), vg(Word1));
    push_vop2_store(&mut words, VOP_ADD_F16, 8, 6, f16_imm, 12);

    words.extend_from_slice(&vop1_mov_lit(9, 0x1122_3344));
    words.extend_from_slice(&vop1_mov_lit(10, 0xAABB_CCDD));
    words.extend_from_slice(&sop1_mov_lit(SDST_VCC_LO, 0x5500_0005));
    let cnd_v = sdwa_dw(9, vg(Byte0), vg(Byte2));
    push_vop2_store(&mut words, VOP_CNDMASK_B32, 11, 10, cnd_v, 16);
    let cnd_s = sdwa_dw(9, vg(Byte0), sg(Byte3));
    push_vop2_store(&mut words, VOP_CNDMASK_B32, 12, SDST_VCC_LO, cnd_s, 20);
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    let stores = eval_wave(&module, u64::from(u32::MAX), [0, 0, 0]);
    assert_eq!(stores[&0][0], 0.5_f32.to_bits());
    assert_eq!(stores[&4][0], 1.0_f32.to_bits());
    assert_eq!(stores[&8][0], (u32::from(f32_to_f16(3.75)) << 16) | 0xBEEF);
    assert_eq!(stores[&12][0], 0xDEAD_0000 | u32::from(f32_to_f16(2.5)));
    assert_eq!(&stores[&16][..4], &[0xBB, 0x44, 0xBB, 0x44]);
    assert_eq!(&stores[&20][..4], &[0x55, 0x44, 0x55, 0x44]);
}

#[test]
fn lowers_vopc_sdwab_wave32_wave64_u16_inline_f16_and_exec() {
    let mut words = Vec::new();
    words.extend_from_slice(&sop1_mov_lit(60, 4));
    words.extend_from_slice(&sop1_mov_lit(20, 3));
    words.extend_from_slice(&sop1_mov_lit(SDST_VCC_LO, 0xCAFE_BABE));
    words.extend_from_slice(&[
        vop1(VOP_MOV_B32, 2, SRC_SDWA),
        sdwa_mov(0, Byte2, Pad, vg(Byte0)),
    ]);

    words.extend_from_slice(&[
        vopc(VOPC_LT_U32, SRC_SDWA, 2),
        sdwab(60, true, 0, sg(Dword), vg(Byte2)),
    ]);
    push_sgpr_store(&mut words, 3, 0, 0);
    push_sgpr_store(&mut words, 4, SDST_VCC_LO, 4);

    words.extend_from_slice(&[
        vopc(VOPC_LT_U32, SRC_SDWA, 20),
        sdwab(0, false, 5, vg(Byte0), sg(Dword)),
    ]);
    push_sgpr_store(&mut words, 5, SDST_VCC_LO, 8);

    words.extend_from_slice(&vop1_mov_lit(7, 0x3C00_3F80));
    words.extend_from_slice(&[
        vopc(VOPC_EQ_U16, SRC_SDWA, 7),
        sdwab(242, true, 16, sg(Word0), vg(Word1)),
    ]);
    push_sgpr_store(&mut words, 8, 16, 16);
    words.extend_from_slice(&[
        vopc(VOPC_EQ_U16, SRC_SDWA, 7),
        sdwab(242, true, 17, sg(Word0), vg(Word0)),
    ]);
    push_sgpr_store(&mut words, 9, 17, 20);

    words.extend_from_slice(&vop1_mov_lit(6, 0xAAAA_0000));
    words.extend_from_slice(&[
        vopc(VOPCX_LT_U32, SRC_SDWA, 20),
        sdwab(0, true, 0, vg(Byte0), sg(Dword)),
    ]);
    words.extend_from_slice(&vop1_mov_lit(6, 0xBBBB_1111));
    words.extend_from_slice(&sop1_mov_lit(SDST_EXEC_LO, u32::MAX));
    words.extend_from_slice(&mubuf_store_dword(6, 12));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    let stores = eval_wave(&module, u64::from(u32::MAX), [0, 0, 0]);
    assert_eq!(stores[&0][0], !0x1Fu32);
    assert_eq!(stores[&4][0], 0xCAFE_BABE);
    assert_eq!(stores[&8][0], 0x7u32);
    assert_eq!(
        &stores[&12][..4],
        &[0xBBBB_1111, 0xBBBB_1111, 0xBBBB_1111, 0xAAAA_0000]
    );
    assert_eq!(stores[&16][0], u32::MAX);
    assert_eq!(stores[&20][0], 0);

    let mut w64 = Vec::new();
    w64.extend_from_slice(&sop1_mov_lit(20, 35));
    w64.extend_from_slice(&[
        vopc(VOPC_LT_U32, SRC_SDWA, 20),
        sdwab(0, true, 0, vg(Byte0), sg(Dword)),
    ]);
    push_sgpr_store(&mut w64, 3, 0, 0);
    push_sgpr_store(&mut w64, 4, 1, 4);
    w64.push(sopp(SOPP_OP_ENDPGM, 0));
    let mod64 = lift_compute(&w64, WaveSize::Wave64);
    let s64 = eval_wave(&mod64, u64::MAX, [0, 0, 0]);
    assert_eq!(s64[&0][0], u32::MAX);
    assert_eq!(s64[&4][0], 0x7u32);

    let exec_sdwab = [
        vopc(VOPC_LT_U32, SRC_SDWA, 1),
        sdwab(0, true, SDST_EXEC_LO, vg(Dword), vg(Dword)),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let Ok(exec_prog) = decode_program(&words_to_bytes(&exec_sdwab), WaveSize::Wave64) else {
        panic!("SDWAB sdst=EXEC must decode");
    };
    assert!(program_writes_exec(&exec_prog));
}

#[test]
fn rejects_invalid_sdwa_selectors_scalar_codes_and_unsupported_ops() {
    let ok = vg(Dword);
    let bad_sel = SrcSpec(7);
    let end = sopp(SOPP_OP_ENDPGM, 0);
    let mov = vop1(VOP_MOV_B32, 1, SRC_SDWA);
    let add = |s1| vop2(VOP_ADD_NC_U32, 1, s1, SRC_SDWA);
    let bad_lift = [
        [mov, sdwa_mov(0, Dword, Pad, bad_sel), end],
        [add(0), sdwa_dw(0, ok, bad_sel), end],
        [mov, sdwa_raw(0, 7, 0, ok, ok), end],
        [mov, sdwa_raw(0, 6, 3, ok, ok), end],
        [
            vopc(VOPC_LT_F64, SRC_SDWA, 1),
            sdwab(0, false, 0, ok, ok),
            end,
        ],
    ];
    for words in bad_lift {
        assert!(matches!(
            try_lift_compute(&words, WaveSize::Wave32),
            Err(ShaderError::UnsupportedInstruction { .. })
        ));
    }
    for op in [
        VOP_CVT_F32_F64,
        VOP_CVT_F64_F32,
        VOP_READFIRSTLANE_B32,
        VOP_SWAP_B32,
        VOP_MOVRELS_B32,
        VOP_MOVRELSD_B32,
        VOP_MOVRELD_B32,
    ] {
        let words = [vop1(op, 1, SRC_SDWA), sdwa_mov(0, Dword, Pad, ok), end];
        assert!(matches!(
            try_lift_compute(&words, WaveSize::Wave32),
            Err(ShaderError::UnsupportedInstruction { .. })
        ));
    }
    let bad_decode = [
        [mov, sdwa_mov(255, Dword, Pad, sg(Dword))],
        [mov, sdwa_mov(254, Dword, Pad, sg(Dword))],
        [mov, sdwa_mov(249, Dword, Pad, sg(Dword))],
        [add(255), sdwa_dw(0, ok, sg(Dword))],
        [add(254), sdwa_dw(0, ok, sg(Dword))],
    ];
    for words in bad_decode {
        assert!(matches!(
            decode_program(&words_to_bytes(&words), WaveSize::Wave32),
            Err(ShaderError::UnsupportedInstruction { .. })
        ));
    }
}

#[test]
fn tracks_scalar_liveness_for_vopc_sdwab_and_sdwa_scalar_operands() {
    let words = [
        vopc(VOPC_LT_U32, SRC_SDWA, 1),
        sdwab(60, true, 0, sg(Dword), vg(Byte2)),
        vop2(VOP_ADD_NC_U32, 2, 20, SRC_SDWA),
        sdwa_dw(1, vg(Dword), sg(Dword)),
        vop2(VOP_ADD_NC_U32, 3, 1, SRC_SDWA),
        sdwa_dw(253, sg(Dword), vg(Dword)),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let Ok(prog) = decode_program(&words_to_bytes(&words), WaveSize::Wave32) else {
        panic!("SDWA liveness program must decode");
    };
    assert!(matches!(
        prog.instructions[0].kind,
        Gfx10InstKind::Vop {
            sdst: Some(ScalarDst::Sgpr(0)),
            src1: Some(SrcOperand::Vgpr(1)),
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[1].kind,
        Gfx10InstKind::Vop {
            src1: Some(SrcOperand::Sgpr(20)),
            ..
        }
    ));
    let vopc_eff = inst_scalar_effects(&prog.instructions[0].kind, WaveSize::Wave32);
    assert!(vopc_eff.reads.contains(60) && vopc_eff.must_writes.contains(0));
    assert!(!vopc_eff.must_writes.contains(BIT_VCC_LO));
    assert!(
        inst_scalar_effects(&prog.instructions[1].kind, WaveSize::Wave32)
            .reads
            .contains(20)
    );
    assert!(
        inst_scalar_effects(&prog.instructions[2].kind, WaveSize::Wave32)
            .reads
            .contains(BIT_SCC)
    );
}
