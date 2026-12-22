// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    ComparePredicate, DecodedContainer, InterpolationMode, IrOp, IrType, IsaLifterSlot,
    RegisterContract, ScalarType, ShaderStage, UnaryOp, UserSgprLayout, WaveSize,
};

use crate::decoder::{Gfx10InstKind, VintrpF16Args, VintrpF16Op, decode_program};
use crate::lift_ds_sub_dword::{
    FLAT_OP_LOAD_SBYTE as FLAT_LOAD_SBYTE, FLAT_OP_LOAD_SBYTE_D16 as FLAT_LOAD_SBYTE_D16,
    FLAT_OP_LOAD_SBYTE_D16_HI as FLAT_LOAD_SBYTE_D16_HI,
    FLAT_OP_LOAD_SHORT_D16 as FLAT_LOAD_SHORT_D16,
    FLAT_OP_LOAD_SHORT_D16_HI as FLAT_LOAD_SHORT_D16_HI, FLAT_OP_LOAD_SSHORT as FLAT_LOAD_SSHORT,
    FLAT_OP_LOAD_UBYTE as FLAT_LOAD_UBYTE, FLAT_OP_LOAD_UBYTE_D16 as FLAT_LOAD_UBYTE_D16,
    FLAT_OP_LOAD_UBYTE_D16_HI as FLAT_LOAD_UBYTE_D16_HI, FLAT_OP_LOAD_USHORT as FLAT_LOAD_USHORT,
    FLAT_OP_STORE_BYTE as FLAT_STORE_BYTE, FLAT_OP_STORE_BYTE_D16_HI as FLAT_STORE_BYTE_D16_HI,
    FLAT_OP_STORE_SHORT as FLAT_STORE_SHORT, FLAT_OP_STORE_SHORT_D16_HI as FLAT_STORE_SHORT_D16_HI,
};
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, VOP_MOV_B32, VOP3_INTERP_P1LL_F16, VOP3_INTERP_P1LV_F16,
    VOP3_INTERP_P2_F16, VopcKind, decode_vopc_op,
};
use crate::operand::OutputModifier;
use crate::register;
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sop1, sopp, vop1};
use crate::tests_ir_eval::{
    as_u32, eval_module, eval_module_with_global_mem, stored, vop1_mov_lit,
};

const VGPR0: u16 = 256;
const VGPR1: u16 = 257;
const DST_VCC_LO: u8 = 106;
const DST_EXEC_LO: u8 = 126;
const SRC_LITERAL_U8: u8 = 255;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[derive(Clone, Copy)]
struct VintrpF16Enc {
    op: u16,
    vdst: u8,
    attr: u8,
    chan: u8,
    high: bool,
    dst_hi: bool,
    clamp: bool,
    vsrc0: u8,
    vsrc2: Option<u8>,
}

fn vintrp_f16(enc: VintrpF16Enc) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(enc.op & 0x3FF) << 16)
        | (u32::from(enc.clamp) << 15)
        | (u32::from(enc.dst_hi) << 14)
        | u32::from(enc.vdst);
    let s0 =
        u32::from(enc.attr & 0x3F) | (u32::from(enc.chan & 0x3) << 6) | (u32::from(enc.high) << 8);
    let s1 = 256u32 + u32::from(enc.vsrc0);
    let s2 = enc.vsrc2.map_or(0, |reg| 256u32 + u32::from(reg));
    let w1 = (s2 << 18) | (s1 << 9) | s0;
    [w0, w1]
}

fn exp_mrt0(vsrc: [u8; 4]) -> [u32; 2] {
    [
        (0x3Eu32 << 26) | (1u32 << 11) | 0xF,
        u32::from_le_bytes(vsrc),
    ]
}

fn vopc_e32(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn vopc_e64(op: u8, sdst: u8, src0: u16, src1: u16, opsel: u8) -> [u32; 2] {
    let w0 =
        (0x35u32 << 26) | (u32::from(op) << 16) | (u32::from(opsel & 0xF) << 11) | u32::from(sdst);
    let w1 = (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn flat_inst(segment: u8, op: u8, vdst: u8, addr: u8, data: u8, offset: i16) -> [u32; 2] {
    let off_bits = u32::from(u16::from_ne_bytes(offset.to_ne_bytes())) & 0x0FFF;
    let w0 = (0x37u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(segment & 0x3) << 14)
        | off_bits;
    let w1 = (u32::from(vdst) << 24) | (0x7Du32 << 16) | (u32::from(data) << 8) | u32::from(addr);
    [w0, w1]
}

fn lift_fragment(
    words: &[u32],
    fragment_attr_locations: Vec<u32>,
    interpolants: Vec<(u32, InterpolationMode)>,
) -> uvr_shader_core::IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 0,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants,
            vertex_inputs: Vec::new(),
            fragment_attr_locations,
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x33; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected fragment shader to lift cleanly, got {err}"),
    }
}

#[test]
fn decodes_v_interp_f16_including_attr_bits_overlapping_reserved_src9_and_literal() {
    let mut words = Vec::new();
    for enc in [
        VintrpF16Enc {
            op: VOP3_INTERP_P1LL_F16,
            vdst: 11,
            attr: 17,
            chan: 3,
            high: false,
            dst_hi: false,
            clamp: false,
            vsrc0: 0,
            vsrc2: None,
        },
        VintrpF16Enc {
            op: VOP3_INTERP_P1LV_F16,
            vdst: 12,
            attr: 63,
            chan: 3,
            high: false,
            dst_hi: false,
            clamp: false,
            vsrc0: 0,
            vsrc2: Some(11),
        },
        VintrpF16Enc {
            op: VOP3_INTERP_P2_F16,
            vdst: 16,
            attr: 7,
            chan: 1,
            high: true,
            dst_hi: true,
            clamp: true,
            vsrc0: 1,
            vsrc2: Some(12),
        },
    ] {
        words.extend_from_slice(&vintrp_f16(enc));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(program) = decode_program(&words_to_bytes(&words), WaveSize::Wave32) else {
        panic!("v_interp_f16 program must decode cleanly");
    };
    assert_eq!(program.instructions.len(), 4);
    assert_eq!(
        program.instructions[0].kind,
        Gfx10InstKind::VintrpF16(VintrpF16Args {
            op: VintrpF16Op::P1ll,
            vdst: 11,
            vsrc: Some(0),
            attr: 17,
            attr_chan: 3,
            high: false,
            dst_hi: false,
            clamp: false,
            omod: OutputModifier::None,
        })
    );
    assert_eq!(
        program.instructions[1].kind,
        Gfx10InstKind::VintrpF16(VintrpF16Args {
            op: VintrpF16Op::P1lv,
            vdst: 12,
            vsrc: Some(0),
            attr: 63,
            attr_chan: 3,
            high: false,
            dst_hi: false,
            clamp: false,
            omod: OutputModifier::None,
        })
    );
    assert_eq!(
        program.instructions[2].kind,
        Gfx10InstKind::VintrpF16(VintrpF16Args {
            op: VintrpF16Op::P2,
            vdst: 16,
            vsrc: Some(1),
            attr: 7,
            attr_chan: 1,
            high: true,
            dst_hi: true,
            clamp: true,
            omod: OutputModifier::None,
        })
    );
}

#[test]
fn lifts_v_interp_f16_fragment_inputs_with_remapping_clamp_and_channel_unpacking() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(4, 0xABCD_0000));
    words.extend_from_slice(&vop1_mov_lit(5, 0x0000_1234));
    let specs = [
        (VOP3_INTERP_P1LL_F16, 10, 0, false, false, false, 0, None),
        (VOP3_INTERP_P1LV_F16, 11, 0, true, false, false, 0, Some(10)),
        (VOP3_INTERP_P2_F16, 4, 0, false, false, false, 1, Some(10)),
        (VOP3_INTERP_P2_F16, 5, 0, true, true, true, 1, Some(11)),
        (VOP3_INTERP_P2_F16, 6, 1, false, false, false, 1, Some(10)),
        (VOP3_INTERP_P2_F16, 7, 1, true, false, false, 1, Some(11)),
    ];
    for (op, vdst, chan, high, dst_hi, clamp, vsrc0, vsrc2) in specs {
        words.extend_from_slice(&vintrp_f16(VintrpF16Enc {
            op,
            vdst,
            attr: 0,
            chan,
            high,
            dst_hi,
            clamp,
            vsrc0,
            vsrc2,
        }));
    }
    words.extend_from_slice(&exp_mrt0([4, 5, 6, 7]));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words, vec![5], vec![(5, InterpolationMode::NoPerspective)]);
    let insts = &module.blocks[0].instructions;
    let load_locs: Vec<(u32, InterpolationMode)> = insts
        .iter()
        .filter_map(|i| match i.op {
            IrOp::LoadInput {
                location,
                interpolation,
            } => Some((location, interpolation)),
            _ => None,
        })
        .collect();
    assert_eq!(load_locs, vec![(5, InterpolationMode::NoPerspective); 4]);

    let extract_indices: Vec<u32> = insts
        .iter()
        .filter_map(|i| match i.op {
            IrOp::Extract { index, .. } => Some(index),
            _ => None,
        })
        .collect();
    assert_eq!(extract_indices, vec![0, 1, 2, 3]);

    let f16_converts = insts
        .iter()
        .filter(|i| {
            matches!(i.op, IrOp::Convert { .. }) && i.result_type == IrType::Scalar(ScalarType::F16)
        })
        .count();
    assert_eq!(f16_converts, 4);

    let f16_clamps = insts
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                IrOp::Unary {
                    op: UnaryOp::Saturate,
                    ..
                }
            ) && i.result_type == IrType::Scalar(ScalarType::F16)
        })
        .count();
    assert_eq!(f16_clamps, 1);
}

#[test]
fn decodes_all_gfx10_int16_vopc_and_vopcx_opcodes() {
    let predicates = [
        (1u8, ComparePredicate::Lt),
        (2, ComparePredicate::Eq),
        (3, ComparePredicate::Le),
        (4, ComparePredicate::Gt),
        (5, ComparePredicate::Ne),
        (6, ComparePredicate::Ge),
    ];
    for (base, scalar, writes_exec) in [
        (0x88u8, ScalarType::I16, false),
        (0x98, ScalarType::I16, true),
        (0xA8, ScalarType::U16, false),
        (0xB8, ScalarType::U16, true),
    ] {
        for (offset, predicate) in predicates {
            assert_eq!(
                decode_vopc_op(base + offset),
                Some(VopcKind::Compare {
                    scalar,
                    predicate,
                    writes_exec,
                })
            );
        }
    }
    assert_eq!(decode_vopc_op(0xAF), None);
    assert_eq!(decode_vopc_op(0xBF), None);
}

#[test]
fn lifts_u16_and_i16_vopc_e32_and_e64_with_opsel_and_vcmpx_exec_write() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0001_FFFF));
    words.extend_from_slice(&vop1_mov_lit(1, 0x002A_0001));

    let checks: &[(u8, u16, u16, u8, bool)] = &[
        (0xA9, VGPR0, VGPR1, 0b00, false),
        (0xAC, VGPR0, VGPR1, 0b00, true),
        (0xAA, 128 + 42, VGPR1, 0b10, true),
        (0xAA, VGPR0, VGPR1, 0b01, true),
        (0xAD, VGPR0, VGPR1, 0b11, true),
        (0x89, VGPR0, VGPR1, 0b00, true),
        (0x8C, VGPR0, VGPR1, 0b00, false),
        (0x8E, VGPR0, VGPR1, 0b01, true),
        (0x8B, 192 + 5, VGPR0, 0b00, true),
        (0x8A, 192 + 1, VGPR0, 0b00, true),
        (0xAA, 192 + 5, VGPR0, 0b01, true),
    ];
    for (idx, &(op, src0, src1, opsel, _)) in checks.iter().enumerate() {
        words.extend_from_slice(&vopc_e64(op, 4, src0, src1, opsel));
        words.push(vop1(VOP_MOV_B32, 2, 4));
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("offset overflow");
        };
        words.extend_from_slice(&mubuf_store_dword(2, off));
    }

    words.push(vopc_e32(0xAA, 128 + 1, 1));
    words.push(vop1(VOP_MOV_B32, 2, u16::from(DST_VCC_LO)));
    words.extend_from_slice(&mubuf_store_dword(2, 44));

    words.extend_from_slice(&vop1_mov_lit(3, 0x1111_2222));
    words.extend_from_slice(&vopc_e64(0xBA, 0, VGPR0, VGPR1, 0b00));
    words.extend_from_slice(&vop1_mov_lit(3, 0x9999_8888));
    words.extend_from_slice(&[sop1(SOP1_OP_MOV_B32, DST_EXEC_LO, SRC_LITERAL_U8), 1]);
    words.extend_from_slice(&mubuf_store_dword(3, 48));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
    for (idx, &(_, _, _, _, expected)) in checks.iter().enumerate() {
        let Ok(off) = u32::try_from(idx * 4) else {
            panic!("offset overflow");
        };
        assert_eq!(
            as_u32(stored(&stores, off)),
            u32::from(expected),
            "case {idx}"
        );
    }
    assert_eq!(as_u32(stored(&stores, 44)), 1);
    assert_eq!(as_u32(stored(&stores, 48)), 0x1111_2222);
}

#[test]
fn lifts_flat_and_global_sub_dword_loads_d16_and_stores() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x100));
    words.extend_from_slice(&vop1_mov_lit(1, 0));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_UBYTE, 2, 0, 0, 0));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_SBYTE, 3, 0, 0, 0));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_SBYTE, 4, 0, 0, 1));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_USHORT, 5, 0, 0, 0));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_SSHORT, 6, 0, 0, 0));
    words.extend_from_slice(&flat_inst(0, FLAT_LOAD_USHORT, 7, 0, 0, 2));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_SSHORT, 8, 0, 0, -4));

    for reg in 9u8..=14 {
        words.extend_from_slice(&vop1_mov_lit(reg, 0x1234_5678));
    }
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_UBYTE_D16, 9, 0, 0, 0));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_UBYTE_D16_HI, 10, 0, 0, 3));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_SBYTE_D16, 11, 0, 0, 0));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_SBYTE_D16_HI, 12, 0, 0, 0));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_SHORT_D16, 13, 0, 0, 2));
    words.extend_from_slice(&flat_inst(2, FLAT_LOAD_SHORT_D16_HI, 14, 0, 0, 0));

    words.extend_from_slice(&vop1_mov_lit(15, 0xABCD_EF99));
    words.extend_from_slice(&flat_inst(2, FLAT_STORE_BYTE, 0, 0, 15, 8));
    words.extend_from_slice(&flat_inst(2, FLAT_STORE_BYTE_D16_HI, 0, 0, 15, 9));
    words.extend_from_slice(&flat_inst(2, FLAT_STORE_SHORT, 0, 0, 15, 10));
    words.extend_from_slice(&flat_inst(2, FLAT_STORE_SHORT_D16_HI, 0, 0, 15, 12));

    for (idx, reg) in (2u8..=14).enumerate() {
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("offset overflow");
        };
        words.extend_from_slice(&mubuf_store_dword(reg, off));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    assert!(module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::GlobalLoad { .. }))
    }));
    assert!(module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::GlobalAtomicCompareExchange { .. }))
    }));
    assert!(!module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::GlobalAtomic { .. }))
    }));
    let initial = BTreeMap::from([
        (0xFCu64, 0x0000_8002u32),
        (0x100, 0xF07F_8085),
        (0x108, 0x1122_3344),
        (0x10C, 0x5566_7788),
    ]);
    let (stores, global_mem) = eval_module_with_global_mem(&module, initial);
    assert_eq!(as_u32(stored(&stores, 0)), 0x0000_0085);
    assert_eq!(as_u32(stored(&stores, 4)), 0xFFFF_FF85);
    assert_eq!(as_u32(stored(&stores, 8)), 0xFFFF_FF80);
    assert_eq!(as_u32(stored(&stores, 12)), 0x0000_8085);
    assert_eq!(as_u32(stored(&stores, 16)), 0xFFFF_8085);
    assert_eq!(as_u32(stored(&stores, 20)), 0x0000_F07F);
    assert_eq!(as_u32(stored(&stores, 24)), 0xFFFF_8002);

    assert_eq!(as_u32(stored(&stores, 28)), 0x1234_0085);
    assert_eq!(as_u32(stored(&stores, 32)), 0x00F0_5678);
    assert_eq!(as_u32(stored(&stores, 36)), 0x1234_FF85);
    assert_eq!(as_u32(stored(&stores, 40)), 0xFF85_5678);
    assert_eq!(as_u32(stored(&stores, 44)), 0x1234_F07F);
    assert_eq!(as_u32(stored(&stores, 48)), 0x8085_5678);

    assert_eq!(global_mem.get(&0x108), Some(&0xEF99_CD99));
    assert_eq!(global_mem.get(&0x10C), Some(&0x5566_ABCD));
}
