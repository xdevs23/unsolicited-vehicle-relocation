// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BuiltInKind, DecodedContainer, IrModule, IrOp, IsaLifterSlot, RegisterContract, ShaderError,
    ShaderStage, SubgroupOp, WaveSize,
};

use crate::opcodes::{
    SOPP_OP_ENDPGM, VOP_ADD_F32, VOP_ADD_NC_U32, VOP_MOV_B32, VOP_MOVRELD_B32, VOP_MOVRELS_B32,
    VOP_MOVRELSD_B32, VOP2_BASE, VOP3_PERMLANE16_B32, VOP3_PERMLANEX16_B32,
};
use crate::operand::{SRC_DPP8_FI0, SRC_DPP8_FI1, SRC_DPP16};
use crate::register;
use crate::tests_exec_waterfall::{mubuf_store_dword, sopp, vop1};
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_wave_eval::eval_wave;

const VOPC_EQ_U32: u8 = 0xC2;

type Dpp16SpecFn = fn(u32) -> (u32, bool);

struct Dpp16Case {
    ctrl: u16,
    wave: WaveSize,
    bound_ctrl: bool,
    bank_mask: u8,
    row_mask: u8,
    spec: Dpp16SpecFn,
}

const fn dpp_case(
    ctrl: u16,
    wave: WaveSize,
    bound_ctrl: bool,
    bank_mask: u8,
    row_mask: u8,
    spec: Dpp16SpecFn,
) -> Dpp16Case {
    Dpp16Case {
        ctrl,
        wave,
        bound_ctrl,
        bank_mask,
        row_mask,
        spec,
    }
}

fn try_lift_compute(
    words: &[u32],
    wave_size: WaveSize,
    user_sgpr_count: u8,
    input_vgpr_count: u8,
    workgroup_id_enables: [bool; 3],
) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count,
            input_vgpr_count,
            wave_size,
            workgroup_size: [wave_size.lanes(), 1, 1],
            workgroup_id_enables,
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x55u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, None)
}

fn lift_ok(words: &[u32], wave_size: WaveSize) -> IrModule {
    match try_lift_compute(words, wave_size, 10, 3, [false; 3]) {
        Ok(module) => module,
        Err(err) => panic!("expected shader to lift cleanly, got {err}"),
    }
}

fn vop2(op: u16, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    let op_off = u8::try_from(op - VOP2_BASE).unwrap_or(0);
    (u32::from(op_off) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn dpp8_word(src0: u8, lane_sel: [u8; 8]) -> u32 {
    let mut word = u32::from(src0);
    for (idx, &sel) in lane_sel.iter().enumerate() {
        word |= u32::from(sel & 7) << (8 + idx * 3);
    }
    word
}

fn dpp16_word(
    src0: u8,
    dpp_ctrl: u16,
    fi: bool,
    bound_ctrl: bool,
    src_mods: u8,
    bank_mask: u8,
    row_mask: u8,
) -> u32 {
    u32::from(src0)
        | (u32::from(dpp_ctrl & 0x1FF) << 8)
        | (u32::from(fi) << 18)
        | (u32::from(bound_ctrl) << 19)
        | (u32::from(src_mods & 0xF) << 20)
        | (u32::from(bank_mask & 0xF) << 24)
        | (u32::from(row_mask & 0xF) << 28)
}

#[test]
fn seeds_workgroup_id_into_system_sgprs_after_user_sgprs() {
    let cases = [
        (10u8, [true, false, false], vec![(10u16, 11u32)]),
        (6u8, [true, true, false], vec![(6, 11), (7, 22)]),
        (7u8, [true, true, true], vec![(7, 11), (8, 22), (9, 33)]),
        (5u8, [false, true, true], vec![(5, 22), (6, 33)]),
    ];
    for (user_sgprs, enables, expected_regs) in cases {
        let mut words = Vec::new();
        for (idx, &(sgpr, _)) in expected_regs.iter().enumerate() {
            let offset = u16::try_from(idx * 4).unwrap_or(0);
            words.push(vop1(VOP_MOV_B32, 1, sgpr));
            words.extend_from_slice(&mubuf_store_dword(1, offset));
        }
        words.push(vop1(
            VOP_MOV_B32,
            2,
            u16::from(user_sgprs.saturating_sub(1)),
        ));
        words.extend_from_slice(&mubuf_store_dword(2, 64));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let Ok(module) = try_lift_compute(&words, WaveSize::Wave32, user_sgprs, 1, enables) else {
            panic!("workgroup id compute shader must lift");
        };
        let has_wgid = module
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(i.op, IrOp::LoadBuiltIn(BuiltInKind::WorkgroupId)));
        assert!(has_wgid);
        let stores = eval_wave(&module, u64::from(u32::MAX), [11, 22, 33]);
        for (idx, &(_, expected_val)) in expected_regs.iter().enumerate() {
            let offset = u32::try_from(idx * 4).unwrap_or(0);
            assert_eq!(stores[&offset][0], expected_val);
        }
        assert_eq!(stores[&64][0], 0);
    }
}

#[test]
fn lowers_dpp8_permutations_and_fi_modes() {
    let perms = [
        [1, 0, 3, 2, 5, 4, 7, 6],
        [2, 2, 0, 0, 6, 6, 4, 4],
        [4, 4, 4, 4, 0, 0, 0, 0],
    ];
    let exec_mask = 0xFFFF_FF55u64;
    for perm in perms {
        for fi in [false, true] {
            let src_code = if fi { SRC_DPP8_FI1 } else { SRC_DPP8_FI0 };
            let mut words = Vec::new();
            words.extend_from_slice(&vop1_mov_lit(1, 0xDEAD));
            words.push(vop1(VOP_MOV_B32, 1, src_code));
            words.push(dpp8_word(0, perm));
            words.extend_from_slice(&mubuf_store_dword(1, 0));
            words.push(sopp(SOPP_OP_ENDPGM, 0));
            let module = lift_ok(&words, WaveSize::Wave32);
            let stores = eval_wave(&module, exec_mask, [0, 0, 0]);
            for lane in 0u32..32 {
                if ((exec_mask >> lane) & 1) == 0 {
                    continue;
                }
                let src_lane =
                    (lane & !7) | u32::from(perm[usize::try_from(lane & 7).unwrap_or(0)]);
                let expected = if fi || ((exec_mask >> src_lane) & 1) != 0 {
                    src_lane
                } else {
                    0xDEAD
                };
                assert_eq!(stores[&0][usize::try_from(lane).unwrap_or(0)], expected);
            }
        }
    }
}

#[test]
fn lowers_dpp16_row_prefix_sum_and_bound_ctrl_semantics() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(1, 10));
    words.push(vop2(VOP_ADD_NC_U32, 0, 0, 257));
    for (ctrl, bound_ctrl) in [
        (0x111u16, true),
        (0x112, false),
        (0x114, false),
        (0x118, false),
    ] {
        words.push(vop2(VOP_ADD_NC_U32, 0, 0, SRC_DPP16));
        words.push(dpp16_word(0, ctrl, false, bound_ctrl, 0, 0xF, 0xF));
    }
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_ok(&words, WaveSize::Wave32);
    let stores = eval_wave(&module, u64::from(u32::MAX), [0, 0, 0]);
    for lane in 0u32..32 {
        let row_start = lane & !15;
        let expected: u32 = (row_start..=lane).map(|i| i + 10).sum();
        assert_eq!(stores[&0][usize::try_from(lane).unwrap_or(0)], expected);
    }
}

#[test]
fn lowers_all_dpp16_addressing_modes_and_masks() {
    let cases = [
        dpp_case(0x0B1, WaveSize::Wave32, false, 0xF, 0xF, |l| (l ^ 1, true)),
        dpp_case(0x101, WaveSize::Wave32, false, 0xF, 0xF, |l| {
            ((l & !15) | ((l + 1) & 15), (l & 15) < 15)
        }),
        dpp_case(0x111, WaveSize::Wave32, true, 0xF, 0xF, |l| {
            ((l & !15) | (l.wrapping_sub(1) & 15), (l & 15) >= 1)
        }),
        dpp_case(0x123, WaveSize::Wave32, false, 0xF, 0xF, |l| {
            ((l & !15) | ((l + 13) & 15), true)
        }),
        dpp_case(0x140, WaveSize::Wave32, false, 0xF, 0xF, |l| {
            ((l & !15) | (15 - (l & 15)), true)
        }),
        dpp_case(0x141, WaveSize::Wave32, false, 0xF, 0xF, |l| {
            ((l & !7) | (7 - (l & 7)), true)
        }),
        dpp_case(0x155, WaveSize::Wave32, false, 0xF, 0xF, |l| {
            ((l & !15) | 5, true)
        }),
        dpp_case(0x165, WaveSize::Wave64, false, 0xF, 0xF, |l| (l ^ 5, true)),
        dpp_case(0x140, WaveSize::Wave32, false, 0x5, 0x2, |l| {
            ((l & !15) | (15 - (l & 15)), true)
        }),
    ];
    for case in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(1, 777));
        words.push(vop1(VOP_MOV_B32, 1, SRC_DPP16));
        words.push(dpp16_word(
            0,
            case.ctrl,
            true,
            case.bound_ctrl,
            0,
            case.bank_mask,
            case.row_mask,
        ));
        words.extend_from_slice(&mubuf_store_dword(1, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_ok(&words, case.wave);
        let full_exec = if case.wave == WaveSize::Wave64 {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        };
        let stores = eval_wave(&module, full_exec, [0, 0, 0]);
        for lane in 0..case.wave.lanes() {
            let (src_lane, in_bounds) = (case.spec)(lane);
            let row_ok = ((case.row_mask >> (lane >> 4)) & 1) != 0;
            let bank_ok = ((case.bank_mask >> ((lane >> 2) & 3)) & 1) != 0;
            let expected = if !row_ok || !bank_ok {
                777
            } else if in_bounds {
                src_lane
            } else if case.bound_ctrl {
                0
            } else {
                777
            };
            assert_eq!(stores[&0][usize::try_from(lane).unwrap_or(0)], expected);
        }
    }
}

#[test]
fn applies_dpp16_src0_and_src1_mods_and_vopc_masking() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(1, 2.0_f32.to_bits()));
    words.extend_from_slice(&vop1_mov_lit(2, 5.0_f32.to_bits()));
    words.push(vop2(VOP_ADD_F32, 3, 2, SRC_DPP16));
    words.push(dpp16_word(1, 0x0B1, true, true, 0b0101, 0xF, 0xF));
    words.extend_from_slice(&mubuf_store_dword(3, 0));
    words.push(vopc(VOPC_EQ_U32, SRC_DPP16, 0));
    words.push(dpp16_word(0, 0x111, true, false, 0, 0xF, 0xF));
    words.push(vop1(VOP_MOV_B32, 4, 106));
    words.extend_from_slice(&mubuf_store_dword(4, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_ok(&words, WaveSize::Wave32);
    let stores = eval_wave(&module, u64::from(u32::MAX), [0, 0, 0]);
    assert_eq!(stores[&0][0], (-7.0_f32).to_bits());
    assert_eq!(stores[&4][0], 0);
}

#[test]
fn rejects_unsupported_dpp16_control_codes() {
    for bad_ctrl in [
        0x100u16, 0x110, 0x120, 0x130, 0x131, 0x134, 0x138, 0x13C, 0x142, 0x143, 0x144, 0x170,
    ] {
        let words = [
            vop1(VOP_MOV_B32, 1, SRC_DPP16),
            dpp16_word(0, bad_ctrl, true, true, 0, 0xF, 0xF),
            sopp(SOPP_OP_ENDPGM, 0),
        ];
        let res = try_lift_compute(&words, WaveSize::Wave32, 0, 1, [false; 3]);
        assert!(matches!(
            res,
            Err(ShaderError::UnsupportedInstruction { .. })
        ));
    }
}

#[test]
fn rejects_dpp_on_movrel_instructions() {
    for op in [VOP_MOVRELS_B32, VOP_MOVRELSD_B32, VOP_MOVRELD_B32] {
        let streams = [
            [
                vop1(op, 1, SRC_DPP16),
                dpp16_word(0, 0x0B1, true, true, 0, 0xF, 0xF),
                sopp(SOPP_OP_ENDPGM, 0),
            ],
            [
                vop1(op, 1, SRC_DPP8_FI0),
                dpp8_word(0, [1, 0, 3, 2, 5, 4, 7, 6]),
                sopp(SOPP_OP_ENDPGM, 0),
            ],
        ];
        for words in streams {
            let res = try_lift_compute(&words, WaveSize::Wave32, 0, 1, [false; 3]);
            assert_eq!(
                res,
                Err(ShaderError::UnsupportedInstruction {
                    opcode: u32::from(op),
                    offset: 0,
                })
            );
        }
    }
}

fn vop3_enc(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn collect_shuffle_ops(module: &IrModule) -> (usize, usize) {
    let mut intra = 0usize;
    let mut cross = 0usize;
    for inst in module.blocks.iter().flat_map(|b| &b.instructions) {
        match inst.op {
            IrOp::Subgroup {
                op: SubgroupOp::IntraHalfShuffle,
                ..
            } => intra += 1,
            IrOp::Subgroup {
                op: SubgroupOp::Shuffle,
                ..
            } => cross += 1,
            _ => {}
        }
    }
    (intra, cross)
}

#[test]
fn emits_intra_half_shuffle_for_dpp_and_permlane_ops() {
    let mut words = vec![
        vop1(VOP_MOV_B32, 1, SRC_DPP16),
        dpp16_word(0, 0x0B1, true, true, 0, 0xF, 0xF),
        vop1(VOP_MOV_B32, 2, SRC_DPP16),
        dpp16_word(1, 0x111, true, true, 0, 0xF, 0xF),
        vop1(VOP_MOV_B32, 3, SRC_DPP8_FI1),
        dpp8_word(2, [1, 0, 3, 2, 5, 4, 7, 6]),
    ];
    words.extend_from_slice(&vop3_enc(VOP3_PERMLANE16_B32, 4, 256 + 3, 128, 128));
    words.extend_from_slice(&vop3_enc(VOP3_PERMLANEX16_B32, 5, 256 + 4, 128, 128));
    words.extend_from_slice(&mubuf_store_dword(5, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_ok(&words, WaveSize::Wave64);
    let (intra, cross) = collect_shuffle_ops(&module);
    assert_eq!(intra, 5);
    assert_eq!(cross, 0);

    let stores = eval_wave(&module, u64::MAX, [0, 0, 0]);
    for (lane, &actual) in stores[&0].iter().enumerate().take(64) {
        let Ok(expected) = u32::try_from(((lane ^ 16) & !15) | 1) else {
            panic!("lane index overflow");
        };
        assert_eq!(actual, expected);
    }
}
