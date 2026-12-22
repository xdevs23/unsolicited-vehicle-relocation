// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, ComparePredicate, DecodedContainer, IrModule, IrOp, IsaLifterSlot, RegisterContract,
    ShaderError, ShaderStage, SubgroupOp, UnaryOp, ValueId, WaveSize,
};

use crate::decoder::{Gfx10InstKind, decode_program};
use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, VOP_SWAP_B32, VOP1_BASE};
use crate::operand::{SRC_DPP8_FI0, SRC_DPP16, SRC_LITERAL, SRC_SDWA, SrcOperand};
use crate::register;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17Du32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

fn vop1(op_offset: u8, vdst: u8, src0: u16) -> u32 {
    (0x3Fu32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op_offset) << 9)
        | u32::from(src0 & 0x1FF)
}

fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [vop1(0x01, vdst, SRC_LITERAL), lit]
}

fn vop_swap_b32(vdst: u8, src0: u16) -> u32 {
    let offset = u8::try_from(VOP_SWAP_B32 - VOP1_BASE).unwrap_or(0);
    vop1(offset, vdst, src0)
}

fn mubuf_store_dword(vdata: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x1Cu32 << 18) | u32::from(offset & 0x0FFF);
    let w1 = (128u32 << 24) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn try_lift_compute(words: &[u32]) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 4,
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
        content_digest: [0x55u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, None)
}

fn lift_compute(words: &[u32]) -> IrModule {
    match try_lift_compute(words) {
        Ok(module) => module,
        Err(err) => panic!("expected compute shader to lift cleanly, got {err}"),
    }
}

fn as_u32(bits: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn eval_stored_dwords(module: &IrModule, lane_id: u32) -> Vec<(u32, u32)> {
    let mut vals: BTreeMap<ValueId, u64> = BTreeMap::new();
    let mut stores = Vec::new();
    for inst in &module.blocks[0].instructions {
        let get = |id| match vals.get(&id).copied() {
            Some(v) => v,
            None => panic!("missing SSA value {id:?}"),
        };
        if let IrOp::BufferStore {
            byte_offset, value, ..
        } = inst.op
        {
            stores.push((as_u32(get(byte_offset)), as_u32(get(value))));
            continue;
        }
        let Some(res_id) = inst.result else {
            continue;
        };
        let out = match inst.op {
            IrOp::Const { bits } => bits,
            IrOp::Bitcast { value } => get(value),
            IrOp::Binary { op, lhs, rhs } => {
                let l = as_u32(get(lhs));
                let r = as_u32(get(rhs));
                let res = match op {
                    BinaryOp::Add => l.wrapping_add(r),
                    BinaryOp::BitAnd => l & r,
                    BinaryOp::ShrLogical => l.wrapping_shr(r),
                    other => panic!("unexpected binary op {other:?}"),
                };
                u64::from(res)
            }
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs,
                rhs,
            } => u64::from(as_u32(get(lhs)) != as_u32(get(rhs))),
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                if get(cond) != 0 {
                    get(if_true)
                } else {
                    get(if_false)
                }
            }
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                ..
            } => u64::from(lane_id),
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                ref args,
            } => {
                if args.first().is_some_and(|&a| get(a) != 0) {
                    u64::from(u32::MAX)
                } else {
                    0
                }
            }
            IrOp::LoadBuiltIn(_) | IrOp::Extract { .. } => 0,
            ref other => panic!("unexpected IR op {other:?}"),
        };
        vals.extend([(res_id, out)]);
    }
    stores
}

#[test]
fn decodes_and_swaps_both_vgprs_in_v_swap_b32() {
    let swap_word = vop_swap_b32(1, 258);
    assert_eq!(swap_word, 0x7E02_CB02);

    let Ok(prog) = decode_program(
        &words_to_bytes(&[swap_word, sopp(SOPP_OP_ENDPGM, 0)]),
        WaveSize::Wave32,
    ) else {
        panic!("v_swap_b32 must decode");
    };
    assert!(matches!(
        prog.instructions[0].kind,
        Gfx10InstKind::Vop {
            op: VOP_SWAP_B32,
            vdst: 1,
            sdst: None,
            src0: SrcOperand::Vgpr(2),
            src1: None,
            src2: None,
            literal: None,
            ..
        }
    ));

    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(1, 0x1122_3344));
    words.extend_from_slice(&vop1_mov_lit(2, 0xAABB_CCDD));
    words.push(swap_word);
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.extend_from_slice(&mubuf_store_dword(2, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words);
    assert!(!module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Abs | UnaryOp::Neg | UnaryOp::Saturate,
            ..
        }
    )));
    assert_eq!(
        eval_stored_dwords(&module, 0),
        vec![(0, 0xAABB_CCDD), (4, 0x1122_3344)]
    );
}

#[test]
fn v_swap_b32_self_swap_preserves_register_value() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(1, 0x5566_7788));
    words.push(vop_swap_b32(1, 257));
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words);
    assert_eq!(eval_stored_dwords(&module, 0), vec![(0, 0x5566_7788)]);
}

#[test]
fn v_swap_b32_respects_active_exec_mask_for_both_vgprs() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(1, 0x1122_3344));
    words.extend_from_slice(&vop1_mov_lit(2, 0xAABB_CCDD));
    words.push(sop1(SOP1_OP_MOV_B32, 126, 129));
    words.push(vop_swap_b32(1, 258));
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.extend_from_slice(&mubuf_store_dword(2, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words);
    assert_eq!(
        eval_stored_dwords(&module, 0),
        vec![(0, 0xAABB_CCDD), (4, 0x1122_3344)]
    );
    assert_eq!(
        eval_stored_dwords(&module, 1),
        vec![(0, 0x1122_3344), (4, 0xAABB_CCDD)]
    );
}

#[test]
fn rejects_non_vgpr_src0_and_vop3_encoding_for_v_swap_b32() {
    let non_vgpr_streams: [&[u32]; 6] = [
        &[vop_swap_b32(1, 0), sopp(SOPP_OP_ENDPGM, 0)],
        &[vop_swap_b32(1, 129), sopp(SOPP_OP_ENDPGM, 0)],
        &[
            vop_swap_b32(1, SRC_LITERAL),
            0xDEAD_BEEF,
            sopp(SOPP_OP_ENDPGM, 0),
        ],
        &[
            vop_swap_b32(1, SRC_SDWA),
            0x0000_0602,
            sopp(SOPP_OP_ENDPGM, 0),
        ],
        &[
            vop_swap_b32(1, SRC_DPP16),
            0xFF01_0102,
            sopp(SOPP_OP_ENDPGM, 0),
        ],
        &[
            vop_swap_b32(1, SRC_DPP8_FI0),
            0x0000_0002,
            sopp(SOPP_OP_ENDPGM, 0),
        ],
    ];
    for stream in non_vgpr_streams {
        assert_eq!(
            try_lift_compute(stream),
            Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(VOP_SWAP_B32),
                offset: 0,
            })
        );
    }

    let vop3_w0 = (0x35u32 << 26) | (u32::from(VOP_SWAP_B32) << 16) | 1u32;
    let vop3_w1 = 258u32;
    assert_eq!(
        decode_program(
            &words_to_bytes(&[vop3_w0, vop3_w1, sopp(SOPP_OP_ENDPGM, 0)]),
            WaveSize::Wave32,
        ),
        Err(ShaderError::UnsupportedInstruction {
            opcode: vop3_w0,
            offset: 0,
        })
    );
    assert_eq!(
        try_lift_compute(&[vop3_w0, vop3_w1, sopp(SOPP_OP_ENDPGM, 0)]),
        Err(ShaderError::UnsupportedInstruction {
            opcode: vop3_w0,
            offset: 0,
        })
    );
}
