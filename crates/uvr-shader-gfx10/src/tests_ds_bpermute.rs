// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, DecodedContainer, IrInst, IrOp, IrType, IsaLifterSlot, RegisterContract, ScalarType,
    ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM};
use crate::register;
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sop1, sopp};

const SRC_LITERAL: u8 = 255;
const INDEX_BYTES: u32 = 12;
const SOURCE: u32 = 0xDEAD_BEEF;
const DS_OP_BPERMUTE_B32: u8 = 0xB3;

fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
}

fn ds_bpermute(vdst: u8, addr: u8, data0: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x36u32 << 26)
        | (u32::from(DS_OP_BPERMUTE_B32) << 18)
        | (u32::from(offset & 0xFF) << 8)
        | u32::from(offset >> 8);
    let w1 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    [w0, w1]
}

fn lift_bpermute(words: &[u32]) -> Vec<IrInst> {
    lift_compute(words, WaveSize::Wave32).blocks[0]
        .instructions
        .clone()
}

fn defs(ops: &[IrInst]) -> BTreeMap<ValueId, &IrInst> {
    ops.iter()
        .filter_map(|inst| inst.result.map(|id| (id, inst)))
        .collect()
}

fn shuffle_of(ops: &[IrInst], scalar: ScalarType) -> (ValueId, Vec<ValueId>) {
    let found = ops.iter().find_map(|inst| match &inst.op {
        IrOp::Subgroup {
            op: SubgroupOp::Shuffle,
            args,
        } if inst.result_type == IrType::Scalar(scalar) => inst.result.map(|id| (id, args.clone())),
        _ => None,
    });
    found.unwrap_or_else(|| panic!("expected a shuffle of {scalar:?}"))
}

#[test]
fn lifts_ds_bpermute_b32_as_shuffle_of_the_indexed_source_lane() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, INDEX_BYTES));
    words.extend_from_slice(&vop1_mov_lit(1, SOURCE));
    words.extend_from_slice(&ds_bpermute(2, 0, 1, 0));
    words.extend_from_slice(&mubuf_store_dword(2, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let ops = lift_bpermute(&words);
    let table = defs(&ops);

    let (_, args) = shuffle_of(&ops, ScalarType::U32);
    assert_eq!(
        table[&args[0]].op,
        IrOp::Const {
            bits: u64::from(SOURCE)
        }
    );
    let IrOp::Binary {
        op: BinaryOp::BitAnd,
        lhs: shifted,
        rhs: mask,
    } = table[&args[1]].op
    else {
        panic!("source lane must be masked to the wave size");
    };
    assert_eq!(table[&mask].op, IrOp::Const { bits: 31 });
    let IrOp::Binary {
        op: BinaryOp::ShrLogical,
        lhs: index,
        rhs: two,
    } = table[&shifted].op
    else {
        panic!("byte index must be scaled down to a lane number");
    };
    assert_eq!(table[&two].op, IrOp::Const { bits: 2 });
    assert_eq!(
        table[&index].op,
        IrOp::Const {
            bits: u64::from(INDEX_BYTES)
        }
    );
    assert!(
        !ops.iter()
            .any(|inst| matches!(inst.op, IrOp::Select { .. } | IrOp::SharedLoad { .. }))
    );
}

#[test]
fn lifts_ds_bpermute_b32_returning_zero_for_disabled_source_lanes() {
    let mut words = vec![sop1(SOP1_OP_MOV_B32, 126, SRC_LITERAL), 0b0101];
    words.extend_from_slice(&vop1_mov_lit(0, INDEX_BYTES));
    words.extend_from_slice(&vop1_mov_lit(1, SOURCE));
    words.extend_from_slice(&ds_bpermute(2, 0, 1, 4));
    words.extend_from_slice(&mubuf_store_dword(2, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let ops = lift_bpermute(&words);
    let table = defs(&ops);

    let (gathered, args) = shuffle_of(&ops, ScalarType::U32);
    let (_, active_args) = shuffle_of(&ops, ScalarType::Bool);
    assert_eq!(args[1], active_args[1]);
    let masked = ops
        .iter()
        .find_map(|inst| match inst.op {
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } if if_true == gathered => Some((cond, if_false)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("gathered value must be masked by the source lane mask"));
    assert_eq!(
        table[&masked.0].result_type,
        IrType::Scalar(ScalarType::Bool)
    );
    assert_eq!(table[&masked.1].op, IrOp::Const { bits: 0 });
}

fn lift_bpermute_partial(words: &[u32], workgroup_size: [u32; 3]) -> Vec<IrInst> {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size,
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x66u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    let Ok(module) = lifter.lift(&container, None) else {
        panic!("expected partial-workgroup compute shader to lift cleanly");
    };
    module.blocks[0].instructions.clone()
}

#[test]
fn lifts_ds_bpermute_b32_in_entry_block_before_first_exec_write_using_entry_ballot() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, INDEX_BYTES));
    words.extend_from_slice(&vop1_mov_lit(1, SOURCE));
    words.extend_from_slice(&ds_bpermute(2, 0, 1, 0));
    words.extend_from_slice(&[sop1(SOP1_OP_MOV_B32, 126, SRC_LITERAL), 0b0001]);
    words.extend_from_slice(&mubuf_store_dword(2, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let ops = lift_bpermute_partial(&words, [16, 1, 1]);
    let table = defs(&ops);

    assert!(ops.iter().any(|inst| matches!(
        inst.op,
        IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            ..
        }
    )));
    let (gathered, args) = shuffle_of(&ops, ScalarType::U32);
    let (source_active, active_args) = shuffle_of(&ops, ScalarType::Bool);
    assert_eq!(args[1], active_args[1]);
    let select_count = ops
        .iter()
        .filter(|inst| matches!(inst.op, IrOp::Select { .. }))
        .count();
    assert_eq!(select_count, 1);
    let masked = ops
        .iter()
        .find_map(|inst| match inst.op {
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } if cond == source_active && if_true == gathered => Some(if_false),
            _ => None,
        })
        .unwrap_or_else(|| {
            panic!("entry-block bpermute before exec write must mask inactive source lanes")
        });
    assert_eq!(table[&masked].op, IrOp::Const { bits: 0 });
}
