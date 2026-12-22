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
            ps_stage: None,
            vs_stage: None,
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

const VOP2_CNDMASK_B32_OP: u8 = 0x01;
const VOP2_LSHLREV_B32_OP: u8 = 0x1A;
const VOP2_AND_B32_OP: u8 = 0x1B;
const VOP2_OR_B32_OP: u8 = 0x1C;
const VOP2_XOR_B32_OP: u8 = 0x1D;
const VOP2_ADD_NC_U32_OP: u8 = 0x25;
const VOP3_MBCNT_LO_U32_B32: u16 = 0x365;
const VOP3_MBCNT_HI_U32_B32: u16 = 0x366;
const SRC_INLINE_0: u16 = 128;
const SRC_INLINE_NEG1: u16 = 193;

fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (u32::from(op) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn vop3(op: u16, dst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(dst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn emit_wave64_lane_id(words: &mut Vec<u32>, vdst: u8) {
    words.extend_from_slice(&vop3(
        VOP3_MBCNT_LO_U32_B32,
        vdst,
        SRC_INLINE_NEG1,
        SRC_INLINE_0,
        0,
    ));
    words.extend_from_slice(&vop3(
        VOP3_MBCNT_HI_U32_B32,
        vdst,
        SRC_INLINE_NEG1,
        256 + u16::from(vdst),
        0,
    ));
}

fn lift_bpermute_w64_ops(words: &[u32]) -> Vec<SubgroupOp> {
    lift_compute(words, WaveSize::Wave64).blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::Subgroup {
                op: op @ (SubgroupOp::Shuffle | SubgroupOp::IntraHalfShuffle),
                ..
            } => Some(op),
            _ => None,
        })
        .collect()
}

#[test]
fn lifts_wave64_intra_half_ds_bpermute_to_intra_half_shuffle() {
    let mut words = Vec::new();
    emit_wave64_lane_id(&mut words, 0);
    words.extend_from_slice(&vop1_mov_lit(1, SOURCE));

    words.push(vop2(VOP2_XOR_B32_OP, 2, 0, SRC_INLINE_0 + 1));
    words.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    words.extend_from_slice(&ds_bpermute(3, 2, 1, 0));

    words.push(vop2(VOP2_AND_B32_OP, 2, 0, SRC_INLINE_0 + 0x38));
    words.push(vop2(VOP2_OR_B32_OP, 2, 2, SRC_INLINE_0 + 3));
    words.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    words.extend_from_slice(&ds_bpermute(4, 2, 3, 0));

    words.push(vop2(VOP2_AND_B32_OP, 2, 0, SRC_INLINE_0 + 0x3E));
    words.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    words.extend_from_slice(&ds_bpermute(5, 2, 4, 0));

    words.extend_from_slice(&mubuf_store_dword(5, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    assert_eq!(
        lift_bpermute_w64_ops(&words),
        vec![
            SubgroupOp::IntraHalfShuffle,
            SubgroupOp::IntraHalfShuffle,
            SubgroupOp::IntraHalfShuffle,
        ]
    );
}

#[test]
fn keeps_wave64_cross_half_ds_bpermute_as_full_shuffle() {
    let mut words = Vec::new();
    emit_wave64_lane_id(&mut words, 0);
    words.extend_from_slice(&vop1_mov_lit(1, SOURCE));

    words.push(vop2(VOP2_XOR_B32_OP, 2, 0, SRC_INLINE_0 + 32));
    words.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    words.extend_from_slice(&ds_bpermute(3, 2, 1, 0));

    words.push(vop2(VOP2_ADD_NC_U32_OP, 2, 0, SRC_INLINE_0 + 1));
    words.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    words.extend_from_slice(&ds_bpermute(4, 2, 3, 0));

    words.extend_from_slice(&vop1_mov_lit(2, 32 * 4));
    words.extend_from_slice(&ds_bpermute(5, 2, 4, 0));

    words.extend_from_slice(&mubuf_store_dword(5, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    assert_eq!(
        lift_bpermute_w64_ops(&words),
        vec![
            SubgroupOp::Shuffle,
            SubgroupOp::Shuffle,
            SubgroupOp::Shuffle,
        ]
    );
}

#[test]
fn memoizes_deep_shared_dag_provenance_without_depth_cap_or_blowup() {
    let mut words = Vec::new();
    emit_wave64_lane_id(&mut words, 0);
    words.extend_from_slice(&vop1_mov_lit(1, SOURCE));

    words.push(vop2(VOP2_XOR_B32_OP, 2, 0, SRC_INLINE_0));
    words.push(vop2(VOP2_AND_B32_OP, 5, 0, SRC_INLINE_0 + 0x1F));
    for _ in 0..24 {
        words.push(vop2(VOP2_XOR_B32_OP, 3, 2, SRC_INLINE_0 + 1));
        words.push(vop2(VOP2_XOR_B32_OP, 4, 2, SRC_INLINE_0 + 2));
        words.push(vop2(VOP2_CNDMASK_B32_OP, 2, 4, 256 + 3));

        words.push(vop2(VOP2_AND_B32_OP, 6, 5, SRC_INLINE_0 + 0x0F));
        words.push(vop2(VOP2_AND_B32_OP, 7, 5, SRC_INLINE_0 + 0x1E));
        words.push(vop2(VOP2_OR_B32_OP, 5, 7, 256 + 6));
    }

    words.push(vop2(VOP2_XOR_B32_OP, 2, 5, 256 + 2));
    words.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    words.extend_from_slice(&ds_bpermute(8, 2, 1, 0));
    words.extend_from_slice(&mubuf_store_dword(8, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    assert_eq!(
        lift_bpermute_w64_ops(&words),
        vec![SubgroupOp::IntraHalfShuffle]
    );
}
