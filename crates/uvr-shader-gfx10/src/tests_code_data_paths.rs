// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, CodeDataErrorKind, CodeDataTable, ComparePredicate, IrBlock, IrErrorKind, IrInst,
    IrOp, IrType, ScalarType, ShaderError, ValueId, WaveSize,
};

use crate::code_data::embed_code_data;
use crate::code_pointer::CodePointers;
use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_MOV_B32, SOP2_OP_ADD_U32, SOP2_OP_AND_B32,
    SOP2_OP_CSELECT_B64, SOP2_OP_SUB_U32, SOP2_OP_SUBB_U32, SOPC_OP_CMP_EQ_U32, SOPC_OP_CMP_LG_U32,
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_EXECNZ, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1,
    VOP_ADD_NC_U32,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_cfg_long_jump::vop2;
use crate::tests_cfg_route::sopc;
use crate::tests_code_data_support::{
    GUEST_POINTER_SGPR, TableProgram, VCC_LO, add_table_address, code_data_error,
    count_global_loads, count_table_loads, global, lane_outputs, lift, scale_index,
};
use crate::tests_exec_waterfall::{SRC_INLINE_0, mubuf_store_dword, sop1, sop2, sopp};
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_sampler_heap::{smem_soff, v_mov_b32_sgpr};

const EXEC_LO: u8 = 126;
const VOPC_OP_CMP_GT_U32: u32 = 0xC4;
const GLOBAL_LOAD_DWORD: u8 = 0x0C;
const GLOBAL_STORE_BYTE: u8 = 0x18;
const TABLE: [u32; 6] = [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5];

fn compare_inline_gt(limit: u8, vsrc: u8) -> u32 {
    (0x3Eu32 << 25)
        | (VOPC_OP_CMP_GT_U32 << 17)
        | (u32::from(vsrc) << 9)
        | u32::from(SRC_INLINE_0 + limit)
}

fn branch_back(from: usize, to: usize) -> i16 {
    let Ok(distance) = i16::try_from(from + 1 - to) else {
        panic!("branch from {from} to {to} exceeds i16");
    };
    -distance
}

fn load_table_for_lanes_below(program: TableProgram, limit: u8) -> TableProgram {
    program
        .push(&[
            compare_inline_gt(limit, 0),
            sop1(SOP1_OP_AND_SAVEEXEC_B32, 20, VCC_LO),
            scale_index(1, 0, 2),
        ])
        .push(&add_table_address(2, 1, 0))
        .push(&global(GLOBAL_LOAD_DWORD, 4, 2, 0, 0))
}

#[test]
fn stale_address_in_masked_off_lanes_keeps_the_table_load() {
    let mut program = TableProgram::default();
    program = program
        .push(&vop1_mov_lit(2, 0x1234_0000))
        .push(&vop1_mov_lit(4, 77))
        .load_table_address(0, 0);
    program = load_table_for_lanes_below(program, 4);
    program = program
        .push(&[sop1(SOP1_OP_MOV_B32, EXEC_LO, 20)])
        .push(&mubuf_store_dword(4, 0));
    let (words, _) = program.finish(&TABLE);
    let module = lift(&words, WaveSize::Wave32);
    assert_eq!(count_table_loads(&module), 1);
    assert_eq!(count_global_loads(&module), 0);
    assert_eq!(lane_outputs(&module, 3)[&0], u64::from(TABLE[3]));
    assert_eq!(lane_outputs(&module, 5)[&0], 77);
}

#[test]
fn guest_access_stays_global_when_its_index_register_held_a_table_address() {
    for (op, table_loads, global_loads) in [(GLOBAL_LOAD_DWORD, 1, 1), (GLOBAL_STORE_BYTE, 1, 1)] {
        let mut program = TableProgram::default();
        program = program.load_table_address(0, 0);
        program = load_table_for_lanes_below(program, 4);
        program = program
            .push(&[
                sop1(SOP1_OP_MOV_B32, EXEC_LO, 20),
                compare_inline_gt(2, 0),
                sop1(SOP1_OP_AND_SAVEEXEC_B32, 21, VCC_LO),
                scale_index(2, 0, 3),
            ])
            .push(&add_table_address(2, 2, GUEST_POINTER_SGPR))
            .push(&global(op, 5, 2, 4, 0))
            .push(&[sop1(SOP1_OP_MOV_B32, EXEC_LO, 21)])
            .push(&mubuf_store_dword(4, 0))
            .push(&mubuf_store_dword(5, 4));
        let (words, _) = program.finish(&TABLE);
        let module = lift(&words, WaveSize::Wave32);
        assert_eq!(count_table_loads(&module), table_loads);
        assert_eq!(count_global_loads(&module), global_loads);
    }
}

#[test]
fn address_chosen_between_table_and_guest_memory_is_rejected() {
    let mut program = TableProgram::default();
    program = program
        .load_table_address(0, 0)
        .push(&[
            sopc(SOPC_OP_CMP_EQ_U32, 10, SRC_INLINE_0),
            sop2(SOP2_OP_CSELECT_B64, 2, 0, GUEST_POINTER_SGPR),
        ])
        .push(&smem_soff(0, 12, 2, SMEM_SOFFSET_NULL, 0))
        .push(&[v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0));
    let (words, _) = program.finish(&TABLE);
    assert_eq!(code_data_error(&words), CodeDataErrorKind::AmbiguousAddress);
}

#[test]
fn branch_join_of_two_tables_embeds_from_the_lower_one() {
    for (branch, expected) in [
        (SOPP_OP_CBRANCH_SCC0, TABLE[4]),
        (SOPP_OP_CBRANCH_SCC1, TABLE[1]),
    ] {
        let mut program = TableProgram::default();
        program = program
            .push(&[sopc(SOPC_OP_CMP_EQ_U32, 10, SRC_INLINE_0), sopp(branch, 5)])
            .load_table_address(2, 16)
            .push(&[sopp(SOPP_OP_BRANCH, 4)])
            .load_table_address(2, 4)
            .push(&smem_soff(0, 12, 2, SMEM_SOFFSET_NULL, 0))
            .push(&[v_mov_b32_sgpr(1, 12)])
            .push(&mubuf_store_dword(1, 0));
        let (words, table_byte) = program.finish(&TABLE);
        let module = lift(&words, WaveSize::Wave32);
        assert_eq!(count_table_loads(&module), 1);
        assert_eq!(
            module.code_data.as_ref().map(CodeDataTable::base_byte),
            Some(table_byte + 4)
        );
        assert_eq!(lane_outputs(&module, 0)[&0], u64::from(expected));
    }
}

#[test]
fn table_walked_backwards_embeds_every_reachable_word() {
    let mut program = TableProgram::default();
    program =
        program
            .load_table_address(2, 20)
            .push(&[sop1(SOP1_OP_MOV_B32, 22, SRC_INLINE_0 + 6)]);
    let head = program.len();
    program = program
        .push(&smem_soff(0, 12, 2, SMEM_SOFFSET_NULL, 0))
        .push(&[
            sop2(SOP2_OP_SUB_U32, 2, 2, SRC_INLINE_0 + 4),
            sop2(SOP2_OP_SUBB_U32, 3, 3, SRC_INLINE_0),
            sop2(SOP2_OP_ADD_U32, 22, 22, SRC_INLINE_0 + 65),
            sopc(SOPC_OP_CMP_LG_U32, 22, SRC_INLINE_0),
        ]);
    let branch = program.len();
    program = program
        .push(&[
            sopp(SOPP_OP_CBRANCH_SCC1, branch_back(branch, head)),
            v_mov_b32_sgpr(1, 12),
        ])
        .push(&mubuf_store_dword(1, 0));
    let (words, _) = program.finish(&TABLE);
    let module = lift(&words, WaveSize::Wave32);
    assert_eq!(count_table_loads(&module), 1);
    assert_eq!(lane_outputs(&module, 0)[&0], u64::from(TABLE[0]));
}

#[test]
fn table_address_advanced_under_a_shrinking_lane_mask_stays_a_table_load() {
    let mut program = TableProgram::default();
    program = program
        .push(&vop1_mov_lit(2, 0x1234_0000))
        .push(&vop1_mov_lit(4, 0))
        .push(&vop1_mov_lit(5, 0))
        .load_table_address(0, 0)
        .push(&[
            compare_inline_gt(4, 0),
            sop1(SOP1_OP_AND_SAVEEXEC_B32, 20, VCC_LO),
            scale_index(1, 0, 2),
        ])
        .push(&add_table_address(2, 1, 0));
    let head = program.len();
    program = program.push(&global(GLOBAL_LOAD_DWORD, 4, 2, 0, 0)).push(&[
        vop2(VOP_ADD_NC_U32, 2, 2, u16::from(SRC_INLINE_0) + 4),
        vop2(VOP_ADD_NC_U32, 5, 5, u16::from(SRC_INLINE_0) + 1),
        compare_inline_gt(3, 5),
        sop2(SOP2_OP_AND_B32, EXEC_LO, EXEC_LO, VCC_LO),
    ]);
    let branch = program.len();
    program = program
        .push(&[
            sopp(SOPP_OP_CBRANCH_EXECNZ, branch_back(branch, head)),
            sop1(SOP1_OP_MOV_B32, EXEC_LO, 20),
        ])
        .push(&mubuf_store_dword(4, 0));
    let (words, _) = program.finish(&TABLE);
    let module = lift(&words, WaveSize::Wave32);
    assert_eq!(count_table_loads(&module), 1);
    assert_eq!(count_global_loads(&module), 0);
    assert_eq!(lane_outputs(&module, 1)[&0], u64::from(TABLE[3]));
    assert_eq!(lane_outputs(&module, 6)[&0], 0);
}

const U32: IrType = IrType::Scalar(ScalarType::U32);
const U64: IrType = IrType::Scalar(ScalarType::U64);
const BOOL: IrType = IrType::Scalar(ScalarType::Bool);
const CODE_BYTE: u32 = 4;

fn value(id: u32, result_type: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type,
        op,
    }
}

fn terminator(op: IrOp) -> IrInst {
    IrInst {
        result: None,
        result_type: IrType::Void,
        op,
    }
}

fn routed_load(first_id: u32) -> Vec<IrInst> {
    vec![
        value(first_id, U64, IrOp::Convert { value: ValueId(10) }),
        value(
            first_id + 1,
            U32,
            IrOp::GlobalLoad {
                addr: ValueId(first_id),
                coherent: false,
            },
        ),
        terminator(IrOp::Return),
    ]
}

fn dispatch_blocks(dispatch: IrOp) -> Vec<IrBlock> {
    let parameter = |id, dword| {
        value(
            id,
            U32,
            IrOp::LoadRootConstant {
                parameter: 0,
                dword,
            },
        )
    };
    let branch_to_join = || vec![terminator(IrOp::Branch { target: BlockId(3) })];
    let join = |id, from_table, from_guest| {
        value(
            id,
            U32,
            IrOp::Phi {
                incoming: vec![
                    (BlockId(1), ValueId(from_table)),
                    (BlockId(2), ValueId(from_guest)),
                ],
            },
        )
    };
    let split = |cond, true_target, false_target| {
        terminator(IrOp::BranchConditional {
            cond: ValueId(cond),
            true_target: BlockId(true_target),
            false_target: BlockId(false_target),
            merge_block: None,
        })
    };
    [
        vec![
            value(
                0,
                U32,
                IrOp::Const {
                    bits: u64::from(CODE_BYTE),
                },
            ),
            parameter(1, 0),
            value(2, U32, IrOp::Const { bits: 1 }),
            value(3, U32, IrOp::Const { bits: 2 }),
            parameter(4, 1),
            value(
                5,
                BOOL,
                IrOp::Compare {
                    predicate: ComparePredicate::Eq,
                    lhs: ValueId(4),
                    rhs: ValueId(2),
                },
            ),
            split(5, 1, 2),
        ],
        branch_to_join(),
        branch_to_join(),
        vec![
            join(10, 0, 1),
            join(11, 2, 3),
            value(12, BOOL, dispatch),
            split(12, 4, 5),
        ],
        routed_load(20),
        routed_load(30),
    ]
    .into_iter()
    .zip(0..)
    .map(|(instructions, id)| IrBlock {
        id: BlockId(id),
        instructions,
    })
    .collect()
}

fn table_pointer() -> CodePointers {
    CodePointers {
        byte_by_base: [(ValueId(0), CODE_BYTE)].into_iter().collect(),
        ..CodePointers::default()
    }
}

#[test]
fn dispatch_on_the_incoming_edge_separates_table_and_guest_loads() {
    let mut blocks = dispatch_blocks(IrOp::Compare {
        predicate: ComparePredicate::Eq,
        lhs: ValueId(11),
        rhs: ValueId(2),
    });
    let embedded = embed_code_data(&mut blocks, &table_pointer(), &[0; 16]);
    assert!(matches!(embedded, Ok(Some(table)) if table.base_byte() == CODE_BYTE));
    let loads_table = |block: usize| {
        blocks[block]
            .instructions
            .iter()
            .any(|inst| matches!(inst.op, IrOp::LoadCodeData { .. }))
    };
    assert!(loads_table(4));
    assert!(!loads_table(5));
}

#[test]
fn unrelated_branch_after_a_mixed_join_does_not_separate_the_loads() {
    let mut blocks = dispatch_blocks(IrOp::Compare {
        predicate: ComparePredicate::Eq,
        lhs: ValueId(4),
        rhs: ValueId(3),
    });
    assert!(matches!(
        embed_code_data(&mut blocks, &table_pointer(), &[0; 16]),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::CodeData(CodeDataErrorKind::AmbiguousAddress),
            ..
        })
    ));
}
