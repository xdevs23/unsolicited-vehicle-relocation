// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, BuiltInKind, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType,
    RootArgumentLayout, ScalarType, ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::ir_dce::eliminate_dead_instructions;
use crate::ir_lane_fold::fold_lane_mask_bits;

fn inst(id: u32, scalar: ScalarType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type: IrType::Scalar(scalar),
        op,
    }
}

fn empty_module(instructions: Vec<IrInst>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave64,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

#[test]
fn folds_ballot_lane_extraction_and_dce_drops_ballot() {
    let mut module = empty_module(vec![
        inst(1, ScalarType::U64, IrOp::Const { bits: 0 }),
        inst(2, ScalarType::U64, IrOp::Const { bits: 1 }),
        inst(
            3,
            ScalarType::U32,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        inst(4, ScalarType::U64, IrOp::Convert { value: ValueId(3) }),
        inst(
            5,
            ScalarType::Bool,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: ValueId(4),
                rhs: ValueId(1),
            },
        ),
        inst(
            6,
            ScalarType::U64,
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                args: vec![ValueId(5)],
            },
        ),
        inst(
            7,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: ValueId(6),
                rhs: ValueId(4),
            },
        ),
        inst(
            8,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: ValueId(7),
                rhs: ValueId(2),
            },
        ),
        inst(
            9,
            ScalarType::Bool,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: ValueId(8),
                rhs: ValueId(1),
            },
        ),
        inst(
            10,
            ScalarType::U64,
            IrOp::Select {
                cond: ValueId(9),
                if_true: ValueId(2),
                if_false: ValueId(1),
            },
        ),
        IrInst {
            result: None,
            result_type: IrType::Void,
            op: IrOp::Return,
        },
    ]);

    fold_lane_mask_bits(&mut module);
    let select = module.blocks[0]
        .instructions
        .iter()
        .find(|i| i.result == Some(ValueId(10)));
    assert!(matches!(
        select.map(|i| &i.op),
        Some(IrOp::Select {
            cond: ValueId(5),
            ..
        })
    ));

    eliminate_dead_instructions(&mut module);
    assert!(
        !module.blocks[0].instructions.iter().any(|i| matches!(
            i.op,
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                ..
            }
        )),
        "folded ballot should be removed by DCE"
    );
}

#[test]
fn preserves_constant_true_ballot_as_opaque_exec_mask_for_partial_wave() {
    let mut module = empty_module(vec![
        inst(1, ScalarType::U64, IrOp::Const { bits: 0 }),
        inst(2, ScalarType::U64, IrOp::Const { bits: 1 }),
        inst(3, ScalarType::Bool, IrOp::Const { bits: 1 }),
        inst(
            4,
            ScalarType::U32,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        inst(5, ScalarType::U64, IrOp::Convert { value: ValueId(4) }),
        inst(
            6,
            ScalarType::U64,
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                args: vec![ValueId(3)],
            },
        ),
        inst(
            7,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: ValueId(6),
                rhs: ValueId(5),
            },
        ),
        inst(
            8,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: ValueId(7),
                rhs: ValueId(2),
            },
        ),
        inst(
            9,
            ScalarType::Bool,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: ValueId(8),
                rhs: ValueId(1),
            },
        ),
        inst(
            10,
            ScalarType::U64,
            IrOp::Select {
                cond: ValueId(9),
                if_true: ValueId(2),
                if_false: ValueId(1),
            },
        ),
    ]);
    module.workgroup_size = [16, 1, 1];

    fold_lane_mask_bits(&mut module);
    let select = module.blocks[0]
        .instructions
        .iter()
        .find(|i| i.result == Some(ValueId(10)));
    assert!(matches!(
        select.map(|i| &i.op),
        Some(IrOp::Select {
            cond: ValueId(9),
            ..
        })
    ));
}

#[test]
fn folds_full_wave_compute_entry_ballot_select_to_true_branch() {
    let mut module = empty_module(vec![
        inst(1, ScalarType::U64, IrOp::Const { bits: 0 }),
        inst(2, ScalarType::U64, IrOp::Const { bits: 1 }),
        inst(3, ScalarType::Bool, IrOp::Const { bits: 1 }),
        inst(
            4,
            ScalarType::U32,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        inst(5, ScalarType::U64, IrOp::Convert { value: ValueId(4) }),
        inst(
            6,
            ScalarType::U64,
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                args: vec![ValueId(3)],
            },
        ),
        inst(
            7,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: ValueId(6),
                rhs: ValueId(5),
            },
        ),
        inst(
            8,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: ValueId(7),
                rhs: ValueId(2),
            },
        ),
        inst(
            9,
            ScalarType::Bool,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: ValueId(8),
                rhs: ValueId(1),
            },
        ),
        inst(
            10,
            ScalarType::U64,
            IrOp::Select {
                cond: ValueId(9),
                if_true: ValueId(2),
                if_false: ValueId(1),
            },
        ),
        inst(
            11,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: ValueId(10),
                rhs: ValueId(2),
            },
        ),
    ]);

    fold_lane_mask_bits(&mut module);
    let add = module.blocks[0]
        .instructions
        .iter()
        .find(|i| i.result == Some(ValueId(11)));
    assert!(matches!(
        add.map(|i| &i.op),
        Some(IrOp::Binary {
            op: BinaryOp::Add,
            lhs: ValueId(2),
            rhs: ValueId(2),
        })
    ));
}

#[test]
fn folds_ballot_lane_extraction_using_subgroup_local_invocation_id_builtin() {
    let mut module = empty_module(vec![
        inst(1, ScalarType::U64, IrOp::Const { bits: 0 }),
        inst(2, ScalarType::U64, IrOp::Const { bits: 1 }),
        inst(
            3,
            ScalarType::U32,
            IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId),
        ),
        inst(4, ScalarType::U64, IrOp::Convert { value: ValueId(3) }),
        inst(
            5,
            ScalarType::Bool,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: ValueId(4),
                rhs: ValueId(1),
            },
        ),
        inst(
            6,
            ScalarType::U64,
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                args: vec![ValueId(5)],
            },
        ),
        inst(
            7,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: ValueId(6),
                rhs: ValueId(4),
            },
        ),
        inst(
            8,
            ScalarType::U64,
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: ValueId(7),
                rhs: ValueId(2),
            },
        ),
        inst(
            9,
            ScalarType::Bool,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: ValueId(8),
                rhs: ValueId(1),
            },
        ),
        inst(
            10,
            ScalarType::U64,
            IrOp::Select {
                cond: ValueId(9),
                if_true: ValueId(2),
                if_false: ValueId(1),
            },
        ),
        IrInst {
            result: None,
            result_type: IrType::Void,
            op: IrOp::Return,
        },
    ]);

    fold_lane_mask_bits(&mut module);
    let select = module.blocks[0]
        .instructions
        .iter()
        .find(|i| i.result == Some(ValueId(10)));
    assert!(matches!(
        select.map(|i| &i.op),
        Some(IrOp::Select {
            cond: ValueId(5),
            ..
        })
    ));
}
