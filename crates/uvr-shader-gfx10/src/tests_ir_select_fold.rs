// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType, ResourceRef,
    RootArgumentLayout, ScalarType, ShaderStage, SubgroupOp, UnaryOp, ValueId, WaveSize,
};

use crate::ir_dce::eliminate_dead_instructions;
use crate::ir_select_fold::fold_select_chains;

fn inst(id: u32, scalar: ScalarType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type: IrType::Scalar(scalar),
        op,
    }
}

fn void_inst(op: IrOp) -> IrInst {
    IrInst {
        result: None,
        result_type: IrType::Void,
        op,
    }
}

fn root_u32(id: u32, dword: u32) -> IrInst {
    inst(
        id,
        ScalarType::U32,
        IrOp::LoadRootConstant {
            parameter: 0,
            dword,
        },
    )
}

fn cmp(id: u32, predicate: ComparePredicate, lhs: u32, rhs: u32) -> IrInst {
    inst(
        id,
        ScalarType::Bool,
        IrOp::Compare {
            predicate,
            lhs: ValueId(lhs),
            rhs: ValueId(rhs),
        },
    )
}

fn bin(id: u32, scalar: ScalarType, op: BinaryOp, lhs: u32, rhs: u32) -> IrInst {
    inst(
        id,
        scalar,
        IrOp::Binary {
            op,
            lhs: ValueId(lhs),
            rhs: ValueId(rhs),
        },
    )
}

fn sel(id: u32, cond: u32, if_true: u32, if_false: u32) -> IrInst {
    inst(
        id,
        ScalarType::U32,
        IrOp::Select {
            cond: ValueId(cond),
            if_true: ValueId(if_true),
            if_false: ValueId(if_false),
        },
    )
}

fn store_u32(value: u32, predicate: Option<u32>) -> IrInst {
    void_inst(IrOp::BufferStore {
        buffer: ResourceRef::Binding(0),
        byte_offset: ValueId(0),
        value: ValueId(value),
        predicate: predicate.map(ValueId),
        coherent: false,
    })
}

fn module_with_blocks(blocks: Vec<IrBlock>) -> IrModule {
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
        blocks,
    }
}

fn single_block(instructions: Vec<IrInst>) -> IrModule {
    module_with_blocks(vec![IrBlock {
        id: BlockId(0),
        instructions,
    }])
}

fn count_selects(module: &IrModule) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter(|i| matches!(i.op, IrOp::Select { .. }))
        .count()
}

fn find_op(module: &IrModule, id: u32) -> Option<&IrOp> {
    module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find(|i| i.result == Some(ValueId(id)))
        .map(|i| &i.op)
}

#[test]
fn collapses_nested_same_predicate_select_true_and_false_arms() {
    let mut module = single_block(vec![
        inst(0, ScalarType::U32, IrOp::Const { bits: 0 }),
        root_u32(1, 0),
        root_u32(2, 1),
        root_u32(3, 2),
        cmp(4, ComparePredicate::Ne, 1, 0),
        sel(5, 4, 2, 3),
        sel(6, 4, 5, 1),
        sel(7, 4, 1, 5),
        store_u32(6, None),
        store_u32(7, None),
        void_inst(IrOp::Return),
    ]);

    fold_select_chains(&mut module);
    eliminate_dead_instructions(&mut module);

    assert_eq!(
        find_op(&module, 6),
        Some(&IrOp::Select {
            cond: ValueId(4),
            if_true: ValueId(2),
            if_false: ValueId(1),
        })
    );
    assert_eq!(
        find_op(&module, 7),
        Some(&IrOp::Select {
            cond: ValueId(4),
            if_true: ValueId(1),
            if_false: ValueId(3),
        })
    );
    assert!(find_op(&module, 5).is_none());
}

#[test]
fn collapses_implied_and_disjoint_predicates_with_sound_false_arm_direction() {
    let mut module = single_block(vec![
        inst(0, ScalarType::U32, IrOp::Const { bits: 0 }),
        root_u32(1, 0),
        root_u32(2, 1),
        root_u32(3, 2),
        cmp(4, ComparePredicate::Ne, 1, 0),
        cmp(5, ComparePredicate::Ne, 2, 0),
        bin(6, ScalarType::Bool, BinaryOp::BitAnd, 4, 5),
        sel(7, 4, 1, 2),
        sel(8, 6, 7, 3),
        sel(9, 6, 3, 7),
        inst(
            10,
            ScalarType::Bool,
            IrOp::Unary {
                op: UnaryOp::Not,
                value: ValueId(5),
            },
        ),
        bin(11, ScalarType::Bool, BinaryOp::BitAnd, 4, 10),
        sel(12, 11, 8, 2),
        store_u32(8, None),
        store_u32(9, None),
        store_u32(12, None),
        void_inst(IrOp::Return),
    ]);

    fold_select_chains(&mut module);
    eliminate_dead_instructions(&mut module);

    assert_eq!(
        find_op(&module, 8),
        Some(&IrOp::Select {
            cond: ValueId(6),
            if_true: ValueId(1),
            if_false: ValueId(3),
        })
    );
    assert_eq!(
        find_op(&module, 9),
        Some(&IrOp::Select {
            cond: ValueId(6),
            if_true: ValueId(3),
            if_false: ValueId(7),
        })
    );
    assert_eq!(
        find_op(&module, 12),
        Some(&IrOp::Select {
            cond: ValueId(11),
            if_true: ValueId(3),
            if_false: ValueId(2),
        })
    );
}

#[test]
fn unwraps_pure_alu_chain_and_preserves_guard_across_orthogonal_select() {
    let mut module = single_block(vec![
        inst(0, ScalarType::U32, IrOp::Const { bits: 0 }),
        root_u32(1, 0),
        root_u32(2, 1),
        root_u32(3, 2),
        cmp(4, ComparePredicate::Ne, 1, 0),
        cmp(10, ComparePredicate::Ne, 2, 0),
        sel(5, 4, 1, 3),
        bin(6, ScalarType::U32, BinaryOp::Mul, 5, 2),
        sel(7, 4, 6, 5),
        bin(8, ScalarType::U32, BinaryOp::Add, 7, 2),
        sel(9, 4, 8, 7),
        sel(11, 10, 9, 3),
        store_u32(11, None),
        void_inst(IrOp::Return),
    ]);

    fold_select_chains(&mut module);
    eliminate_dead_instructions(&mut module);

    assert_eq!(count_selects(&module), 2);
    assert_eq!(
        find_op(&module, 6),
        Some(&IrOp::Binary {
            op: BinaryOp::Mul,
            lhs: ValueId(1),
            rhs: ValueId(2),
        })
    );
    assert_eq!(
        find_op(&module, 8),
        Some(&IrOp::Binary {
            op: BinaryOp::Add,
            lhs: ValueId(6),
            rhs: ValueId(2),
        })
    );
    assert_eq!(
        find_op(&module, 9),
        Some(&IrOp::Select {
            cond: ValueId(4),
            if_true: ValueId(8),
            if_false: ValueId(3),
        })
    );
}

#[test]
fn unwraps_through_bool_and_short_circuit_and_nested_select() {
    let mut module = single_block(vec![
        inst(0, ScalarType::U32, IrOp::Const { bits: 0 }),
        root_u32(1, 0),
        root_u32(2, 1),
        cmp(3, ComparePredicate::Ne, 1, 0),
        sel(4, 3, 1, 2),
        cmp(5, ComparePredicate::Eq, 4, 0),
        bin(6, ScalarType::Bool, BinaryOp::BitAnd, 3, 5),
        sel(7, 6, 4, 2),
        store_u32(7, None),
        void_inst(IrOp::Return),
    ]);

    fold_select_chains(&mut module);
    eliminate_dead_instructions(&mut module);

    assert_eq!(count_selects(&module), 1);
    assert_eq!(
        find_op(&module, 5),
        Some(&IrOp::Compare {
            predicate: ComparePredicate::Eq,
            lhs: ValueId(1),
            rhs: ValueId(0),
        })
    );
    assert_eq!(
        find_op(&module, 7),
        Some(&IrOp::Select {
            cond: ValueId(6),
            if_true: ValueId(1),
            if_false: ValueId(2),
        })
    );
}

#[test]
fn preserves_select_for_conflicting_predicates() {
    let mut module = single_block(vec![
        inst(0, ScalarType::U32, IrOp::Const { bits: 0 }),
        root_u32(1, 0),
        root_u32(2, 1),
        cmp(3, ComparePredicate::Ne, 1, 0),
        cmp(4, ComparePredicate::Ne, 2, 0),
        sel(5, 3, 1, 2),
        bin(6, ScalarType::U32, BinaryOp::Add, 5, 2),
        sel(7, 3, 6, 2),
        sel(8, 4, 6, 1),
        store_u32(7, None),
        store_u32(8, None),
        void_inst(IrOp::Return),
    ]);

    fold_select_chains(&mut module);
    eliminate_dead_instructions(&mut module);

    assert_eq!(
        find_op(&module, 6),
        Some(&IrOp::Binary {
            op: BinaryOp::Add,
            lhs: ValueId(5),
            rhs: ValueId(2),
        })
    );
}

#[test]
fn preserves_select_across_subgroup_div_rem_loads_and_ftoi_convert() {
    let mut module = single_block(vec![
        inst(0, ScalarType::U32, IrOp::Const { bits: 0 }),
        inst(1, ScalarType::U32, IrOp::Const { bits: 1 }),
        root_u32(2, 0),
        cmp(3, ComparePredicate::Ne, 2, 0),
        sel(4, 3, 2, 1),
        inst(
            5,
            ScalarType::U32,
            IrOp::Subgroup {
                op: SubgroupOp::BroadcastFirst,
                args: vec![ValueId(4)],
            },
        ),
        bin(6, ScalarType::U32, BinaryOp::Div, 2, 4),
        bin(7, ScalarType::U32, BinaryOp::Rem, 2, 4),
        inst(
            8,
            ScalarType::U32,
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(4),
                coherent: false,
            },
        ),
        inst(9, ScalarType::F32, IrOp::Bitcast { value: ValueId(2) }),
        inst(10, ScalarType::F32, IrOp::Const { bits: 0 }),
        inst(
            11,
            ScalarType::F32,
            IrOp::Select {
                cond: ValueId(3),
                if_true: ValueId(9),
                if_false: ValueId(10),
            },
        ),
        inst(12, ScalarType::U32, IrOp::Convert { value: ValueId(11) }),
        sel(13, 3, 5, 0),
        sel(14, 3, 6, 0),
        sel(15, 3, 7, 0),
        sel(16, 3, 8, 0),
        sel(17, 3, 12, 0),
        store_u32(13, None),
        store_u32(14, None),
        store_u32(15, None),
        store_u32(16, None),
        store_u32(17, None),
        void_inst(IrOp::Return),
    ]);

    fold_select_chains(&mut module);
    eliminate_dead_instructions(&mut module);

    assert_eq!(
        find_op(&module, 5),
        Some(&IrOp::Subgroup {
            op: SubgroupOp::BroadcastFirst,
            args: vec![ValueId(4)],
        })
    );
    assert_eq!(
        find_op(&module, 6),
        Some(&IrOp::Binary {
            op: BinaryOp::Div,
            lhs: ValueId(2),
            rhs: ValueId(4),
        })
    );
    assert_eq!(
        find_op(&module, 7),
        Some(&IrOp::Binary {
            op: BinaryOp::Rem,
            lhs: ValueId(2),
            rhs: ValueId(4),
        })
    );
    assert_eq!(
        find_op(&module, 8),
        Some(&IrOp::BufferLoad {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(4),
            coherent: false,
        })
    );
    assert_eq!(
        find_op(&module, 12),
        Some(&IrOp::Convert { value: ValueId(11) })
    );
}

#[test]
fn preserves_select_across_loop_phi_and_float_add_zero() {
    let mut module = module_with_blocks(vec![
        IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(0, ScalarType::U32, IrOp::Const { bits: 0 }),
                inst(1, ScalarType::F32, IrOp::Const { bits: 0 }),
                inst(2, ScalarType::Bool, IrOp::Const { bits: 1 }),
                root_u32(3, 0),
                inst(4, ScalarType::F32, IrOp::Bitcast { value: ValueId(3) }),
                bin(5, ScalarType::F32, BinaryOp::Add, 4, 1),
                inst(6, ScalarType::U32, IrOp::Bitcast { value: ValueId(5) }),
                store_u32(6, None),
                void_inst(IrOp::Branch { target: BlockId(1) }),
            ],
        },
        IrBlock {
            id: BlockId(1),
            instructions: vec![
                inst(
                    10,
                    ScalarType::Bool,
                    IrOp::Phi {
                        incoming: vec![(BlockId(0), ValueId(2)), (BlockId(1), ValueId(14))],
                    },
                ),
                inst(
                    11,
                    ScalarType::U32,
                    IrOp::Phi {
                        incoming: vec![(BlockId(0), ValueId(0)), (BlockId(1), ValueId(12))],
                    },
                ),
                sel(12, 10, 3, 11),
                sel(13, 10, 11, 0),
                cmp(14, ComparePredicate::Ne, 13, 0),
                store_u32(13, None),
                void_inst(IrOp::BranchConditional {
                    cond: ValueId(14),
                    true_target: BlockId(1),
                    false_target: BlockId(2),
                    merge_block: Some(BlockId(2)),
                }),
            ],
        },
        IrBlock {
            id: BlockId(2),
            instructions: vec![void_inst(IrOp::Return)],
        },
    ]);

    fold_select_chains(&mut module);
    eliminate_dead_instructions(&mut module);

    assert!(find_op(&module, 5).is_some());
    assert_eq!(
        find_op(&module, 11),
        Some(&IrOp::Phi {
            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(1), ValueId(12))],
        })
    );
    assert!(find_op(&module, 12).is_some());
}
