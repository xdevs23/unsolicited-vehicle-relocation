// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use spirv::Op;
use uvr_shader_core::{
    BinaryOp, BlockId, BuiltInKind, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType,
    MemoryScope, MeshContract, MeshOutputTopology, RootArgumentKind, RootArgumentLayout,
    ScalarType, ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::barrier_uniformity::compute_non_uniform_barrier_blocks;
use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::validate_spirv;

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const U64_T: IrType = IrType::Scalar(ScalarType::U64);
const BOOL_T: IrType = IrType::Scalar(ScalarType::Bool);
const UVEC3_T: IrType = IrType::Vector {
    lanes: 3,
    scalar: ScalarType::U32,
};

fn count_body_op(words: &[u32], op: Op) -> usize {
    let spv = decode_spirv_module(words);
    spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter(|inst| inst.class.opcode == op)
        .count()
}

fn assert_emitted_barriers(module: &IrModule, control: usize, memory: usize) {
    let Ok(bin) = emit_via_registry(module, &target_wave32_max()) else {
        panic!("barrier test module must emit");
    };
    validate_spirv(&bin.words);
    assert_eq!(count_body_op(&bin.words, Op::ControlBarrier), control);
    assert_eq!(count_body_op(&bin.words, Op::MemoryBarrier), memory);
}

fn blk(id: u32, instructions: Vec<IrInst>) -> IrBlock {
    IrBlock {
        id: BlockId(id),
        instructions,
    }
}

fn br(target: u32) -> IrInst {
    void_op(IrOp::Branch {
        target: BlockId(target),
    })
}

fn br_cond(cond: u32, t: u32, f: u32, merge: Option<u32>) -> IrInst {
    void_op(IrOp::BranchConditional {
        cond: ValueId(cond),
        true_target: BlockId(t),
        false_target: BlockId(f),
        merge_block: merge.map(BlockId),
    })
}

fn cmp(id: u32, predicate: ComparePredicate, lhs: u32, rhs: u32) -> IrInst {
    val(
        id,
        BOOL_T,
        IrOp::Compare {
            predicate,
            lhs: ValueId(lhs),
            rhs: ValueId(rhs),
        },
    )
}

fn wg_barrier() -> IrInst {
    void_op(IrOp::Barrier {
        execution: Some(MemoryScope::Workgroup),
        memory: MemoryScope::Workgroup,
    })
}

fn compute_module(blocks: Vec<IrBlock>, root_argument_layout: RootArgumentLayout) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout,
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

fn mesh_module(wave_size: WaveSize, blocks: Vec<IrBlock>) -> IrModule {
    IrModule {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        wave_size,
        workgroup_size: [128, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: Some(MeshContract {
            threads: 128,
            max_vertices: 64,
            max_primitives: 32,
            topology: MeshOutputTopology::Triangles,
            lds_bytes: 256,
            mesh_stride: 64,
            outputs: Vec::new(),
        }),
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

fn loop_with_barrier_module(
    mut entry_setup: Vec<IrInst>,
    limit_val: u32,
    root_layout: RootArgumentLayout,
) -> IrModule {
    entry_setup.push(val(20, U32_T, IrOp::Const { bits: 0 }));
    entry_setup.push(val(21, U32_T, IrOp::Const { bits: 1 }));
    entry_setup.push(br(1));
    compute_module(
        vec![
            blk(0, entry_setup),
            blk(
                1,
                vec![
                    val(
                        22,
                        U32_T,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(20)), (BlockId(1), ValueId(23))],
                        },
                    ),
                    wg_barrier(),
                    val(
                        23,
                        U32_T,
                        IrOp::Binary {
                            op: BinaryOp::Add,
                            lhs: ValueId(22),
                            rhs: ValueId(21),
                        },
                    ),
                    cmp(24, ComparePredicate::Lt, 23, limit_val),
                    void_op(IrOp::LoopMerge {
                        merge_block: BlockId(2),
                        continue_block: BlockId(1),
                    }),
                    br_cond(24, 1, 2, None),
                ],
            ),
            blk(2, vec![void_op(IrOp::Return)]),
        ],
        root_layout,
    )
}

#[test]
fn non_uniform_local_index_branch_downgrades_workgroup_barrier_to_memory_barrier() {
    let module = compute_module(
        vec![
            blk(
                0,
                vec![
                    val(
                        0,
                        U32_T,
                        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                    ),
                    val(1, U32_T, IrOp::Const { bits: 0 }),
                    cmp(2, ComparePredicate::Eq, 0, 1),
                    br_cond(2, 1, 2, Some(2)),
                ],
            ),
            blk(1, vec![wg_barrier(), br(2)]),
            blk(2, vec![void_op(IrOp::Return)]),
        ],
        RootArgumentLayout::default(),
    );
    assert_emitted_barriers(&module, 0, 1);
}

#[test]
fn non_uniform_ballot_branch_downgrades_conditional_barrier_and_keeps_merge_barrier() {
    let module = compute_module(
        vec![
            blk(
                0,
                vec![
                    val(
                        0,
                        U32_T,
                        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                    ),
                    val(1, U32_T, IrOp::Const { bits: 0 }),
                    cmp(2, ComparePredicate::Eq, 0, 1),
                    val(
                        3,
                        U64_T,
                        IrOp::Subgroup {
                            op: SubgroupOp::Ballot,
                            args: vec![ValueId(2)],
                        },
                    ),
                    val(4, U64_T, IrOp::Const { bits: 0 }),
                    cmp(5, ComparePredicate::Ne, 3, 4),
                    br_cond(5, 1, 2, Some(2)),
                ],
            ),
            blk(1, vec![wg_barrier(), br(2)]),
            blk(2, vec![wg_barrier(), void_op(IrOp::Return)]),
        ],
        RootArgumentLayout::default(),
    );
    assert_emitted_barriers(&module, 1, 1);
}

#[test]
fn control_dependent_phi_propagates_non_uniformity_to_downstream_barrier_branch() {
    let module = compute_module(
        vec![
            blk(
                0,
                vec![
                    val(
                        0,
                        U32_T,
                        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                    ),
                    val(1, U32_T, IrOp::Const { bits: 0 }),
                    val(2, U32_T, IrOp::Const { bits: 1 }),
                    cmp(3, ComparePredicate::Eq, 0, 1),
                    br_cond(3, 1, 2, Some(3)),
                ],
            ),
            blk(1, vec![br(3)]),
            blk(2, vec![br(3)]),
            blk(
                3,
                vec![
                    val(
                        4,
                        U32_T,
                        IrOp::Phi {
                            incoming: vec![(BlockId(1), ValueId(1)), (BlockId(2), ValueId(2))],
                        },
                    ),
                    cmp(5, ComparePredicate::Eq, 4, 2),
                    br_cond(5, 4, 5, Some(5)),
                ],
            ),
            blk(4, vec![wg_barrier(), br(5)]),
            blk(5, vec![void_op(IrOp::Return)]),
        ],
        RootArgumentLayout::default(),
    );
    assert_emitted_barriers(&module, 0, 1);
}

#[test]
fn uniform_workgroup_id_and_root_constant_branches_keep_control_barrier() {
    let module = compute_module(
        vec![
            blk(
                0,
                vec![
                    val(0, UVEC3_T, IrOp::LoadBuiltIn(BuiltInKind::WorkgroupId)),
                    val(
                        1,
                        U32_T,
                        IrOp::Extract {
                            vector: ValueId(0),
                            index: 0,
                        },
                    ),
                    val(
                        2,
                        U32_T,
                        IrOp::LoadRootConstant {
                            parameter: 0,
                            dword: 0,
                        },
                    ),
                    val(
                        3,
                        U32_T,
                        IrOp::Binary {
                            op: BinaryOp::Add,
                            lhs: ValueId(1),
                            rhs: ValueId(2),
                        },
                    ),
                    val(4, U32_T, IrOp::Const { bits: 0 }),
                    cmp(5, ComparePredicate::Ne, 3, 4),
                    br_cond(5, 1, 2, Some(2)),
                ],
            ),
            blk(1, vec![wg_barrier(), br(2)]),
            blk(2, vec![wg_barrier(), void_op(IrOp::Return)]),
        ],
        RootArgumentLayout::new(vec![RootArgumentKind::RootConstants {
            num_32bit_values: 1,
        }]),
    );
    assert_emitted_barriers(&module, 2, 0);
}

#[test]
fn non_uniform_loop_barrier_downgrades_while_uniform_loop_barrier_stays_control_barrier() {
    let root_layout = RootArgumentLayout::new(vec![RootArgumentKind::RootConstants {
        num_32bit_values: 1,
    }]);
    let uniform_loop = loop_with_barrier_module(
        vec![val(
            0,
            U32_T,
            IrOp::LoadRootConstant {
                parameter: 0,
                dword: 0,
            },
        )],
        0,
        root_layout.clone(),
    );
    assert_emitted_barriers(&uniform_loop, 1, 0);

    let non_uniform_loop = loop_with_barrier_module(
        vec![val(
            0,
            U32_T,
            IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
        )],
        0,
        root_layout,
    );
    assert_emitted_barriers(&non_uniform_loop, 0, 1);
}

#[test]
fn broadcast_first_of_uniform_root_constant_keeps_loop_control_barrier() {
    let root_layout = RootArgumentLayout::new(vec![RootArgumentKind::RootConstants {
        num_32bit_values: 1,
    }]);
    let module = loop_with_barrier_module(
        vec![
            val(
                0,
                U32_T,
                IrOp::LoadRootConstant {
                    parameter: 0,
                    dword: 0,
                },
            ),
            val(
                1,
                U32_T,
                IrOp::Subgroup {
                    op: SubgroupOp::BroadcastFirst,
                    args: vec![ValueId(0)],
                },
            ),
        ],
        1,
        root_layout,
    );
    assert_emitted_barriers(&module, 1, 0);
}

#[test]
fn shared_load_at_uniform_offset_after_barrier_keeps_loop_control_barrier() {
    let module = loop_with_barrier_module(
        vec![
            val(0, U32_T, IrOp::Const { bits: 0 }),
            val(1, U32_T, IrOp::Const { bits: 4 }),
            void_op(IrOp::SharedStore {
                byte_offset: ValueId(0),
                value: ValueId(1),
                predicate: None,
            }),
            wg_barrier(),
            val(
                2,
                U32_T,
                IrOp::SharedLoad {
                    byte_offset: ValueId(0),
                },
            ),
        ],
        2,
        RootArgumentLayout::default(),
    );
    assert_emitted_barriers(&module, 2, 0);
}

#[test]
fn exitless_loop_header_with_internal_non_uniform_branch_keeps_control_barrier() {
    let probe = compute_module(
        vec![
            blk(
                0,
                vec![
                    val(
                        0,
                        U32_T,
                        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                    ),
                    val(1, U32_T, IrOp::Const { bits: 32 }),
                    cmp(2, ComparePredicate::Lt, 0, 1),
                    br(1),
                ],
            ),
            blk(1, vec![wg_barrier(), br_cond(2, 2, 3, None)]),
            blk(2, vec![br(1)]),
            blk(3, vec![br(1)]),
        ],
        RootArgumentLayout::default(),
    );
    assert_eq!(compute_non_uniform_barrier_blocks(&probe), BTreeSet::new());

    let arm_probe = compute_module(
        vec![
            blk(
                0,
                vec![
                    val(
                        0,
                        U32_T,
                        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                    ),
                    val(1, U32_T, IrOp::Const { bits: 32 }),
                    cmp(2, ComparePredicate::Lt, 0, 1),
                    br(1),
                ],
            ),
            blk(1, vec![wg_barrier(), br_cond(2, 2, 3, None)]),
            blk(2, vec![wg_barrier(), br(1)]),
            blk(3, vec![wg_barrier(), br(1)]),
        ],
        RootArgumentLayout::default(),
    );
    assert_eq!(
        compute_non_uniform_barrier_blocks(&arm_probe),
        BTreeSet::from([BlockId(2), BlockId(3)])
    );
}

#[test]
fn mesh_shader_downgrades_conditional_barrier_and_keeps_uniform_body_barrier() {
    let module = mesh_module(
        WaveSize::Wave64,
        vec![
            blk(
                0,
                vec![
                    val(
                        0,
                        U32_T,
                        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                    ),
                    val(1, U32_T, IrOp::Const { bits: 64 }),
                    cmp(2, ComparePredicate::Lt, 0, 1),
                    br_cond(2, 1, 2, Some(2)),
                ],
            ),
            blk(1, vec![wg_barrier(), br(2)]),
            blk(2, vec![wg_barrier(), void_op(IrOp::Return)]),
        ],
    );
    assert_emitted_barriers(&module, 1, 1);
}
