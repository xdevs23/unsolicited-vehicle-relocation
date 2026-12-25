// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{ExecutionMode, Op};
use uvr_shader_core::{
    AtomicOp, BinaryOp, BlockId, BuiltInKind, ComparePredicate, EmissionErrorKind, IrBlock, IrInst,
    IrModule, IrOp, IrType, MemoryScope, ResourceBinding, ResourceKind, ResourceRef, ScalarType,
    ShaderError, ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const U64_T: IrType = IrType::Scalar(ScalarType::U64);
const BOOL_T: IrType = IrType::Scalar(ScalarType::Bool);
const UVEC3_T: IrType = IrType::Vector {
    lanes: 3,
    scalar: ScalarType::U32,
};

fn make_module(
    stage: ShaderStage,
    wave_size: WaveSize,
    workgroup_size: [u32; 3],
    bindings: Vec<ResourceBinding>,
    blocks: Vec<IrBlock>,
) -> IrModule {
    IrModule {
        stage,
        hw_stage: stage,
        wave_size,
        workgroup_size,
        entry_block: BlockId(0),
        bindings,
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

fn blk(id: u32, instructions: Vec<IrInst>) -> IrBlock {
    IrBlock {
        id: BlockId(id),
        instructions,
    }
}

fn bin_u(id: u32, ty: IrType, op: BinaryOp, lhs: u32, rhs: u32) -> IrInst {
    val(
        id,
        ty,
        IrOp::Binary {
            op,
            lhs: ValueId(lhs),
            rhs: ValueId(rhs),
        },
    )
}

fn cmp_op(id: u32, predicate: ComparePredicate, lhs: u32, rhs: u32) -> IrInst {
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

fn sub_op(id: u32, ty: IrType, op: SubgroupOp, args: &[u32]) -> IrInst {
    val(
        id,
        ty,
        IrOp::Subgroup {
            op,
            args: args.iter().copied().map(ValueId).collect(),
        },
    )
}

pub(crate) fn extract_local_size(words: &[u32]) -> Option<[u32; 3]> {
    let spv = decode_spirv_module(words);
    spv.execution_modes.iter().find_map(|inst| {
        if inst.class.opcode == Op::ExecutionMode
            && inst.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::LocalSize))
            && let (
                Some(Operand::LiteralBit32(x)),
                Some(Operand::LiteralBit32(y)),
                Some(Operand::LiteralBit32(z)),
            ) = (
                inst.operands.get(2),
                inst.operands.get(3),
                inst.operands.get(4),
            )
        {
            Some([*x, *y, *z])
        } else {
            None
        }
    })
}

fn build_wave64_loop_blocks() -> Vec<IrBlock> {
    vec![
        blk(
            0,
            vec![
                val(0, U32_T, IrOp::Const { bits: 0 }),
                val(1, U32_T, IrOp::Const { bits: 1 }),
                val(2, U32_T, IrOp::Const { bits: 4 }),
                val(3, U32_T, IrOp::Const { bits: 63 }),
                val(
                    4,
                    UVEC3_T,
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId),
                ),
                val(
                    5,
                    U32_T,
                    IrOp::Extract {
                        vector: ValueId(4),
                        index: 0,
                    },
                ),
                void_op(IrOp::Branch { target: BlockId(1) }),
            ],
        ),
        blk(
            1,
            vec![
                val(
                    10,
                    U32_T,
                    IrOp::Phi {
                        incoming: vec![(BlockId(0), ValueId(0)), (BlockId(2), ValueId(20))],
                    },
                ),
                val(
                    11,
                    U32_T,
                    IrOp::Phi {
                        incoming: vec![(BlockId(0), ValueId(5)), (BlockId(2), ValueId(21))],
                    },
                ),
                sub_op(12, U32_T, SubgroupOp::Broadcast, &[11, 3]),
                bin_u(13, U32_T, BinaryOp::Add, 10, 12),
                cmp_op(14, ComparePredicate::Lt, 10, 2),
                void_op(IrOp::LoopMerge {
                    merge_block: BlockId(3),
                    continue_block: BlockId(2),
                }),
                void_op(IrOp::BranchConditional {
                    cond: ValueId(14),
                    true_target: BlockId(2),
                    false_target: BlockId(3),
                    merge_block: None,
                }),
            ],
        ),
        blk(
            2,
            vec![
                void_op(IrOp::Barrier {
                    execution: Some(MemoryScope::Workgroup),
                    memory: MemoryScope::Workgroup,
                }),
                bin_u(20, U32_T, BinaryOp::Add, 10, 1),
                bin_u(21, U32_T, BinaryOp::Add, 11, 13),
                void_op(IrOp::Branch { target: BlockId(1) }),
            ],
        ),
        blk(
            3,
            vec![
                bin_u(30, U32_T, BinaryOp::Shl, 5, 2),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(30),
                    value: ValueId(11),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        ),
    ]
}

#[test]
fn wave64_compute_loop_scalar_phi_readlane63_barrier_validates() {
    let module = make_module(
        ShaderStage::Compute,
        WaveSize::Wave64,
        [128, 1, 1],
        vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        build_wave64_loop_blocks(),
    );
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected Wave64 loop shader to emulate cleanly, got {err}"),
    };
    assert_eq!(bin.required_subgroup_size, Some(32));
    assert!(bin.require_full_subgroups);
    assert_eq!(bin.workgroup_x_divisor, 2);
    assert_eq!(extract_local_size(&bin.words), Some([64, 1, 1]));
    let body_ops = collect_body_ops(&bin.words);
    assert!(body_ops.contains(&Op::ControlBarrier));
    assert_eq!(body_ops.iter().filter(|&&op| op == Op::Phi).count(), 3);
    validate_spirv(&bin.words);
}

#[test]
fn wave64_compute_linearized_2d_and_3d_workgroups_validate() {
    for (wg, expected_local) in [
        ([8, 8, 1], [32, 1, 1]),
        ([32, 2, 1], [32, 1, 1]),
        ([4, 4, 4], [32, 1, 1]),
    ] {
        let block = blk(
            0,
            vec![
                val(
                    0,
                    UVEC3_T,
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId),
                ),
                val(
                    1,
                    UVEC3_T,
                    IrOp::LoadBuiltIn(BuiltInKind::GlobalInvocationId),
                ),
                val(
                    2,
                    U32_T,
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                ),
                val(
                    3,
                    U32_T,
                    IrOp::Extract {
                        vector: ValueId(0),
                        index: 1,
                    },
                ),
                val(
                    4,
                    U32_T,
                    IrOp::Extract {
                        vector: ValueId(1),
                        index: 2,
                    },
                ),
                bin_u(5, U32_T, BinaryOp::Add, 3, 4),
                val(6, U32_T, IrOp::Const { bits: 36 }),
                sub_op(7, U32_T, SubgroupOp::Broadcast, &[5, 6]),
                val(8, U32_T, IrOp::Const { bits: 2 }),
                bin_u(9, U32_T, BinaryOp::Shl, 2, 8),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(9),
                    value: ValueId(7),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        );
        let module = make_module(
            ShaderStage::Compute,
            WaveSize::Wave64,
            wg,
            vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
            vec![block],
        );
        let bin = match emit_via_registry(&module, &target_wave32_max()) {
            Ok(b) => b,
            Err(err) => panic!("expected {wg:?} to emulate cleanly, got {err}"),
        };
        assert_eq!(bin.required_subgroup_size, Some(32));
        assert!(bin.require_full_subgroups);
        assert_eq!(extract_local_size(&bin.words), Some(expected_local));
        validate_spirv(&bin.words);
    }
}

#[test]
fn linearized_emulation_respects_max_compute_workgroup_subgroups() {
    let mut target = target_wave32_max();
    target.max_compute_workgroup_subgroups = Some(3);
    let module = make_module(
        ShaderStage::Compute,
        WaveSize::Wave64,
        [16, 16, 1],
        Vec::new(),
        vec![blk(
            0,
            vec![
                sub_op(0, U32_T, SubgroupOp::LaneId, &[]),
                void_op(IrOp::Return),
            ],
        )],
    );
    assert_eq!(
        emit_via_registry(&module, &target),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        })
    );
    target.max_compute_workgroup_subgroups = Some(4);
    let bin = match emit_via_registry(&module, &target) {
        Ok(b) => b,
        Err(err) => panic!("expected [16,16,1] with 4 subgroups allowed to emit, got {err}"),
    };
    assert_eq!(extract_local_size(&bin.words), Some([128, 1, 1]));
    validate_spirv(&bin.words);
}

#[test]
fn wave64_fragment_lane_local_narrows_to_wave32() {
    let module = make_module(
        ShaderStage::Fragment,
        WaveSize::Wave64,
        [1, 1, 1],
        Vec::new(),
        vec![blk(
            0,
            vec![
                val(0, BOOL_T, IrOp::Const { bits: 1 }),
                sub_op(1, U64_T, SubgroupOp::Ballot, &[0]),
                sub_op(2, U32_T, SubgroupOp::LaneId, &[]),
                val(3, U64_T, IrOp::Convert { value: ValueId(2) }),
                bin_u(4, U64_T, BinaryOp::ShrLogical, 1, 3),
                val(5, U64_T, IrOp::Const { bits: 1 }),
                bin_u(6, U64_T, BinaryOp::BitAnd, 4, 5),
                val(7, U64_T, IrOp::Const { bits: 0 }),
                cmp_op(8, ComparePredicate::Ne, 6, 7),
                val(
                    9,
                    IrType::Scalar(ScalarType::F32),
                    IrOp::Const {
                        bits: u64::from(1.0_f32.to_bits()),
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(9),
                    predicate: Some(ValueId(8)),
                }),
                void_op(IrOp::Return),
            ],
        )],
    );
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected lane-local Wave64 fragment to narrow to Wave32, got {err}"),
    };
    assert_eq!(bin.workgroup_x_divisor, 1);
    validate_spirv(&bin.words);
}

#[test]
fn wave64_fragment_mbcnt_hi_narrows_to_wave32_while_lane_index_rejects() {
    let mbcnt_hi = make_module(
        ShaderStage::Fragment,
        WaveSize::Wave64,
        [1, 1, 1],
        Vec::new(),
        vec![blk(
            0,
            vec![
                sub_op(0, U32_T, SubgroupOp::LaneId, &[]),
                val(1, U32_T, IrOp::Const { bits: 32 }),
                cmp_op(2, ComparePredicate::Ge, 0, 1),
                void_op(IrOp::Return),
            ],
        )],
    );
    let bin = match emit_via_registry(&mbcnt_hi, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected mbcnt_hi Wave64 fragment to narrow to Wave32, got {err}"),
    };
    assert_eq!(bin.workgroup_x_divisor, 1);
    validate_spirv(&bin.words);

    let lane_indexed = make_module(
        ShaderStage::Fragment,
        WaveSize::Wave64,
        [1, 1, 1],
        Vec::new(),
        vec![blk(
            0,
            vec![
                val(0, U32_T, IrOp::Const { bits: 1 }),
                sub_op(1, U32_T, SubgroupOp::LaneId, &[]),
                sub_op(2, U32_T, SubgroupOp::Shuffle, &[0, 1]),
                void_op(IrOp::Return),
            ],
        )],
    );
    assert_eq!(
        emit_via_registry(&lane_indexed, &target_wave32_max()),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        })
    );
}

#[test]
fn native_broadcast_rejects_const_lane_at_or_above_subgroup_size() {
    let target = target_wave32_max();
    for bad_lane in [32u64, 63u64] {
        let module = make_module(
            ShaderStage::Compute,
            WaveSize::Wave32,
            [32, 1, 1],
            Vec::new(),
            vec![blk(
                0,
                vec![
                    val(0, U32_T, IrOp::Const { bits: 1 }),
                    val(1, U32_T, IrOp::Const { bits: bad_lane }),
                    sub_op(2, U32_T, SubgroupOp::Broadcast, &[0, 1]),
                    void_op(IrOp::Return),
                ],
            )],
        );
        assert_eq!(
            emit_via_registry(&module, &target),
            Err(ShaderError::EmissionFailed {
                stage: ShaderStage::Compute,
                reason: EmissionErrorKind::UnsupportedWaveLowering,
            })
        );
    }
}

#[test]
fn split_x_wave64_emulation_emits_two_atomics_for_uniform_unpredicated_atomic() {
    let module = make_module(
        ShaderStage::Compute,
        WaveSize::Wave64,
        [64, 1, 1],
        vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        vec![blk(
            0,
            vec![
                val(0, U32_T, IrOp::Const { bits: 0 }),
                val(1, U32_T, IrOp::Const { bits: 1 }),
                val(2, U32_T, IrOp::Const { bits: 2 }),
                sub_op(3, U32_T, SubgroupOp::LaneId, &[]),
                val(
                    4,
                    U32_T,
                    IrOp::BufferAtomic {
                        op: AtomicOp::Add,
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        value: ValueId(1),
                        predicate: None,
                    },
                ),
                bin_u(5, U32_T, BinaryOp::Shl, 3, 2),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(5),
                    value: ValueId(4),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        )],
    );
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected SplitX uniform atomic to emit cleanly, got {err}"),
    };
    assert_eq!(extract_local_size(&bin.words), Some([32, 1, 1]));
    let atomic_count = collect_body_ops(&bin.words)
        .into_iter()
        .filter(|&op| op == Op::AtomicIAdd)
        .count();
    assert_eq!(atomic_count, 2);
    validate_spirv(&bin.words);
}
