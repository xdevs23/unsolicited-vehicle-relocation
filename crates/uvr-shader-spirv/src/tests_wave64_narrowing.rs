// SPDX-License-Identifier: MIT

use spirv::Op;
use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags};
use uvr_shader_core::{
    BinaryOp, BlockId, BuiltInKind, ComparePredicate, EmissionErrorKind, IrBlock, IrInst, IrModule,
    IrOp, IrType, ResourceKind, ResourceRef, ScalarType, ShaderError, ShaderStage, SubgroupOp,
    ValueId, WaveSize,
};

use crate::tests::{emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};
use crate::tests_wave64_emulation::extract_local_size;

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const U64_T: IrType = IrType::Scalar(ScalarType::U64);
const BOOL_T: IrType = IrType::Scalar(ScalarType::Bool);
const UVEC3_T: IrType = IrType::Vector {
    lanes: 3,
    scalar: ScalarType::U32,
};

fn wave64_compute_module(workgroup_size: [u32; 3], instructions: Vec<IrInst>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave64,
        workgroup_size,
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

fn lane_scoped_body() -> Vec<IrInst> {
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
        val(
            5,
            U32_T,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: ValueId(3),
                rhs: ValueId(4),
            },
        ),
        val(
            6,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        val(7, U32_T, IrOp::Const { bits: 32 }),
        val(
            8,
            BOOL_T,
            IrOp::Compare {
                predicate: ComparePredicate::Ge,
                lhs: ValueId(6),
                rhs: ValueId(7),
            },
        ),
        val(
            9,
            U64_T,
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                args: vec![ValueId(8)],
            },
        ),
        val(
            10,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::BroadcastFirst,
                args: vec![ValueId(5)],
            },
        ),
        val(11, U32_T, IrOp::Const { bits: 2 }),
        val(
            12,
            U32_T,
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs: ValueId(2),
                rhs: ValueId(11),
            },
        ),
        val(13, U32_T, IrOp::Convert { value: ValueId(9) }),
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(12),
            value: ValueId(13),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ]
}

fn lane_indexed_body(op: SubgroupOp) -> Vec<IrInst> {
    vec![
        val(0, U32_T, IrOp::Const { bits: 7 }),
        val(
            1,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        val(
            2,
            U32_T,
            IrOp::Subgroup {
                op,
                args: vec![ValueId(0), ValueId(1)],
            },
        ),
        void_op(IrOp::Return),
    ]
}

fn count_op(ops: &[Op], op: Op) -> usize {
    ops.iter().filter(|&&body_op| body_op == op).count()
}

fn unsupported_wave_lowering(stage: ShaderStage) -> ShaderError {
    ShaderError::EmissionFailed {
        stage,
        reason: EmissionErrorKind::UnsupportedWaveLowering,
    }
}

fn const_broadcast_body(lane: u64) -> Vec<IrInst> {
    vec![
        val(0, U32_T, IrOp::Const { bits: 7 }),
        val(1, U32_T, IrOp::Const { bits: lane }),
        val(
            2,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::Broadcast,
                args: vec![ValueId(0), ValueId(1)],
            },
        ),
        void_op(IrOp::Return),
    ]
}

#[test]
fn wave64_compute_workgroup_of_32_threads_runs_as_one_pinned_wave32_subgroup() {
    let module = wave64_compute_module([8, 4, 1], lane_scoped_body());
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected 8x4x1 wave64 compute to narrow to wave32, got {err}"),
    };
    assert_eq!(bin.required_subgroup_size, Some(32));
    assert!(bin.require_full_subgroups);
    assert_eq!(bin.workgroup_x_divisor, 1);
    assert_eq!(extract_local_size(&bin.words), Some([32, 1, 1]));
    let ops = collect_body_ops(&bin.words);
    assert_eq!(count_op(&ops, Op::GroupNonUniformBallot), 1);
    assert_eq!(count_op(&ops, Op::GroupNonUniformBroadcastFirst), 1);
    assert_eq!(count_op(&ops, Op::Phi), 0);
    assert!(ops.contains(&Op::UMod));
    assert!(ops.contains(&Op::UDiv));
    validate_spirv(&bin.words);
}

#[test]
fn wave64_compute_workgroup_of_32_threads_along_x_keeps_its_shape_without_remap() {
    let module = wave64_compute_module([32, 1, 1], lane_scoped_body());
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected 32x1x1 wave64 compute to narrow to wave32, got {err}"),
    };
    assert_eq!(bin.required_subgroup_size, Some(32));
    assert!(bin.require_full_subgroups);
    assert_eq!(bin.workgroup_x_divisor, 1);
    assert_eq!(extract_local_size(&bin.words), Some([32, 1, 1]));
    let ops = collect_body_ops(&bin.words);
    assert_eq!(count_op(&ops, Op::GroupNonUniformBallot), 1);
    assert!(!ops.contains(&Op::UMod));
    assert!(!ops.contains(&Op::UDiv));
    validate_spirv(&bin.words);
}

#[test]
fn wave64_compute_workgroup_within_smallest_subgroup_keeps_shape_without_pin() {
    for workgroup_size in [[16, 1, 1], [1, 1, 1]] {
        let module = wave64_compute_module(workgroup_size, lane_scoped_body());
        let bin = match emit_via_registry(&module, &target_wave32_max()) {
            Ok(b) => b,
            Err(err) => panic!("expected {workgroup_size:?} to narrow to wave32, got {err}"),
        };
        assert_eq!(bin.required_subgroup_size, None);
        assert!(!bin.require_full_subgroups);
        assert_eq!(bin.workgroup_x_divisor, 1);
        assert_eq!(extract_local_size(&bin.words), Some(workgroup_size));
        let ops = collect_body_ops(&bin.words);
        assert_eq!(count_op(&ops, Op::GroupNonUniformBallot), 1);
        assert_eq!(count_op(&ops, Op::GroupNonUniformBroadcastFirst), 1);
        assert!(!ops.contains(&Op::UMod));
        assert!(!ops.contains(&Op::UDiv));
        validate_spirv(&bin.words);
    }
    let oob_unpinned = wave64_compute_module([16, 1, 1], const_broadcast_body(20));
    assert_eq!(
        emit_via_registry(&oob_unpinned, &target_wave32_max()),
        Err(unsupported_wave_lowering(ShaderStage::Compute))
    );
}

#[test]
fn wave64_compute_non_power_of_two_and_2d_sub_wave32_workgroups_pin_wave32() {
    let module_1d = wave64_compute_module([24, 1, 1], lane_scoped_body());
    let bin_1d = match emit_via_registry(&module_1d, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected 24x1x1 to narrow to pinned wave32, got {err}"),
    };
    assert_eq!(bin_1d.required_subgroup_size, Some(32));
    assert!(!bin_1d.require_full_subgroups);
    assert_eq!(extract_local_size(&bin_1d.words), Some([24, 1, 1]));
    let ops_1d = collect_body_ops(&bin_1d.words);
    assert!(!ops_1d.contains(&Op::UMod));
    assert!(!ops_1d.contains(&Op::UDiv));
    validate_spirv(&bin_1d.words);

    let mut target = target_wave32_max();
    target.subgroup_min_size = Some(8);
    let module_2d = wave64_compute_module([8, 2, 1], lane_scoped_body());
    let bin_2d = match emit_via_registry(&module_2d, &target) {
        Ok(b) => b,
        Err(err) => panic!("expected 8x2x1 to narrow to pinned wave32, got {err}"),
    };
    assert_eq!(bin_2d.required_subgroup_size, Some(32));
    assert!(!bin_2d.require_full_subgroups);
    assert_eq!(extract_local_size(&bin_2d.words), Some([16, 1, 1]));
    let ops_2d = collect_body_ops(&bin_2d.words);
    assert!(ops_2d.contains(&Op::UMod));
    assert!(ops_2d.contains(&Op::UDiv));
    validate_spirv(&bin_2d.words);
}

#[test]
fn wave64_lane_index_takes_precedence_over_active_lanes_and_allows_low_const_broadcast() {
    let mut narrowing_only = target_wave32_max();
    narrowing_only
        .subgroup_controls
        .remove(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS);
    for op in [SubgroupOp::Broadcast, SubgroupOp::Shuffle] {
        let module = wave64_compute_module([32, 1, 1], lane_indexed_body(op));
        assert_eq!(
            emit_via_registry(&module, &narrowing_only),
            Err(unsupported_wave_lowering(ShaderStage::Compute))
        );
        let emulated = match emit_via_registry(&module, &target_wave32_max()) {
            Ok(b) => b,
            Err(err) => panic!("expected [32,1,1] {op:?} to use padded emulation, got {err}"),
        };
        assert_eq!(emulated.workgroup_x_divisor, 2);
        assert_eq!(extract_local_size(&emulated.words), Some([32, 1, 1]));
        validate_spirv(&emulated.words);
    }
    let lane_index_then_active = vec![
        val(0, U32_T, IrOp::Const { bits: 7 }),
        val(1, U32_T, IrOp::Const { bits: 40 }),
        val(
            2,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::Broadcast,
                args: vec![ValueId(0), ValueId(1)],
            },
        ),
        val(3, BOOL_T, IrOp::Const { bits: 1 }),
        val(
            4,
            BOOL_T,
            IrOp::Subgroup {
                op: SubgroupOp::Any,
                args: vec![ValueId(3)],
            },
        ),
        void_op(IrOp::Return),
    ];
    let active_then_lane_index = vec![
        val(0, BOOL_T, IrOp::Const { bits: 1 }),
        val(
            1,
            BOOL_T,
            IrOp::Subgroup {
                op: SubgroupOp::All,
                args: vec![ValueId(0)],
            },
        ),
        val(2, U32_T, IrOp::Const { bits: 7 }),
        val(3, U32_T, IrOp::Const { bits: 32 }),
        val(
            4,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::Broadcast,
                args: vec![ValueId(2), ValueId(3)],
            },
        ),
        void_op(IrOp::Return),
    ];
    for body in [lane_index_then_active, active_then_lane_index] {
        let module = wave64_compute_module([32, 1, 1], body);
        assert_eq!(
            emit_via_registry(&module, &narrowing_only),
            Err(unsupported_wave_lowering(ShaderStage::Compute))
        );
        let emulated = match emit_via_registry(&module, &target_wave32_max()) {
            Ok(b) => b,
            Err(err) => panic!("expected [32,1,1] cross-half op to emulate cleanly, got {err}"),
        };
        assert_eq!(emulated.workgroup_x_divisor, 2);
        validate_spirv(&emulated.words);
    }
    let low_broadcast = wave64_compute_module([32, 1, 1], const_broadcast_body(5));
    let bin = match emit_via_registry(&low_broadcast, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected const broadcast lane < 32 to narrow, got {err}"),
    };
    assert_eq!(bin.required_subgroup_size, Some(32));
    assert_eq!(bin.workgroup_x_divisor, 1);
    validate_spirv(&bin.words);
}

#[test]
fn wave64_workgroup_larger_than_one_wave32_subgroup_requires_full_subgroups_for_padded_emulation() {
    let mut narrowing_only = target_wave32_max();
    narrowing_only
        .subgroup_controls
        .remove(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS);
    let module = wave64_compute_module([48, 1, 1], lane_scoped_body());
    assert_eq!(
        emit_via_registry(&module, &narrowing_only),
        Err(unsupported_wave_lowering(ShaderStage::Compute))
    );
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected [48,1,1] to emulate with padded tail, got {err}"),
    };
    assert_eq!(bin.required_subgroup_size, Some(32));
    assert!(bin.require_full_subgroups);
    assert_eq!(bin.workgroup_x_divisor, 2);
    assert_eq!(extract_local_size(&bin.words), Some([32, 1, 1]));
    validate_spirv(&bin.words);
}

#[test]
fn wave64_workgroup_needing_a_pin_is_rejected_when_target_lacks_size_control() {
    let mut target = target_wave32_max();
    target
        .subgroup_controls
        .remove(SubgroupControlFlags::SIZE_CONTROL);
    let module = wave64_compute_module([32, 1, 1], lane_scoped_body());
    assert_eq!(
        emit_via_registry(&module, &target),
        Err(unsupported_wave_lowering(ShaderStage::Compute))
    );
}

#[test]
fn wave64_vertex_with_active_lanes_narrows_to_wave32_and_validates() {
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let vertex_module = |instructions: Vec<IrInst>| IrModule {
        stage: ShaderStage::Vertex,
        hw_stage: ShaderStage::Vertex,
        wave_size: WaveSize::Wave64,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    };
    let active_body = vec![
        val(
            0,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        val(1, U32_T, IrOp::Const { bits: 32 }),
        val(
            2,
            BOOL_T,
            IrOp::Compare {
                predicate: ComparePredicate::Ge,
                lhs: ValueId(0),
                rhs: ValueId(1),
            },
        ),
        val(
            3,
            BOOL_T,
            IrOp::Subgroup {
                op: SubgroupOp::Any,
                args: vec![ValueId(2)],
            },
        ),
        val(
            4,
            U64_T,
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                args: vec![ValueId(3)],
            },
        ),
        val(5, IrType::Scalar(ScalarType::F32), IrOp::Const { bits: 0 }),
        val(
            6,
            vec4_f32,
            IrOp::Construct {
                elements: vec![ValueId(5), ValueId(5), ValueId(5), ValueId(5)],
            },
        ),
        void_op(IrOp::StoreBuiltIn {
            kind: BuiltInKind::Position,
            value: ValueId(6),
            predicate: None,
        }),
        void_op(IrOp::Return),
    ];
    let mut radv_target = target_wave32_max();
    radv_target.subgroup_size = 32;
    radv_target.subgroup_min_size = Some(32);
    radv_target.subgroup_max_size = Some(64);
    radv_target.subgroup_required_size_stages = PipelineStageMask::COMPUTE;
    for target in [target_wave32_max(), radv_target] {
        let bin = match emit_via_registry(&vertex_module(active_body.clone()), &target) {
            Ok(b) => b,
            Err(err) => panic!("expected wave64 vertex with ActiveLanes to narrow, got {err}"),
        };
        assert_eq!(bin.required_subgroup_size, None);
        assert_eq!(bin.workgroup_x_divisor, 1);
        validate_spirv(&bin.words);
    }
    let bad_vertex = vertex_module(const_broadcast_body(40));
    assert_eq!(
        emit_via_registry(&bad_vertex, &target_wave32_max()),
        Err(unsupported_wave_lowering(ShaderStage::Vertex))
    );
}
