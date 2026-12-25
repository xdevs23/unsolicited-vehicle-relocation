// SPDX-License-Identifier: MIT

use rspirv::binary::parse_words;
use rspirv::dr::Loader;
use spirv::{Capability, ExecutionMode, Op};
use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, BuiltInKind, ComparePredicate, EmissionErrorKind, IrBlock,
    IrInst, IrModule, IrOp, IrType, LoweringFeatureFlags, LoweringTarget, MemoryScope,
    ResourceBinding, ResourceKind, ResourceRef, ScalarType, ShaderError, ShaderStage, SpirvBinary,
    SpirvEmitterSlot, SubgroupOp, ValueId, WaveSize,
};

use crate::register;

pub(crate) fn target_wave32_max() -> LoweringTarget {
    LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(16),
        subgroup_max_size: Some(32),
        max_compute_workgroup_subgroups: Some(64),
        max_compute_shared_memory_bytes: 32_768,
        max_uniform_buffer_bytes: 65_536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE | PipelineStageMask::MESH,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features: LoweringFeatureFlags::all(),
    }
}

pub(crate) fn val(id: u32, ty: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type: ty,
        op,
    }
}

pub(crate) fn void_op(op: IrOp) -> IrInst {
    IrInst {
        result: None,
        result_type: IrType::Void,
        op,
    }
}

pub(crate) fn emit_via_registry(
    module: &IrModule,
    target: &LoweringTarget,
) -> Result<SpirvBinary, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("spirv emitter must register into SpirvEmitterSlot");
    };
    emitter.emit(module, target)
}

pub(crate) fn decode_spirv_module(words: &[u32]) -> rspirv::dr::Module {
    let mut loader = Loader::new();
    if let Err(err) = parse_words(words, &mut loader) {
        panic!("emitted SPIR-V failed to parse: {err}");
    }
    loader.module()
}

pub(crate) fn has_capability(spv: &rspirv::dr::Module, cap: Capability) -> bool {
    spv.capabilities
        .iter()
        .any(|inst| inst.operands == [rspirv::dr::Operand::Capability(cap)])
}

fn build_wave_compute_module(wave_size: WaveSize, workgroup_size: [u32; 3]) -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let ballot_t = IrType::Scalar(if wave_size == WaveSize::Wave64 {
        ScalarType::U64
    } else {
        ScalarType::U32
    });
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size,
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    u32_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::LaneId,
                        args: Vec::new(),
                    },
                ),
                val(1, u32_t, IrOp::Const { bits: 4 }),
                val(
                    2,
                    IrType::Scalar(ScalarType::Bool),
                    IrOp::Compare {
                        predicate: ComparePredicate::Lt,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                val(
                    3,
                    ballot_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![ValueId(2)],
                    },
                ),
                val(4, u32_t, IrOp::Convert { value: ValueId(3) }),
                val(
                    5,
                    u32_t,
                    IrOp::Binary {
                        op: BinaryOp::Mul,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(5),
                    value: ValueId(4),
                    predicate: Some(ValueId(2)),
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn emits_wave32_native_and_wave64_emulated_compute_with_expected_metadata() {
    let target = target_wave32_max();
    let Ok(w32) = emit_via_registry(
        &build_wave_compute_module(WaveSize::Wave32, [64, 1, 1]),
        &target,
    ) else {
        panic!("wave32 compute must emit");
    };
    assert_eq!(w32.required_subgroup_size, Some(32));
    assert!(w32.require_full_subgroups);
    assert_eq!(w32.workgroup_x_divisor, 1);
    assert_eq!(w32.words[0], spirv::MAGIC_NUMBER);
    assert_eq!(w32.words[1], 0x0001_0500);
    let spv32 = decode_spirv_module(&w32.words);
    assert!(spv32.execution_modes.iter().any(|m| {
        m.operands.len() == 5
            && m.operands[1] == rspirv::dr::Operand::ExecutionMode(ExecutionMode::LocalSize)
            && m.operands[2] == rspirv::dr::Operand::LiteralBit32(64)
    }));

    let Ok(w64) = emit_via_registry(
        &build_wave_compute_module(WaveSize::Wave64, [64, 1, 1]),
        &target,
    ) else {
        panic!("wave64-on-wave32 compute must emit");
    };
    assert_eq!(w64.required_subgroup_size, Some(32));
    assert!(w64.require_full_subgroups);
    assert_eq!(w64.workgroup_x_divisor, 2);
    let spv64 = decode_spirv_module(&w64.words);
    assert!(has_capability(&spv64, Capability::Int64));
    assert!(has_capability(&spv64, Capability::GroupNonUniformBallot));
    assert!(spv64.execution_modes.iter().any(|m| {
        m.operands.len() == 5
            && m.operands[1] == rspirv::dr::Operand::ExecutionMode(ExecutionMode::LocalSize)
            && m.operands[2] == rspirv::dr::Operand::LiteralBit32(32)
    }));
}

#[test]
fn compute_full_subgroups_requires_workgroup_x_multiple_of_subgroup_size() {
    let target = target_wave32_max();
    let Ok(w8) = emit_via_registry(
        &build_wave_compute_module(WaveSize::Wave32, [8, 8, 1]),
        &target,
    ) else {
        panic!("8x8x1 wave32 compute must emit");
    };
    assert_eq!(w8.required_subgroup_size, Some(32));
    assert!(!w8.require_full_subgroups);

    let Ok(w64) = emit_via_registry(
        &build_wave_compute_module(WaveSize::Wave32, [64, 1, 1]),
        &target,
    ) else {
        panic!("64x1x1 wave32 compute must emit");
    };
    assert_eq!(w64.required_subgroup_size, Some(32));
    assert!(w64.require_full_subgroups);
}

#[test]
fn rejects_wave64_cross_half_subgroup_in_fragment_on_wave32_gpu() {
    let module = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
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
            instructions: vec![
                val(0, IrType::Scalar(ScalarType::U32), IrOp::Const { bits: 7 }),
                val(1, IrType::Scalar(ScalarType::U32), IrOp::Const { bits: 63 }),
                val(
                    2,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Subgroup {
                        op: SubgroupOp::Broadcast,
                        args: vec![ValueId(0), ValueId(1)],
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    };
    let res = emit_via_registry(&module, &target_wave32_max());
    assert_eq!(
        res,
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        })
    );
}

#[test]
fn widens_fp16_and_falls_back_from_demote_to_kill_when_device_lacks_features() {
    let f16_t = IrType::Scalar(ScalarType::F16);
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let module = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, f16_t, IrOp::Const { bits: 0x3C00 }),
                val(
                    1,
                    f16_t,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(0),
                        rhs: ValueId(0),
                    },
                ),
                val(
                    2,
                    IrType::Scalar(ScalarType::F32),
                    IrOp::Convert { value: ValueId(1) },
                ),
                val(3, IrType::Scalar(ScalarType::Bool), IrOp::Const { bits: 0 }),
                void_op(IrOp::Demote {
                    predicate: Some(ValueId(3)),
                }),
                val(
                    4,
                    vec4_f32,
                    IrOp::Construct {
                        elements: vec![ValueId(2), ValueId(2), ValueId(2), ValueId(2)],
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(4),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };

    let mut fallback_target = target_wave32_max();
    fallback_target.features.remove(
        LoweringFeatureFlags::FLOAT16
            | LoweringFeatureFlags::INT16
            | LoweringFeatureFlags::DEMOTE_TO_HELPER,
    );

    let Ok(bin) = emit_via_registry(&module, &fallback_target) else {
        panic!("fallback fragment shader must emit cleanly");
    };
    assert_eq!(bin.required_subgroup_size, None);
    assert_eq!(bin.workgroup_x_divisor, 1);
    let spv = decode_spirv_module(&bin.words);
    assert!(!has_capability(&spv, Capability::Float16));
    assert!(!has_capability(&spv, Capability::DemoteToHelperInvocation));
    assert!(
        spv.functions[0]
            .blocks
            .iter()
            .any(|b| { b.instructions.iter().any(|i| i.class.opcode == Op::Kill) })
    );

    let Ok(native_bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("native fp16+demote fragment shader must emit cleanly");
    };
    let native_spv = decode_spirv_module(&native_bin.words);
    assert!(has_capability(&native_spv, Capability::Float16));
    assert!(has_capability(
        &native_spv,
        Capability::DemoteToHelperInvocation
    ));
}

fn build_loop_header_block(u32_t: IrType) -> IrBlock {
    IrBlock {
        id: BlockId(1),
        instructions: vec![
            val(
                6,
                u32_t,
                IrOp::Phi {
                    incoming: vec![(BlockId(0), ValueId(0)), (BlockId(1), ValueId(7))],
                },
            ),
            val(
                7,
                u32_t,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: ValueId(6),
                    rhs: ValueId(2),
                },
            ),
            val(
                8,
                IrType::Scalar(ScalarType::Bool),
                IrOp::Compare {
                    predicate: ComparePredicate::Lt,
                    lhs: ValueId(7),
                    rhs: ValueId(1),
                },
            ),
            void_op(IrOp::LoopMerge {
                merge_block: BlockId(2),
                continue_block: BlockId(1),
            }),
            void_op(IrOp::BranchConditional {
                cond: ValueId(8),
                true_target: BlockId(1),
                false_target: BlockId(2),
                merge_block: None,
            }),
        ],
    }
}

fn build_loop_blocks(u32_t: IrType, vec3_u32: IrType) -> Vec<IrBlock> {
    vec![
        IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(1, u32_t, IrOp::Const { bits: 4 }),
                val(2, u32_t, IrOp::Const { bits: 1 }),
                val(
                    3,
                    vec3_u32,
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId),
                ),
                val(
                    4,
                    u32_t,
                    IrOp::Extract {
                        vector: ValueId(3),
                        index: 0,
                    },
                ),
                val(
                    5,
                    u32_t,
                    IrOp::Binary {
                        op: BinaryOp::Mul,
                        lhs: ValueId(4),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::Branch { target: BlockId(1) }),
            ],
        },
        build_loop_header_block(u32_t),
        IrBlock {
            id: BlockId(2),
            instructions: vec![
                void_op(IrOp::SharedStore {
                    byte_offset: ValueId(5),
                    value: ValueId(7),
                    predicate: None,
                }),
                void_op(IrOp::Barrier {
                    execution: Some(MemoryScope::Workgroup),
                    memory: MemoryScope::Workgroup,
                }),
                val(
                    9,
                    u32_t,
                    IrOp::SharedLoad {
                        byte_offset: ValueId(5),
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(5),
                    value: ValueId(9),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        },
    ]
}

#[test]
fn emits_structured_loop_with_phi_shared_memory_and_barrier() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let vec3_u32 = IrType::Vector {
        lanes: 3,
        scalar: ScalarType::U32,
    };
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: build_loop_blocks(u32_t, vec3_u32),
    };

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("loop+shared compute shader must emit");
    };
    let spv = decode_spirv_module(&bin.words);
    assert!(spv.functions[0].blocks.iter().any(|b| {
        b.instructions
            .first()
            .is_some_and(|i| i.class.opcode == Op::Phi && i.operands.len() == 4)
    }));
    assert!(spv.functions[0].blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| i.class.opcode == Op::ControlBarrier)
    }));
}
