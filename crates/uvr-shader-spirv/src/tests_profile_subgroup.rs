// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    Alignment, ApiVersion, DeviceKind, DeviceLimits, DriverIdentity, GpuCapabilities,
    GpuFeatureFlags, PipelineCacheIdentity, PipelineStageMask, SubgroupCapabilities,
    SubgroupControlFlags, SubgroupOperationFlags,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, BuiltInKind, ComparePredicate, IrBlock, IrModule, IrOp,
    IrType, LoweringObservation, LoweringProfile, ResourceBinding, ResourceKind, ResourceRef,
    ScalarType, ShaderError, ShaderStage, SpirvBinary, SpirvEmitterSlot, SubgroupOp, ValueId,
    WaveNarrowingPolicy, WaveSize,
};

use crate::register;
use crate::tests::{val, void_op};
use crate::tests_compute_audit::validate_spirv;

pub(crate) fn emit_profile_via_registry(
    module: &IrModule,
    profile: &LoweringProfile,
) -> Result<SpirvBinary, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("spirv emitter must register into SpirvEmitterSlot");
    };
    emitter.emit_with_profile(module, profile)
}

pub(crate) fn simulated_caps(
    subgroup: SubgroupCapabilities,
    features: GpuFeatureFlags,
) -> GpuCapabilities {
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is a valid power-of-two alignment");
    };
    GpuCapabilities {
        device_name: String::from("simulated-gpu"),
        device_kind: DeviceKind::Discrete,
        vendor_id: 0,
        device_id: 0,
        device_uuid: [0; 16],
        api_version: ApiVersion {
            major: 1,
            minor: 3,
            patch: 0,
        },
        driver: DriverIdentity {
            name: String::from("simulated"),
            info: String::new(),
            version: 1,
            driver_uuid: [0; 16],
        },
        pipeline_cache_id: PipelineCacheIdentity {
            vendor_id: 0,
            device_id: 0,
            cache_uuid: [0; 16],
            driver_version: 1,
        },
        pipeline_cache_probe: None,
        subgroup,
        limits: DeviceLimits {
            buffer_image_granularity: align_64,
            non_coherent_atom_size: align_64,
            min_memory_map_alignment: align_64,
            min_uniform_buffer_offset_alignment: align_64,
            min_storage_buffer_offset_alignment: align_64,
            min_texel_buffer_offset_alignment: align_64,
            optimal_buffer_copy_offset_alignment: align_64,
            optimal_buffer_copy_row_pitch_alignment: align_64,
            max_memory_allocation_count: 1024,
            max_memory_allocation_size: 1 << 30,
            max_buffer_size: Some(1 << 30),
            max_compute_shared_memory_size: 32_768,
            max_uniform_buffer_range: 65_536,
            max_storage_buffer_range: 134_217_728,
            max_bound_descriptor_sets: 32,
            max_push_constants_size: 256,
            max_descriptor_set_update_after_bind_samplers: 2048,
            max_per_stage_descriptor_update_after_bind_samplers: 2048,
            max_descriptor_set_update_after_bind_storage_buffers: 1_000_000,
            max_per_stage_descriptor_update_after_bind_storage_buffers: 1_000_000,
            max_descriptor_set_update_after_bind_sampled_images: 1_000_000,
            max_per_stage_descriptor_update_after_bind_sampled_images: 1_000_000,
            max_descriptor_set_update_after_bind_storage_images: 1_000_000,
            max_per_stage_descriptor_update_after_bind_storage_images: 1_000_000,
            max_per_stage_update_after_bind_resources: 4_000_000,
            max_update_after_bind_descriptors_in_all_pools: 4_000_000,
            max_viewports: 16,
            max_framebuffer_width: 16_384,
            max_framebuffer_height: 16_384,
            timestamp_period_ns_bits: 1.0f32.to_bits(),
        },
        queue_families: Vec::new(),
        memory_heaps: Vec::new(),
        memory_types: Vec::new(),
        memory_budgets: None,
        memory_pressure: None,
        features,
    }
}

pub(crate) fn subgroup_caps(
    size: u32,
    min_size: Option<u32>,
    max_size: Option<u32>,
    controls: SubgroupControlFlags,
) -> SubgroupCapabilities {
    SubgroupCapabilities {
        size,
        min_size,
        max_size,
        max_compute_workgroup_subgroups: Some(64),
        supported_stages: PipelineStageMask::all(),
        required_size_stages: if controls.contains(SubgroupControlFlags::SIZE_CONTROL) {
            PipelineStageMask::COMPUTE | PipelineStageMask::FRAGMENT | PipelineStageMask::MESH
        } else {
            PipelineStageMask::empty()
        },
        quad_operations_in_all_stages: true,
        operations: SubgroupOperationFlags::all(),
        controls,
    }
}

fn build_subgroup_compute(wave_size: WaveSize, workgroup_size: [u32; 3], use_sg: bool) -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let mut insts = vec![
        val(0, u32_t, IrOp::Const { bits: 4 }),
        val(
            1,
            IrType::Vector {
                lanes: 3,
                scalar: ScalarType::U32,
            },
            IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId),
        ),
        val(
            2,
            u32_t,
            IrOp::Extract {
                vector: ValueId(1),
                index: 0,
            },
        ),
    ];
    let store_val = if use_sg {
        insts.push(val(
            3,
            u32_t,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ));
        ValueId(3)
    } else {
        ValueId(2)
    };
    insts.push(val(
        4,
        u32_t,
        IrOp::Binary {
            op: BinaryOp::Mul,
            lhs: ValueId(2),
            rhs: ValueId(0),
        },
    ));
    insts.push(void_op(IrOp::BufferStore {
        buffer: ResourceRef::Binding(0),
        byte_offset: ValueId(4),
        value: store_val,
        predicate: None,
        coherent: false,
    }));
    insts.push(void_op(IrOp::Return));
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
            instructions: insts,
        }],
    }
}

fn build_wave64_ballot_compute(workgroup_size: [u32; 3]) -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let u64_t = IrType::Scalar(ScalarType::U64);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave64,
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
                val(0, u32_t, IrOp::Const { bits: 4 }),
                val(
                    1,
                    u32_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::LaneId,
                        args: Vec::new(),
                    },
                ),
                val(
                    2,
                    bool_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::Lt,
                        lhs: ValueId(1),
                        rhs: ValueId(0),
                    },
                ),
                val(
                    3,
                    u64_t,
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
                        lhs: ValueId(1),
                        rhs: ValueId(0),
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(5),
                    value: ValueId(4),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn validates_wave32_vs_wave64_and_subgroup_size_control_profiles() {
    let dual_caps = simulated_caps(
        subgroup_caps(
            32,
            Some(32),
            Some(64),
            SubgroupControlFlags::SIZE_CONTROL | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        ),
        GpuFeatureFlags::SHADER_INT64,
    );
    let dual_base = LoweringProfile::from_gpu_capabilities(&dual_caps);

    let plain_compute = build_subgroup_compute(WaveSize::Wave32, [64, 1, 1], false);
    let Ok(auto_bin) = emit_profile_via_registry(&plain_compute, &dual_base) else {
        panic!("auto subgroup compute must emit");
    };
    assert_eq!(auto_bin.required_subgroup_size, None);
    validate_spirv(&auto_bin.words);

    let prefer_64 = dual_base.adapt(&LoweringObservation::SubgroupStageTiming {
        stage: ShaderStage::Compute,
        preferred_width: 64,
        alternate_width: 32,
        preferred_nanos: 80_000,
        alternate_nanos: 130_000,
    });
    let Ok(pin64_bin) = emit_profile_via_registry(&plain_compute, &prefer_64) else {
        panic!("pinned wave64 compute must emit");
    };
    assert_eq!(pin64_bin.required_subgroup_size, Some(64));
    assert!(pin64_bin.require_full_subgroups);
    validate_spirv(&pin64_bin.words);

    let avoid_full = prefer_64.adapt(&LoweringObservation::FullSubgroupTiming {
        full_subgroups_nanos: 150_000,
        unconstrained_nanos: 90_000,
    });
    let Ok(unconstrained_bin) = emit_profile_via_registry(&plain_compute, &avoid_full) else {
        panic!("unconstrained full-subgroup compute must emit");
    };
    assert_eq!(unconstrained_bin.required_subgroup_size, Some(64));
    assert!(!unconstrained_bin.require_full_subgroups);
    validate_spirv(&unconstrained_bin.words);

    let small_w64 = build_subgroup_compute(WaveSize::Wave64, [32, 1, 1], true);
    let Ok(native_w64) = emit_profile_via_registry(&small_w64, &dual_base) else {
        panic!("native wave64 compute must emit");
    };
    assert_eq!(native_w64.required_subgroup_size, Some(64));
    assert_eq!(native_w64.workgroup_x_divisor, 1);
    validate_spirv(&native_w64.words);

    let narrow_32 = dual_base.adapt(&LoweringObservation::SubgroupStageTiming {
        stage: ShaderStage::Compute,
        preferred_width: 32,
        alternate_width: 64,
        preferred_nanos: 70_000,
        alternate_nanos: 140_000,
    });
    let Ok(narrowed_bin) = emit_profile_via_registry(&small_w64, &narrow_32) else {
        panic!("lane-count-invariant wave64 compute must narrow to wave32");
    };
    assert_eq!(narrowed_bin.required_subgroup_size, Some(32));
    assert_eq!(narrowed_bin.workgroup_x_divisor, 1);
    validate_spirv(&narrowed_bin.words);

    let wave32_only = simulated_caps(
        subgroup_caps(
            32,
            Some(32),
            Some(32),
            SubgroupControlFlags::SIZE_CONTROL | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        ),
        GpuFeatureFlags::SHADER_INT64,
    );
    let mut emulate_only = LoweringProfile::from_gpu_capabilities(&wave32_only);
    emulate_only.subgroup.wave_narrowing = WaveNarrowingPolicy::EmulateOnly;
    let Ok(emu_bin) = emit_profile_via_registry(&small_w64, &emulate_only) else {
        panic!("emulate-only wave64 compute must emit");
    };
    assert_eq!(emu_bin.required_subgroup_size, Some(32));
    assert!(emu_bin.require_full_subgroups);
    assert_eq!(emu_bin.workgroup_x_divisor, 2);
    validate_spirv(&emu_bin.words);

    let no_size_ctrl = simulated_caps(
        subgroup_caps(64, Some(64), Some(64), SubgroupControlFlags::empty()),
        GpuFeatureFlags::SHADER_INT64,
    );
    let no_ctrl_profile = LoweringProfile::from_gpu_capabilities(&no_size_ctrl);
    let Ok(w64_no_ctrl) = emit_profile_via_registry(&small_w64, &no_ctrl_profile) else {
        panic!("wave64 without size control must emit");
    };
    assert_eq!(w64_no_ctrl.required_subgroup_size, None);
    assert!(!w64_no_ctrl.require_full_subgroups);
    validate_spirv(&w64_no_ctrl.words);
}

#[test]
fn wave64_ballot_resists_narrowing_and_preserves_full_subgroups() {
    let dual_caps = simulated_caps(
        subgroup_caps(
            32,
            Some(32),
            Some(64),
            SubgroupControlFlags::SIZE_CONTROL | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        ),
        GpuFeatureFlags::SHADER_INT64,
    );
    let dual_base = LoweringProfile::from_gpu_capabilities(&dual_caps);
    let narrow_32 = dual_base.adapt(&LoweringObservation::SubgroupStageTiming {
        stage: ShaderStage::Compute,
        preferred_width: 32,
        alternate_width: 64,
        preferred_nanos: 70_000,
        alternate_nanos: 140_000,
    });
    let small_ballot = build_wave64_ballot_compute([32, 1, 1]);
    let Ok(ballot_native) = emit_profile_via_registry(&small_ballot, &narrow_32) else {
        panic!("wave64 ballot compute must keep native wave64");
    };
    assert_eq!(ballot_native.required_subgroup_size, Some(64));
    validate_spirv(&ballot_native.words);

    let avoid_full = dual_base.adapt(&LoweringObservation::FullSubgroupTiming {
        full_subgroups_nanos: 150_000,
        unconstrained_nanos: 90_000,
    });
    let wide_ballot = build_wave64_ballot_compute([64, 1, 1]);
    let Ok(ballot_full_kept) = emit_profile_via_registry(&wide_ballot, &avoid_full) else {
        panic!("wave64 ballot compute must retain full subgroups");
    };
    assert_eq!(ballot_full_kept.required_subgroup_size, Some(64));
    assert!(ballot_full_kept.require_full_subgroups);
    validate_spirv(&ballot_full_kept.words);
}

#[test]
fn preferred_width_exceeding_max_workgroup_subgroups_falls_back_to_auto() {
    let mut sg = subgroup_caps(
        64,
        Some(32),
        Some(64),
        SubgroupControlFlags::SIZE_CONTROL | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
    );
    sg.max_compute_workgroup_subgroups = Some(16);
    let caps = simulated_caps(sg, GpuFeatureFlags::empty());
    let prefer_32 = LoweringProfile::from_gpu_capabilities(&caps).adapt(
        &LoweringObservation::SubgroupStageTiming {
            stage: ShaderStage::Compute,
            preferred_width: 32,
            alternate_width: 64,
            preferred_nanos: 80_000,
            alternate_nanos: 120_000,
        },
    );

    let wide_plain = build_subgroup_compute(WaveSize::Wave32, [1024, 1, 1], false);
    let Ok(bin) = emit_profile_via_registry(&wide_plain, &prefer_32) else {
        panic!("preferred width exceeding max subgroups must fall back to auto");
    };
    assert_eq!(bin.required_subgroup_size, None);
    validate_spirv(&bin.words);
}
