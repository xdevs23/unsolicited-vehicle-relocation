// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{
    ContentDigest, DescriptorBindingKind, DrawVariantKey, InlineSamplerBinding, PipelineHandle,
    PipelineKind, PipelineResolver, PipelineStageMask, PipelineTier, PrimitiveTopology,
    ResolvedPipeline, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter,
    ShaderStage, StageBytecodeRef,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, BlockId, ContainerDecoder, DecodedContainer, ImageDim, ImageOffset,
    ImageSampleLod, InterpolationMode, IrBlock, IrInst, IrModule, IrOp, IrType, IsaLifter,
    LoweringProfile, PipelineCompilerSlot, RegisterContract, ResourceBinding, ResourceKind,
    ScalarType, ShaderError, ShaderStageTools, SpirvBinary, SpirvEmitter, ValueId, WaveSize,
};

use crate::inline_samplers::assign_pipeline_inline_samplers;
use crate::register;
use crate::tests_fixtures::{make_graphics_desc, tier2_test_config};
use crate::tests_mock::{MockCountersHandle, MockDevice};

fn sampler_desc(address: SamplerAddressMode) -> SamplerDesc {
    SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Linear,
        mipmap_mode: SamplerFilter::Nearest,
        address_u: address,
        address_v: address,
        address_w: address,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 12.0f32.to_bits(),
        border_color: SamplerBorderColor::TransparentBlack,
    }
}

const fn set2_binding(binding: u32, kind: ResourceKind) -> ResourceBinding {
    ResourceBinding::new(2, binding, kind, BindingCount::Fixed(1))
}

const fn inline_entry(binding: u32, desc: SamplerDesc) -> InlineSamplerBinding {
    InlineSamplerBinding {
        set: 2,
        binding,
        desc,
    }
}

fn sample_module(
    stage: ShaderStage,
    bindings: Vec<ResourceBinding>,
    sampler_bindings: &[u32],
    include_gather: bool,
) -> IrModule {
    let vec4 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let mut instructions = vec![IrInst {
        result: Some(ValueId(0)),
        result_type: IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F32,
        },
        op: IrOp::LoadInput {
            location: 0,
            interpolation: InterpolationMode::Smooth,
        },
    }];
    let mut next_val = 1u32;
    for &sampler_binding in sampler_bindings {
        instructions.push(IrInst {
            result: Some(ValueId(next_val)),
            result_type: vec4,
            op: IrOp::ImageSample {
                texture: uvr_shader_core::ResourceRef::Binding(0),
                sampler: uvr_shader_core::SamplerRef::Binding(sampler_binding),
                dim: ImageDim::D2,
                coords: ValueId(0),
                lod: ImageSampleLod::Implicit,
                dref: None,
                const_offset: None,
                min_lod: None,
            },
        });
        next_val += 1;
        if include_gather {
            instructions.push(IrInst {
                result: Some(ValueId(next_val)),
                result_type: vec4,
                op: IrOp::ImageGather {
                    texture: uvr_shader_core::ResourceRef::Binding(0),
                    sampler: uvr_shader_core::SamplerRef::Binding(sampler_binding),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    component: 0,
                    dref: None,
                    offset: ImageOffset::None,
                },
            });
            next_val += 1;
        }
    }
    instructions.push(IrInst {
        result: None,
        result_type: IrType::Void,
        op: IrOp::Return,
    });
    IrModule {
        stage,
        hw_stage: stage,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings,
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

fn sampler_op_bindings(module: &IrModule) -> Vec<u32> {
    module.blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::ImageSample {
                sampler: uvr_shader_core::SamplerRef::Binding(sampler_binding),
                ..
            }
            | IrOp::ImageGather {
                sampler: uvr_shader_core::SamplerRef::Binding(sampler_binding),
                ..
            } => Some(sampler_binding),
            _ => None,
        })
        .collect()
}

struct MultiStageSamplerDecoder;

impl ContainerDecoder for MultiStageSamplerDecoder {
    fn format_name(&self) -> &'static str {
        "multi_stage_inline_sampler_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            Some(2) => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        };
        let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
        let repeat = sampler_desc(SamplerAddressMode::Repeat);
        let bindings = match raw.get(1).copied() {
            Some(1) => vec![set2_binding(0, ResourceKind::Sampler)],
            Some(2) => vec![set2_binding(0, ResourceKind::InlineSampler(clamp))],
            Some(3) => vec![set2_binding(0, ResourceKind::InlineSampler(repeat))],
            Some(4) => vec![
                set2_binding(0, ResourceKind::Sampler),
                set2_binding(1, ResourceKind::InlineSampler(clamp)),
            ],
            _ => Vec::new(),
        };
        Ok(DecodedContainer {
            stage,
            hw_stage: stage,
            bytecode: raw.to_vec(),
            bindings,
            register_contract: RegisterContract {
                user_sgpr_count: 4,
                input_vgpr_count: 2,
                wave_size: WaveSize::Wave32,
                workgroup_size: [64, 1, 1],
                workgroup_id_enables: [false; 3],
                interpolants: Vec::new(),
                vertex_inputs: Vec::new(),
                fragment_attr_locations: Vec::new(),
                mesh: None,
                ps_stage: None,
                vs_stage: None,
            },
            user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

struct MultiStageSamplerLifter;

impl IsaLifter for MultiStageSamplerLifter {
    fn lift(
        &self,
        container: &DecodedContainer,
        _: Option<&uvr_shader_core::RootArgumentLayout>,
    ) -> Result<IrModule, ShaderError> {
        let slots: Vec<u32> = container
            .bindings
            .iter()
            .filter(|b| b.kind.is_sampler())
            .map(|b| b.binding)
            .collect();
        let mut module = sample_module(container.stage, container.bindings.clone(), &slots, false);
        module.workgroup_size = container.register_contract.workgroup_size;
        Ok(module)
    }
}

pub(crate) type EmittedStageLog = ConsistentCell<Vec<(ShaderStage, Vec<u32>)>>;

struct RecordingEmitter {
    emitted: EmittedStageLog,
}

impl SpirvEmitter for RecordingEmitter {
    fn emit_with_profile(
        &self,
        module: &IrModule,
        _: &LoweringProfile,
    ) -> Result<SpirvBinary, ShaderError> {
        let entry = (module.stage, sampler_op_bindings(module));
        self.emitted.modify(|prev| {
            let mut next = prev.clone();
            next.push(entry);
            (next, ())
        });
        Ok(SpirvBinary {
            stage: module.stage,
            words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
            image_component_types: BTreeMap::new(),
            image_view_kinds: BTreeMap::new(),
        })
    }
}

struct TestResolverHarness {
    resolver: Arc<dyn PipelineResolver>,
    counters: MockCountersHandle,
    emitted: EmittedStageLog,
}

impl TestResolverHarness {
    fn resolve_gfx(
        &self,
        tag: u8,
        vs: StageBytecodeRef<'_>,
        fs: StageBytecodeRef<'_>,
    ) -> ResolvedPipeline {
        let desc = make_graphics_desc(tag, false, vs.digest, fs.digest);
        let variant = DrawVariantKey {
            primitive_topology: PrimitiveTopology::TriangleList,
            ..DrawVariantKey::default()
        };
        match self.resolver.resolve_graphics(&desc, &variant, &[vs, fs]) {
            Ok(pipe) => pipe,
            Err(err) => panic!("graphics pipeline tag={tag} must resolve: {err}"),
        }
    }
    fn inline_samplers(&self, handle: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        self.resolver.pipeline_inline_samplers(handle)
    }
}

pub(crate) fn build_inline_sampler_tools() -> (ShaderStageTools, EmittedStageLog) {
    let emitted = ConsistentCell::new(Vec::new());
    let tools = ShaderStageTools {
        decoders: vec![Box::new(MultiStageSamplerDecoder)],
        lifter: Box::new(MultiStageSamplerLifter),
        emitter: Box::new(RecordingEmitter {
            emitted: emitted.clone(),
        }),
    };
    (tools, emitted)
}

fn create_recording_resolver(gpl: bool) -> TestResolverHarness {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(compiler) = store.one::<PipelineCompilerSlot>() else {
        panic!("tier1 pipeline compiler must be registered");
    };
    let (tools, emitted) = build_inline_sampler_tools();
    let factory = compiler.build_resolver_factory(tools);
    let (device, counters) = MockDevice::new(gpl);
    let Ok(resolver) = factory.create_resolver(device, &tier2_test_config()) else {
        panic!("resolver creation must succeed");
    };
    TestResolverHarness {
        resolver,
        counters,
        emitted,
    }
}

fn make_stage_ref(stage: ShaderStage, bytes: &[u8]) -> StageBytecodeRef<'_> {
    StageBytecodeRef {
        stage,
        digest: ContentDigest::from_bytes(*blake3::hash(bytes).as_bytes()),
        bytes,
    }
}

#[test]
fn assigns_non_colliding_cross_stage_inline_samplers_and_deduplicates_matching() {
    let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
    let repeat = sampler_desc(SamplerAddressMode::Repeat);

    let mut vs_dyn_ps_inline = [
        sample_module(
            ShaderStage::Vertex,
            vec![set2_binding(0, ResourceKind::Sampler)],
            &[0],
            false,
        ),
        sample_module(
            ShaderStage::Fragment,
            vec![set2_binding(0, ResourceKind::InlineSampler(clamp))],
            &[0],
            true,
        ),
    ];
    let Ok(res1) = assign_pipeline_inline_samplers(&mut vs_dyn_ps_inline) else {
        panic!("VS dynamic + PS inline must assign cleanly");
    };
    assert_eq!(res1.bindings, vec![inline_entry(1, clamp)]);
    assert_eq!(sampler_op_bindings(&vs_dyn_ps_inline[0]), vec![0]);
    assert_eq!(sampler_op_bindings(&vs_dyn_ps_inline[1]), vec![1, 1]);

    let mut vs_a_ps_b = [
        sample_module(
            ShaderStage::Vertex,
            vec![set2_binding(0, ResourceKind::InlineSampler(clamp))],
            &[0],
            false,
        ),
        sample_module(
            ShaderStage::Fragment,
            vec![set2_binding(0, ResourceKind::InlineSampler(repeat))],
            &[0],
            false,
        ),
    ];
    let Ok(res2) = assign_pipeline_inline_samplers(&mut vs_a_ps_b) else {
        panic!("VS inline A + PS inline B must assign distinct slots");
    };
    assert_eq!(
        res2.bindings,
        vec![inline_entry(0, clamp), inline_entry(1, repeat)]
    );
    assert_eq!(sampler_op_bindings(&vs_a_ps_b[0]), vec![0]);
    assert_eq!(sampler_op_bindings(&vs_a_ps_b[1]), vec![1]);

    let mut vs_a_ps_a = [
        sample_module(
            ShaderStage::Vertex,
            vec![set2_binding(0, ResourceKind::InlineSampler(clamp))],
            &[0],
            false,
        ),
        sample_module(
            ShaderStage::Fragment,
            vec![set2_binding(0, ResourceKind::InlineSampler(clamp))],
            &[0],
            false,
        ),
    ];
    let Ok(res3) = assign_pipeline_inline_samplers(&mut vs_a_ps_a) else {
        panic!("identical cross-stage inline samplers must deduplicate");
    };
    assert_eq!(res3.bindings, vec![inline_entry(0, clamp)]);
    assert_eq!(sampler_op_bindings(&vs_a_ps_a[0]), vec![0]);
    assert_eq!(sampler_op_bindings(&vs_a_ps_a[1]), vec![0]);
}

#[test]
fn resolves_cross_stage_inline_samplers_and_gpl_cache_isolation() {
    let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
    let repeat = sampler_desc(SamplerAddressMode::Repeat);
    let harness = create_recording_resolver(true);

    let vs_dyn = make_stage_ref(ShaderStage::Vertex, &[1, 1, 0, 0]);
    let vs_clamp = make_stage_ref(ShaderStage::Vertex, &[1, 2, 0, 0]);
    let fs_dyn = make_stage_ref(ShaderStage::Fragment, &[2, 1, 0, 0]);
    let fs_clamp = make_stage_ref(ShaderStage::Fragment, &[2, 2, 0, 0]);
    let fs_repeat = make_stage_ref(ShaderStage::Fragment, &[2, 3, 0, 0]);

    let dyn_pipe = harness.resolve_gfx(41, vs_dyn, fs_clamp);
    assert_eq!(
        harness.resolver.pipeline_inline_samplers(dyn_pipe.handle),
        Some(vec![inline_entry(1, clamp)])
    );
    {
        let c = harness.counters.snapshot();
        let Some(layout) = &c.last_layout_desc else {
            panic!("expected recorded pipeline layout");
        };
        let set2: Vec<(u32, DescriptorBindingKind, PipelineStageMask)> = layout
            .bindings
            .iter()
            .filter(|b| b.set == 2)
            .map(|b| (b.binding, b.kind, b.stages))
            .collect();
        assert_eq!(
            set2,
            vec![
                (0, DescriptorBindingKind::Sampler, PipelineStageMask::VERTEX),
                (
                    1,
                    DescriptorBindingKind::Sampler,
                    PipelineStageMask::FRAGMENT
                ),
            ]
        );
    }

    let distinct_pipe = harness.resolve_gfx(42, vs_clamp, fs_repeat);
    assert_eq!(
        harness.inline_samplers(distinct_pipe.handle),
        Some(vec![inline_entry(0, clamp), inline_entry(1, repeat)])
    );

    let shared_pipe = harness.resolve_gfx(43, vs_clamp, fs_clamp);
    assert_eq!(
        harness.inline_samplers(shared_pipe.handle),
        Some(vec![inline_entry(0, clamp)])
    );

    let pr_before = harness.counters.snapshot().pr_libs_created;
    let shifted_pipe = harness.resolve_gfx(44, vs_clamp, fs_dyn);
    assert_eq!(
        harness.inline_samplers(shifted_pipe.handle),
        Some(vec![inline_entry(1, clamp)])
    );
    let pr_after = harness.counters.snapshot().pr_libs_created;
    assert_eq!(pr_after, pr_before + 1);
    let log = harness.emitted.read();
    assert!(log.contains(&(ShaderStage::Vertex, vec![0])));
    assert!(log.contains(&(ShaderStage::Vertex, vec![1])));
}

#[test]
fn preserves_inline_samplers_across_tier2_swap_and_compute_pipelines() {
    let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
    let harness = create_recording_resolver(true);

    let vs_clamp = make_stage_ref(ShaderStage::Vertex, &[1, 2, 0, 0]);
    let fs_none = make_stage_ref(ShaderStage::Fragment, &[2, 0, 0, 0]);
    let first = harness.resolve_gfx(45, vs_clamp, fs_none);
    let hit = harness.resolve_gfx(45, vs_clamp, fs_none);
    assert_eq!(hit.handle, first.handle);
    assert_eq!(harness.resolver.flush_and_persist_cache(), Ok(0));
    let promoted = harness.resolve_gfx(45, vs_clamp, fs_none);
    assert_eq!(promoted.tier, PipelineTier::Tier2Optimized);
    assert_ne!(promoted.handle, first.handle);
    assert_eq!(
        harness.inline_samplers(promoted.handle),
        Some(vec![inline_entry(0, clamp)])
    );

    let compute_stage = make_stage_ref(ShaderStage::Compute, &[3, 4, 0, 0]);
    let mut compute_desc =
        make_graphics_desc(46, false, compute_stage.digest, compute_stage.digest);
    compute_desc.kind = PipelineKind::Compute;
    compute_desc.stages = PipelineStageMask::COMPUTE;
    compute_desc.stage_digests = vec![(ShaderStage::Compute, compute_stage.digest)];
    let Ok(compute_pipe) = harness
        .resolver
        .resolve_compute(&compute_desc, compute_stage)
    else {
        panic!("compute pipeline with dynamic and inline samplers must resolve");
    };
    assert_eq!(
        harness.inline_samplers(compute_pipe.handle),
        Some(vec![inline_entry(1, clamp)])
    );
    assert_eq!(
        harness.inline_samplers(PipelineHandle::new(std::num::NonZeroU64::MAX)),
        None
    );
}
