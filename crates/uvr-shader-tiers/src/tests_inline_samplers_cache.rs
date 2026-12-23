// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GraphicsDevice, InlineSamplerBinding, PipelineCacheIdentity,
    PipelineKind, PipelineResolver, PipelineResolverConfig, PipelineStageMask,
    PipelineStateDescriptor, PrimitiveTopology, RootArgumentKind, RootArgumentLayout,
    SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter, ShaderStage,
    StageBytecodeRef,
};
use uvr_shader_core::{
    BindingCount, BlockId, ContainerDecoder, DecodedContainer, ImageDim, ImageSampleLod,
    InterpolationMode, IrBlock, IrInst, IrModule, IrOp, IrType, IsaLifter, LoweringProfile,
    LoweringTarget, RegisterContract, ResourceBinding, ResourceKind, ScalarType, ShaderError,
    ShaderStageTools, SpirvBinary, SpirvEmitter, ValueId, WaveSize,
};

use crate::bin_io::lowering_target_fingerprint;
use crate::disk_cache::cache_paths_for;
use crate::resolver::Tier1PipelineResolver;
use crate::stage_cache::{StageArtifactKey, load_stage_artifact, stage_compiler_fingerprint};
use crate::tests_fixtures::{
    CountingTools, TempCacheDir, gpl_features, make_graphics_desc, sample_identity,
};
use crate::tests_mock::{MockCountersHandle, MockDevice};
use crate::tests_prewarm::resolver_stats;
use crate::worker::HeadroomRegime;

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

fn build_module(
    stage: ShaderStage,
    bindings: Vec<ResourceBinding>,
    root_layout: Option<&RootArgumentLayout>,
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
    for b in &bindings {
        if b.kind.is_sampler() {
            instructions.push(IrInst {
                result: Some(ValueId(next_val)),
                result_type: vec4,
                op: IrOp::ImageSample {
                    texture: uvr_shader_core::ResourceRef::Binding(0),
                    sampler: uvr_shader_core::SamplerRef::Binding(b.binding),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                    min_lod: None,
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
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings,
        root_argument_layout: root_layout.cloned().unwrap_or_default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

struct CountingInlineDecoder(Arc<AtomicUsize>);

impl ContainerDecoder for CountingInlineDecoder {
    fn format_name(&self) -> &'static str {
        "counting_inline_sampler_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        assert!(self.0.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            Some(2) => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        };
        let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
        let repeat = sampler_desc(SamplerAddressMode::Repeat);
        let bindings = match raw.get(1).copied() {
            Some(1) => vec![set2_binding(0, ResourceKind::InlineSampler(clamp))],
            Some(2) => vec![
                set2_binding(0, ResourceKind::Sampler),
                set2_binding(1, ResourceKind::InlineSampler(repeat)),
            ],
            Some(3) => vec![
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

struct CountingInlineLifter(Arc<AtomicUsize>);

impl IsaLifter for CountingInlineLifter {
    fn lift(
        &self,
        container: &DecodedContainer,
        root_layout: Option<&RootArgumentLayout>,
    ) -> Result<IrModule, ShaderError> {
        assert!(self.0.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
        let repeat = sampler_desc(SamplerAddressMode::Repeat);
        let bindings = if container.bytecode.get(1).copied() == Some(9) {
            let slot_end = root_layout.map_or(0, RootArgumentLayout::static_sampler_slot_end);
            if slot_end >= 3 {
                vec![
                    set2_binding(0, ResourceKind::Sampler),
                    set2_binding(2, ResourceKind::Sampler),
                    set2_binding(3, ResourceKind::InlineSampler(repeat)),
                ]
            } else {
                vec![
                    set2_binding(0, ResourceKind::Sampler),
                    set2_binding(1, ResourceKind::InlineSampler(clamp)),
                ]
            }
        } else {
            container.bindings.clone()
        };
        Ok(build_module(container.stage, bindings, root_layout))
    }
}

struct CountingInlineEmitter(Arc<AtomicUsize>);

impl SpirvEmitter for CountingInlineEmitter {
    fn emit_with_profile(
        &self,
        module: &IrModule,
        _: &LoweringProfile,
    ) -> Result<SpirvBinary, ShaderError> {
        assert!(self.0.fetch_add(1, Ordering::SeqCst) < usize::MAX);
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

fn build_counting_inline_tools() -> (ShaderStageTools, CountingTools) {
    let decodes = Arc::new(AtomicUsize::new(0));
    let lifts = Arc::new(AtomicUsize::new(0));
    let emits = Arc::new(AtomicUsize::new(0));
    let tools = ShaderStageTools {
        decoders: vec![Box::new(CountingInlineDecoder(Arc::clone(&decodes)))],
        lifter: Box::new(CountingInlineLifter(Arc::clone(&lifts))),
        emitter: Box::new(CountingInlineEmitter(Arc::clone(&emits))),
    };
    let counts = CountingTools {
        decodes,
        lifts,
        emits,
    };
    (tools, counts)
}

fn make_stage_ref(stage: ShaderStage, bytes: &[u8]) -> StageBytecodeRef<'_> {
    StageBytecodeRef {
        stage,
        digest: ContentDigest::from_bytes(*blake3::hash(bytes).as_bytes()),
        bytes,
    }
}

fn make_compute_desc(
    tag: u8,
    stage_digest: ContentDigest,
    root_layout: Option<RootArgumentLayout>,
) -> PipelineStateDescriptor {
    let mut desc = make_graphics_desc(tag, false, stage_digest, stage_digest);
    desc.kind = PipelineKind::Compute;
    desc.stages = PipelineStageMask::COMPUTE;
    desc.stage_digests = vec![(ShaderStage::Compute, stage_digest)];
    desc.color_formats.clear();
    desc.root_argument_layout = root_layout;
    desc
}

fn new_counting_resolver(
    id: PipelineCacheIdentity,
    config: &PipelineResolverConfig,
) -> (
    Tier1PipelineResolver,
    MockCountersHandle,
    CountingTools,
    ContentDigest,
) {
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let target_fp =
        lowering_target_fingerprint(&LoweringTarget::from_gpu_capabilities(dev.capabilities()));
    let (tools, counts) = build_counting_inline_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), config) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };
    (resolver, counters, counts, target_fp)
}

fn resolve_compute_ok(
    resolver: &Tier1PipelineResolver,
    desc: &PipelineStateDescriptor,
    stage: StageBytecodeRef<'_>,
) -> uvr_gfx_core::ResolvedPipeline {
    match resolver.resolve_compute(desc, stage) {
        Ok(p) => p,
        Err(err) => panic!("compute resolve failed: {err}"),
    }
}

fn assert_zero_compile(counts: &CountingTools) {
    assert_eq!(counts.decodes.load(Ordering::SeqCst), 0);
    assert_eq!(counts.lifts.load(Ordering::SeqCst), 0);
    assert_eq!(counts.emits.load(Ordering::SeqCst), 0);
}

fn remove_observed_manifest(cache_dir: &Path, id: &PipelineCacheIdentity) {
    let paths = cache_paths_for(cache_dir, id);
    if let Err(err) = fs::remove_file(&paths.observed) {
        panic!("failed removing observed manifest: {err}");
    }
}

fn disk_cache_config(temp: &TempCacheDir) -> PipelineResolverConfig {
    PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    }
}

#[test]
fn warm_compute_inline_sampler_hits_disk_stage_cache_with_zero_lifts_and_emits() {
    let temp = TempCacheDir::new("inline_cs_warm");
    let id = sample_identity(0xA1, 1);
    let config = disk_cache_config(&temp);
    let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
    let cs_bytes = [3u8, 3, 0x10, 0x01];
    let cs_stage = make_stage_ref(ShaderStage::Compute, &cs_bytes);
    let cs_desc = make_compute_desc(0xA1, cs_stage.digest, None);

    let (cold, _, cold_counts, _) = new_counting_resolver(id, &config);
    let cold_pipe = resolve_compute_ok(&cold, &cs_desc, cs_stage);
    assert_eq!(cold_counts.lifts.load(Ordering::SeqCst), 1);
    assert_eq!(cold_counts.emits.load(Ordering::SeqCst), 1);
    assert_eq!(
        cold.pipeline_inline_samplers(cold_pipe.handle),
        Some(vec![inline_entry(1, clamp)])
    );
    assert!(cold.flush_and_persist_cache().is_ok());
    drop(cold);
    remove_observed_manifest(&temp.path, &id);

    let (warm, _, warm_counts, _) = new_counting_resolver(id, &config);
    let warm_pipe = resolve_compute_ok(&warm, &cs_desc, cs_stage);
    assert!(!warm_pipe.cache_hit);
    assert_zero_compile(&warm_counts);
    assert_eq!(
        warm.pipeline_inline_samplers(warm_pipe.handle),
        Some(vec![inline_entry(1, clamp)])
    );
}

#[test]
fn warm_graphics_cross_stage_remapped_inline_samplers_skip_lift_and_emit() {
    let temp = TempCacheDir::new("inline_gfx_warm");
    let id = sample_identity(0xA2, 1);
    let config = disk_cache_config(&temp);
    let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
    let repeat = sampler_desc(SamplerAddressMode::Repeat);
    let vs_bytes = [1u8, 1, 0x20, 0x01];
    let fs_bytes = [2u8, 2, 0x20, 0x02];
    let vs = make_stage_ref(ShaderStage::Vertex, &vs_bytes);
    let fs = make_stage_ref(ShaderStage::Fragment, &fs_bytes);
    let desc = make_graphics_desc(0xA2, false, vs.digest, fs.digest);
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    };
    let expected = vec![inline_entry(1, clamp), inline_entry(2, repeat)];

    let (cold, _, cold_counts, _) = new_counting_resolver(id, &config);
    let cold_pipe = match cold.resolve_graphics(&desc, &variant, &[vs, fs]) {
        Ok(p) => p,
        Err(err) => panic!("cold graphics resolve failed: {err}"),
    };
    assert_eq!(cold_counts.lifts.load(Ordering::SeqCst), 2);
    assert_eq!(cold_counts.emits.load(Ordering::SeqCst), 2);
    assert_eq!(
        cold.pipeline_inline_samplers(cold_pipe.handle),
        Some(expected.clone())
    );
    assert!(cold.flush_and_persist_cache().is_ok());
    drop(cold);
    remove_observed_manifest(&temp.path, &id);

    let (warm, _, warm_counts, _) = new_counting_resolver(id, &config);
    let warm_pipe = match warm.resolve_graphics(&desc, &variant, &[vs, fs]) {
        Ok(p) => p,
        Err(err) => panic!("warm graphics resolve failed: {err}"),
    };
    assert!(!warm_pipe.cache_hit);
    assert_zero_compile(&warm_counts);
    assert_eq!(
        warm.pipeline_inline_samplers(warm_pipe.handle),
        Some(expected)
    );
}

#[test]
fn same_bytecode_with_two_root_layouts_persists_and_resolves_both_pre_remap_bindings() {
    let temp = TempCacheDir::new("inline_dual_root");
    let id = sample_identity(0xA3, 1);
    let config = disk_cache_config(&temp);
    let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
    let repeat = sampler_desc(SamplerAddressMode::Repeat);
    let cs_bytes = [3u8, 9, 0x30, 0x01];
    let cs_stage = make_stage_ref(ShaderStage::Compute, &cs_bytes);
    let layout_a =
        RootArgumentLayout::new(vec![RootArgumentKind::RootCbv]).with_static_sampler_slot_end(1);
    let layout_b =
        RootArgumentLayout::new(vec![RootArgumentKind::RootCbv, RootArgumentKind::RootSrv])
            .with_static_sampler_slot_end(3);
    let desc_a = make_compute_desc(0xB1, cs_stage.digest, Some(layout_a));
    let desc_b = make_compute_desc(0xB2, cs_stage.digest, Some(layout_b));

    let (cold, _, cold_counts, target_fp) = new_counting_resolver(id, &config);
    let cold_a = resolve_compute_ok(&cold, &desc_a, cs_stage);
    let cold_b = resolve_compute_ok(&cold, &desc_b, cs_stage);
    assert_eq!(cold_counts.lifts.load(Ordering::SeqCst), 2);
    assert_eq!(cold_counts.emits.load(Ordering::SeqCst), 2);
    assert_eq!(
        cold.pipeline_inline_samplers(cold_a.handle),
        Some(vec![inline_entry(1, clamp)])
    );
    assert_eq!(
        cold.pipeline_inline_samplers(cold_b.handle),
        Some(vec![inline_entry(3, repeat)])
    );
    assert!(cold.flush_and_persist_cache().is_ok());
    drop(cold);
    remove_observed_manifest(&temp.path, &id);

    let artifact_key = StageArtifactKey {
        stage_digest: cs_stage.digest,
        target_fingerprint: target_fp,
        compiler_fingerprint: stage_compiler_fingerprint(),
    };
    let Some(artifact) = load_stage_artifact(&temp.path, &id, artifact_key) else {
        panic!("expected persisted stage artifact for dual root layouts");
    };
    assert_eq!(artifact.pre_remap_bindings.len(), 2);
    assert_eq!(artifact.compiled_variants.len(), 2);

    let (warm, _, warm_counts, _) = new_counting_resolver(id, &config);
    let warm_b = resolve_compute_ok(&warm, &desc_b, cs_stage);
    let warm_a = resolve_compute_ok(&warm, &desc_a, cs_stage);
    assert!(!warm_a.cache_hit);
    assert!(!warm_b.cache_hit);
    assert_zero_compile(&warm_counts);
    assert_eq!(
        warm.pipeline_inline_samplers(warm_a.handle),
        Some(vec![inline_entry(1, clamp)])
    );
    assert_eq!(
        warm.pipeline_inline_samplers(warm_b.handle),
        Some(vec![inline_entry(3, repeat)])
    );
}

#[test]
fn observed_prewarm_of_inline_sampler_compute_performs_zero_lifts_and_emits() {
    let temp = TempCacheDir::new("inline_obs_prewarm");
    let id = sample_identity(0xA4, 1);
    let config = disk_cache_config(&temp);
    let clamp = sampler_desc(SamplerAddressMode::ClampToEdge);
    let cs_bytes = [3u8, 3, 0x40, 0x01];
    let cs_stage = make_stage_ref(ShaderStage::Compute, &cs_bytes);
    let cs_desc = make_compute_desc(0xA4, cs_stage.digest, None);

    let (cold, _, cold_counts, _) = new_counting_resolver(id, &config);
    assert!(cold.resolve_compute(&cs_desc, cs_stage).is_ok());
    assert_eq!(cold_counts.lifts.load(Ordering::SeqCst), 1);
    assert_eq!(cold_counts.emits.load(Ordering::SeqCst), 1);
    assert!(cold.flush_and_persist_cache().is_ok());
    drop(cold);

    let (warm, warm_counters, warm_counts, _) = new_counting_resolver(id, &config);
    assert!(
        warm.apply_frame_boundary(None, HeadroomRegime::Boot)
            .is_ok()
    );
    assert_eq!(resolver_stats(&warm).prewarm_queued, 1);
    assert!(warm.flush_and_persist_cache().is_ok());
    assert_eq!(resolver_stats(&warm).prewarm_completed, 1);
    assert_zero_compile(&warm_counts);
    assert_eq!(warm_counters.snapshot().compute_created, 1);

    let warm_pipe = resolve_compute_ok(&warm, &cs_desc, cs_stage);
    assert!(warm_pipe.cache_hit);
    assert_eq!(resolver_stats(&warm).prewarm_hits, 1);
    assert_zero_compile(&warm_counts);
    assert_eq!(
        warm.pipeline_inline_samplers(warm_pipe.handle),
        Some(vec![inline_entry(1, clamp)])
    );
}
