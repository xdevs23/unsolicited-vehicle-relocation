// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use uvr_gfx_core::{
    Alignment, ApiVersion, BlendFactor, BlendOp, CompareOp, ContentDigest, CullMode,
    DepthStencilFlags, DeviceKind, DeviceLimits, DrawVariantKey, DriverIdentity, FillMode,
    GpuCapabilities, GpuFeatureFlags, IndexStripCut, LogicOp, PipelineBlendSummary,
    PipelineCacheIdentity, PipelineDepthStencilSummary, PipelineKind, PipelineRasterizerSummary,
    PipelineResolver, PipelineResolverConfig, PipelineStageMask, PipelineStateDescriptor,
    PipelineStreamOutputSummary, PipelineTopologyClass, PipelineViewInstancingSummary, PixelFormat,
    PrimitiveTopology, RasterizerFlags, RenderTargetBlendSummary, ShaderStage, StageBytecodeOwned,
    StageBytecodeRef, StencilOp, StencilOpSummary, SubgroupCapabilities, SubgroupControlFlags,
    SubgroupOperationFlags,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, BlockId, ContainerDecoder, DecodedContainer, IrBlock, IrInst, IrModule, IrOp,
    IrType, IsaLifter, LoweringProfile, PipelineCompilerSlot, RegisterContract, ResourceBinding,
    ResourceKind, ShaderError, ShaderStageTools, SpirvBinary, SpirvEmitter, WaveSize,
};

use crate::register;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_mock::{MockCountersHandle, MockDevice};
use crate::worker::HeadroomRegime;

impl Tier1PipelineResolver {
    pub(crate) fn apply_frame_boundary(
        &self,
        latest_gpu_ticket: Option<uvr_gfx_core::SubmissionTicket>,
        regime: HeadroomRegime,
    ) -> Result<uvr_gfx_core::FrameOptimizationReport, uvr_gfx_core::GfxError> {
        let frame_index = self.next_frame_index();
        self.apply_frame_boundary_at(frame_index, latest_gpu_ticket, regime)
    }
}

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

pub struct TempCacheDir {
    pub path: PathBuf,
}

impl TempCacheDir {
    pub fn new(label: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("uvr-tier2-test-{label}-{pid}-{seq}"));
        if let Err(err) = fs::create_dir_all(&path) {
            panic!("failed creating temp cache dir {}: {err}", path.display());
        }
        Self { path }
    }
}

impl Drop for TempCacheDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "tests_tier2: failed removing temp dir {}: {err}",
                self.path.display()
            );
        }
    }
}

pub struct SampleGraphicsInput {
    vs: [u8; 3],
    fs: [u8; 3],
    vs_digest: ContentDigest,
    fs_digest: ContentDigest,
    pub desc: PipelineStateDescriptor,
    pub variant: DrawVariantKey,
}

impl SampleGraphicsInput {
    pub fn new(tag: u8) -> Self {
        let vs = [1u8, 0x10, 0x20];
        let fs = [2u8, 0x30, 0x40];
        let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs).as_bytes());
        let fs_digest = ContentDigest::from_bytes(*blake3::hash(&fs).as_bytes());
        let desc = make_graphics_desc(tag, false, vs_digest, fs_digest);
        let variant = DrawVariantKey {
            primitive_topology: PrimitiveTopology::TriangleList,
            ..DrawVariantKey::default()
        };
        Self {
            vs,
            fs,
            vs_digest,
            fs_digest,
            desc,
            variant,
        }
    }

    pub fn stages(&self) -> [StageBytecodeRef<'_>; 2] {
        [
            StageBytecodeRef {
                stage: ShaderStage::Vertex,
                digest: self.vs_digest,
                bytes: &self.vs,
            },
            StageBytecodeRef {
                stage: ShaderStage::Fragment,
                digest: self.fs_digest,
                bytes: &self.fs,
            },
        ]
    }
}

pub fn gpl_features() -> GpuFeatureFlags {
    GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING
}

pub fn sample_identity(uuid_byte: u8, driver_version: u32) -> PipelineCacheIdentity {
    PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [uuid_byte; 16],
        driver_version,
    }
}

pub fn owned_stages(stages: &[StageBytecodeRef<'_>]) -> Vec<StageBytecodeOwned> {
    stages
        .iter()
        .map(|s| StageBytecodeOwned {
            stage: s.stage,
            digest: s.digest,
            bytes: Arc::from(s.bytes),
        })
        .collect()
}

pub fn sample_compute_input(tag: u8) -> (PipelineStateDescriptor, [u8; 4], ContentDigest) {
    let cs_bytes = [3u8, 0xFE, tag, 0x77];
    let cs_digest = ContentDigest::from_bytes(*blake3::hash(&cs_bytes).as_bytes());
    let base = make_graphics_desc(tag, false, cs_digest, cs_digest);
    let desc = PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([tag; 32]),
        kind: PipelineKind::Compute,
        stages: PipelineStageMask::COMPUTE,
        stage_digests: vec![(ShaderStage::Compute, cs_digest)],
        color_formats: Vec::new(),
        ..base
    };
    (desc, cs_bytes, cs_digest)
}

pub fn tier2_test_config() -> PipelineResolverConfig {
    PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: None,
        async_graphics_compile: false,
    }
}

pub fn create_resolver_with(
    device: Arc<MockDevice>,
    config: &PipelineResolverConfig,
) -> Arc<dyn PipelineResolver> {
    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected PipelineCompilerSlot: {err}"),
    };
    let (tools, _counts) = build_tools();
    let factory = compiler.build_resolver_factory(tools);
    match factory.create_resolver(device, config) {
        Ok(r) => r,
        Err(err) => panic!("failed to create resolver: {err}"),
    }
}

pub fn create_tier1_resolver_with(
    device: Arc<MockDevice>,
    config: &PipelineResolverConfig,
) -> Tier1PipelineResolver {
    let (tools, _counts) = build_tools();
    match Tier1PipelineResolver::new(device, Arc::new(tools), config) {
        Ok(r) => r,
        Err(err) => panic!("failed to create tier1 resolver: {err}"),
    }
}

pub fn wait_for_lto_count(counters: &MockCountersHandle, target: usize) {
    counters.wait_for_lto_count(target);
}

pub struct CountingTools {
    pub decodes: Arc<AtomicUsize>,
    pub lifts: Arc<AtomicUsize>,
    pub emits: Arc<AtomicUsize>,
}

struct StubDecoder(Arc<AtomicUsize>);
impl ContainerDecoder for StubDecoder {
    fn format_name(&self) -> &'static str {
        "stub"
    }
    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        assert!(self.0.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            Some(2) => ShaderStage::Fragment,
            Some(4) => ShaderStage::Task,
            Some(5) => ShaderStage::Mesh,
            _ => ShaderStage::Compute,
        };
        let kind = if raw.get(1).copied() == Some(0xFE) {
            ResourceKind::StorageBuffer
        } else {
            ResourceKind::UniformBuffer
        };
        Ok(DecodedContainer {
            stage,
            hw_stage: stage,
            bytecode: raw.to_vec(),
            bindings: vec![ResourceBinding::new(0, 0, kind, BindingCount::Fixed(1))],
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

struct StubLifter(Arc<AtomicUsize>);
impl IsaLifter for StubLifter {
    fn lift(
        &self,
        container: &DecodedContainer,
        root_layout: Option<&uvr_shader_core::RootArgumentLayout>,
    ) -> Result<IrModule, ShaderError> {
        assert!(self.0.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(IrModule {
            stage: container.stage,
            hw_stage: container.hw_stage,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            entry_block: BlockId(0),
            bindings: container.bindings.clone(),
            root_argument_layout: root_layout.cloned().unwrap_or_default(),
            mesh: None,
            fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
            code_data: None,
            blocks: vec![IrBlock {
                id: BlockId(0),
                instructions: vec![IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                }],
            }],
        })
    }
}

struct StubEmitter(Arc<AtomicUsize>);
impl SpirvEmitter for StubEmitter {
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

pub fn build_tools() -> (ShaderStageTools, CountingTools) {
    let decodes = Arc::new(AtomicUsize::new(0));
    let lifts = Arc::new(AtomicUsize::new(0));
    let emits = Arc::new(AtomicUsize::new(0));
    let tools = ShaderStageTools {
        decoders: vec![Box::new(StubDecoder(Arc::clone(&decodes)))],
        lifter: Box::new(StubLifter(Arc::clone(&lifts))),
        emitter: Box::new(StubEmitter(Arc::clone(&emits))),
    };
    let counts = CountingTools {
        decodes,
        lifts,
        emits,
    };
    (tools, counts)
}

pub fn make_graphics_desc(
    tag: u8,
    blend_enable: bool,
    vs_digest: ContentDigest,
    fs_digest: ContentDigest,
) -> PipelineStateDescriptor {
    let rt = RenderTargetBlendSummary {
        blend_enable,
        logic_op_enable: false,
        src_blend: if blend_enable {
            BlendFactor::SrcAlpha
        } else {
            BlendFactor::One
        },
        dst_blend: if blend_enable {
            BlendFactor::InvSrcAlpha
        } else {
            BlendFactor::Zero
        },
        blend_op: BlendOp::Add,
        src_blend_alpha: BlendFactor::One,
        dst_blend_alpha: BlendFactor::Zero,
        blend_op_alpha: BlendOp::Add,
        logic_op: LogicOp::Noop,
        write_mask: 0x0F,
    };
    let stencil = StencilOpSummary {
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        func: CompareOp::Always,
    };
    PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([tag; 32]),
        kind: PipelineKind::Graphics,
        stages: PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT,
        stage_digests: vec![
            (ShaderStage::Vertex, vs_digest),
            (ShaderStage::Fragment, fs_digest),
        ],
        root_signature_digest: None,
        root_argument_layout: None,
        color_formats: vec![PixelFormat::Rgba8Unorm],
        depth_format: PixelFormat::Unknown,
        sample_count: 1,
        sample_quality: 0,
        topology_class: PipelineTopologyClass::Triangle,
        strip_cut: IndexStripCut::Disabled,
        blend: PipelineBlendSummary {
            alpha_to_coverage_enable: false,
            independent_blend_enable: false,
            render_targets: [rt; 8],
        },
        rasterizer: PipelineRasterizerSummary {
            fill_mode: FillMode::Solid,
            cull_mode: CullMode::Back,
            depth_bias: 0,
            depth_bias_clamp_bits: 0,
            slope_scaled_depth_bias_bits: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
            flags: RasterizerFlags::DEPTH_CLIP_ENABLE,
        },
        depth_stencil: PipelineDepthStencilSummary {
            depth_func: CompareOp::Less,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: stencil,
            back_face: stencil,
            flags: DepthStencilFlags::empty(),
        },
        input_elements: Vec::new(),
        stream_output: PipelineStreamOutputSummary::default(),
        view_instancing: PipelineViewInstancingSummary::default(),
        sample_mask: u32::MAX,
        flags: 0,
    }
}

pub fn mock_gpu_capabilities(
    features: GpuFeatureFlags,
    pipeline_cache_id: PipelineCacheIdentity,
) -> GpuCapabilities {
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is a power of two");
    };
    GpuCapabilities {
        device_name: String::from("MockTier1"),
        device_kind: DeviceKind::Discrete,
        vendor_id: pipeline_cache_id.vendor_id,
        device_id: pipeline_cache_id.device_id,
        device_uuid: [0x42; 16],
        api_version: ApiVersion {
            major: 1,
            minor: 3,
            patch: 0,
        },
        driver: DriverIdentity {
            name: String::from("mock"),
            info: String::from("1.0"),
            version: pipeline_cache_id.driver_version,
            driver_uuid: [0; 16],
        },
        pipeline_cache_id,
        pipeline_cache_probe: None,
        subgroup: SubgroupCapabilities {
            size: 32,
            min_size: Some(16),
            max_size: Some(32),
            max_compute_workgroup_subgroups: Some(32),
            supported_stages: PipelineStageMask::all(),
            required_size_stages: PipelineStageMask::COMPUTE,
            quad_operations_in_all_stages: true,
            operations: SubgroupOperationFlags::BASIC,
            controls: SubgroupControlFlags::SIZE_CONTROL
                | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        },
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
