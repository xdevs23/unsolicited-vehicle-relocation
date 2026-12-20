// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use uvr_gfx_core::{
    BlendFactor, BlendOp, CompareOp, ContentDigest, CullMode, DepthStencilFlags, DrawVariantKey,
    FillMode, IndexStripCut, LogicOp, PipelineBlendSummary, PipelineDepthStencilSummary,
    PipelineKind, PipelineRasterizerSummary, PipelineResolver, PipelineResolverConfig,
    PipelineStageMask, PipelineStateDescriptor, PipelineStreamOutputSummary, PipelineTopologyClass,
    PipelineViewInstancingSummary, PixelFormat, PrimitiveTopology, RasterizerFlags,
    RenderTargetBlendSummary, ShaderStage, StageBytecodeRef, StencilOp, StencilOpSummary,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, BlockId, ContainerDecoder, DecodedContainer, IrBlock, IrModule, IsaLifter,
    LoweringTarget, PipelineCompilerSlot, RegisterContract, ResourceBinding, ResourceKind,
    ShaderError, ShaderStageTools, SpirvBinary, SpirvEmitter, WaveSize,
};

use crate::register;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_mock::{MockDevice, MockDeviceCounters};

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

pub fn tier2_test_config() -> PipelineResolverConfig {
    PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: None,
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

pub fn wait_for_lto_count(counters: &Arc<Mutex<MockDeviceCounters>>, target: usize) {
    let mut guard = match counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    let cv = Arc::clone(&guard.lto_cv);
    while guard.lto_links < target {
        guard = match cv.wait(guard) {
            Ok(g) => g,
            Err(err) => panic!("lto_cv wait poisoned: {err}"),
        };
    }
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
            blocks: vec![IrBlock {
                id: BlockId(0),
                instructions: Vec::new(),
            }],
        })
    }
}

struct StubEmitter(Arc<AtomicUsize>);
impl SpirvEmitter for StubEmitter {
    fn emit(&self, module: &IrModule, _: &LoweringTarget) -> Result<SpirvBinary, ShaderError> {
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
