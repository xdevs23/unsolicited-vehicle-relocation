// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_gfx_core::{
    BufferDesc, BufferHandle, CompiledShaderStage, ContentDigest, CreatedPipeline,
    CreatedPipelineLibrary, DrawVariantKey, GfxError, GpuCapabilities, GpuFeatureFlags,
    GpuPressureObserver, GraphicsDevice, ImageDesc, ImageHandle, MemoryBudgetSnapshot,
    MemoryPoolStats, ObserverId, PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode, PipelineResolverConfig,
    PipelineStateDescriptor, PipelineTimestampSample, PixelFormat, PrimitiveTopology, QueueRole,
    ReclaimOutcome, RecordedGpuOp, ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle,
    SamplerHeapUpdate, ShaderStage, StageBytecodeRef, StagingUploadResult, SubmissionTicket,
    Swapchain, SwapchainConfig,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BlockId, ContainerDecoder, DecodedContainer, FragmentExecutionControl, FragmentOutputTypes,
    InterpolationMode, IrBlock, IrInst, IrModule, IrOp, IrType, IsaLifter, LoweringProfile,
    PipelineCompilerSlot, RectListVaryingDesc, RegisterContract, RootArgumentLayout, ScalarType,
    ShaderError, ShaderStageTools, SpirvBinary, SpirvEmitter, UserSgprLayout, ValueId, WaveSize,
};

use crate::keys::{emitted_stage_cache_key, pre_raster_key};
use crate::register;
use crate::tests_fixtures::{make_graphics_desc, tier2_test_config};
use crate::tests_mock::MockDevice;

#[test]
fn emitted_stage_cache_key_distinguishes_fragment_output_scalar_types() {
    let digest = ContentDigest::from_bytes([0x55; 32]);
    let float_out = FragmentOutputTypes::from_pixel_formats(&[PixelFormat::Rgba8Unorm]);
    let uint_out = FragmentOutputTypes::from_pixel_formats(&[PixelFormat::Rgba32Uint]);
    let sint_out = FragmentOutputTypes::from_pixel_formats(&[PixelFormat::Rgba32Sint]);

    let key_float =
        emitted_stage_cache_key(ShaderStage::Fragment, digest, None, &[], false, float_out);
    let key_unsigned =
        emitted_stage_cache_key(ShaderStage::Fragment, digest, None, &[], false, uint_out);
    let key_signed =
        emitted_stage_cache_key(ShaderStage::Fragment, digest, None, &[], false, sint_out);

    assert!(key_float.is_ok());
    assert!(key_unsigned.is_ok());
    assert!(key_signed.is_ok());
    assert_ne!(key_float, key_unsigned);
    assert_ne!(key_float, key_signed);
    assert_ne!(key_unsigned, key_signed);
}

#[test]
fn pre_raster_key_distinguishes_geometry_shader_digest() {
    let vs = ContentDigest::from_bytes([0x11; 32]);
    let layout = ContentDigest::from_bytes([0x22; 32]);
    let desc = make_graphics_desc(1, false, vs, vs);
    let no_gs = pre_raster_key(vs, None, &desc.rasterizer, desc.topology_class, layout);
    let gs_a = pre_raster_key(
        vs,
        Some([0xAA; 32]),
        &desc.rasterizer,
        desc.topology_class,
        layout,
    );
    let gs_b = pre_raster_key(
        vs,
        Some([0xBB; 32]),
        &desc.rasterizer,
        desc.topology_class,
        layout,
    );
    assert_ne!(no_gs, gs_a);
    assert_ne!(gs_a, gs_b);
}

struct RectListTestDecoder;
impl ContainerDecoder for RectListTestDecoder {
    fn format_name(&self) -> &'static str {
        "rectlist-test"
    }
    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let stage = if raw.first() == Some(&1) {
            ShaderStage::Vertex
        } else {
            ShaderStage::Fragment
        };
        Ok(DecodedContainer {
            stage,
            hw_stage: stage,
            bytecode: raw.to_vec(),
            bindings: Vec::new(),
            register_contract: RegisterContract {
                user_sgpr_count: 0,
                input_vgpr_count: 4,
                wave_size: WaveSize::Wave32,
                workgroup_size: [1, 1, 1],
                workgroup_id_enables: [false; 3],
                interpolants: Vec::new(),
                vertex_inputs: Vec::new(),
                fragment_attr_locations: Vec::new(),
                mesh: None,
                ps_stage: None,
                vs_stage: None,
            },
            user_sgpr_layout: UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

struct RectListTestLifter;
impl IsaLifter for RectListTestLifter {
    fn lift(
        &self,
        container: &DecodedContainer,
        root_layout: Option<&RootArgumentLayout>,
    ) -> Result<IrModule, ShaderError> {
        let vec4_f32 = IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        };
        let instructions = if container.stage == ShaderStage::Vertex {
            vec![
                IrInst {
                    result: Some(ValueId(0)),
                    result_type: vec4_f32,
                    op: IrOp::Const { bits: 0 },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::StoreOutput {
                        location: 2,
                        value: ValueId(0),
                        predicate: None,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ]
        } else {
            vec![
                IrInst {
                    result: Some(ValueId(0)),
                    result_type: vec4_f32,
                    op: IrOp::LoadInput {
                        location: 2,
                        interpolation: InterpolationMode::Flat,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::StoreOutput {
                        location: 0,
                        value: ValueId(0),
                        predicate: None,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ]
        };
        Ok(IrModule {
            stage: container.stage,
            hw_stage: container.hw_stage,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            entry_block: BlockId(0),
            bindings: Vec::new(),
            root_argument_layout: root_layout.cloned().unwrap_or_default(),
            mesh: None,
            fragment_control: FragmentExecutionControl::default(),
            code_data: None,
            blocks: vec![IrBlock {
                id: BlockId(0),
                instructions,
            }],
        })
    }
}

struct RectListTestEmitter {
    gs_emits: Arc<AtomicUsize>,
    saw_flat_loc2: Arc<AtomicUsize>,
}

impl SpirvEmitter for RectListTestEmitter {
    fn emit_with_profile(
        &self,
        module: &IrModule,
        _: &LoweringProfile,
    ) -> Result<SpirvBinary, ShaderError> {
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

    fn emit_rectlist_geometry(
        &self,
        outputs: &[RectListVaryingDesc],
    ) -> Result<SpirvBinary, ShaderError> {
        assert!(self.gs_emits.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        if outputs
            == [RectListVaryingDesc {
                location: 2,
                scalar: ScalarType::F32,
                flat: true,
            }]
        {
            assert!(self.saw_flat_loc2.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        }
        Ok(SpirvBinary {
            stage: ShaderStage::Geometry,
            words: vec![0x0723_0203, 0x0001_0500, 0, 9, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
            image_component_types: BTreeMap::new(),
            image_view_kinds: BTreeMap::new(),
        })
    }
}

struct SpyGeometryDevice {
    inner: Arc<MockDevice>,
    gpl_gs_count: Arc<AtomicUsize>,
    mono_gs_count: Arc<AtomicUsize>,
}

impl GraphicsDevice for SpyGeometryDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        self.inner.capabilities()
    }
    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        self.inner.refresh_memory_budgets()
    }
    fn create_swapchain(&self, c: &SwapchainConfig) -> Result<Box<dyn Swapchain>, GfxError> {
        self.inner.create_swapchain(c)
    }
    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError> {
        self.inner.memory_stats()
    }
    fn create_buffer(&self, d: &BufferDesc) -> Result<BufferHandle, GfxError> {
        self.inner.create_buffer(d)
    }
    fn destroy_buffer(&self, h: BufferHandle) -> Result<(), GfxError> {
        self.inner.destroy_buffer(h)
    }
    fn buffer_device_address(&self, h: BufferHandle) -> Result<u64, GfxError> {
        self.inner.buffer_device_address(h)
    }
    fn create_image(&self, d: &ImageDesc) -> Result<ImageHandle, GfxError> {
        self.inner.create_image(d)
    }
    fn destroy_image(&self, h: ImageHandle) -> Result<(), GfxError> {
        self.inner.destroy_image(h)
    }
    fn create_sampler_heap_set(&self, n: u32) -> Result<SamplerHeapSetHandle, GfxError> {
        self.inner.create_sampler_heap_set(n)
    }
    fn update_sampler_heap_set(
        &self,
        h: SamplerHeapSetHandle,
        u: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner.update_sampler_heap_set(h, u)
    }
    fn destroy_sampler_heap_set(&self, h: SamplerHeapSetHandle) -> Result<(), GfxError> {
        self.inner.destroy_sampler_heap_set(h)
    }
    fn create_resource_heap_set(&self, n: u32) -> Result<ResourceHeapSetHandle, GfxError> {
        self.inner.create_resource_heap_set(n)
    }
    fn update_resource_heap_set(
        &self,
        h: ResourceHeapSetHandle,
        u: &[ResourceHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner.update_resource_heap_set(h, u)
    }
    fn destroy_resource_heap_set(&self, h: ResourceHeapSetHandle) -> Result<(), GfxError> {
        self.inner.destroy_resource_heap_set(h)
    }
    fn upload_buffer(
        &self,
        h: BufferHandle,
        o: u64,
        d: &[u8],
    ) -> Result<StagingUploadResult, GfxError> {
        self.inner.upload_buffer(h, o, d)
    }
    fn submit_ops(
        &self,
        q: QueueRole,
        ops: &[RecordedGpuOp],
        w: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        self.inner.submit_ops(q, ops, w)
    }
    fn is_ticket_completed(&self, t: SubmissionTicket) -> Result<bool, GfxError> {
        self.inner.is_ticket_completed(t)
    }
    fn wait_ticket(&self, t: SubmissionTicket) -> Result<(), GfxError> {
        self.inner.wait_ticket(t)
    }
    fn wait_idle(&self) -> Result<(), GfxError> {
        self.inner.wait_idle()
    }
    fn reclaim_memory(&self, b: u64) -> Result<ReclaimOutcome, GfxError> {
        self.inner.reclaim_memory(b)
    }
    fn register_pressure_observer(
        &self,
        o: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        self.inner.register_pressure_observer(o)
    }
    fn unregister_pressure_observer(&self, id: ObserverId) -> Result<(), GfxError> {
        self.inner.unregister_pressure_observer(id)
    }
    fn create_pipeline_layout(
        &self,
        d: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError> {
        self.inner.create_pipeline_layout(d)
    }
    fn destroy_pipeline_layout(&self, h: PipelineLayoutHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline_layout(h)
    }
    fn create_graphics_pipeline_library(
        &self,
        part: &PipelineLibraryPart,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        if let PipelineLibraryPart::PreRasterization {
            geometry: Some(gs), ..
        } = part
        {
            assert_eq!(gs.stage, ShaderStage::Geometry);
            assert!(self.gpl_gs_count.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        }
        self.inner.create_graphics_pipeline_library(part, layout)
    }
    fn destroy_pipeline_library(&self, h: PipelineLibraryHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline_library(h)
    }
    fn link_graphics_pipeline(
        &self,
        libs: &[PipelineLibraryHandle],
        layout: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner.link_graphics_pipeline(libs, layout, mode)
    }
    fn create_monolithic_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        if stages.iter().any(|s| s.stage == ShaderStage::Geometry) {
            assert!(self.mono_gs_count.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        }
        self.inner
            .create_monolithic_graphics_pipeline(desc, variant, stages, layout)
    }
    fn create_compute_pipeline(
        &self,
        s: &CompiledShaderStage,
        l: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner.create_compute_pipeline(s, l)
    }
    fn destroy_pipeline(&self, h: PipelineHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline(h)
    }
    fn drain_pipeline_timestamps(&self) -> Result<Vec<PipelineTimestampSample>, GfxError> {
        self.inner.drain_pipeline_timestamps()
    }
    fn set_pipeline_timestamps_enabled(&self, enabled: bool) -> Result<(), GfxError> {
        self.inner.set_pipeline_timestamps_enabled(enabled)
    }
    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError> {
        self.inner.export_pipeline_cache()
    }
    fn import_pipeline_cache(&self, b: &[u8]) -> Result<(), GfxError> {
        self.inner.import_pipeline_cache(b)
    }
}

#[test]
fn rectlist_topology_attaches_geometry_shader_for_gpl_and_monolithic_pipelines() {
    for gpl in [true, false] {
        let mut store = LayerStore::new();
        register(&mut store);
        let Ok(compiler) = store.one::<PipelineCompilerSlot>() else {
            panic!("compiler must register");
        };
        let gs_emits = Arc::new(AtomicUsize::new(0));
        let saw_flat_loc2 = Arc::new(AtomicUsize::new(0));
        let tools = ShaderStageTools {
            decoders: vec![Box::new(RectListTestDecoder)],
            lifter: Box::new(RectListTestLifter),
            emitter: Box::new(RectListTestEmitter {
                gs_emits: Arc::clone(&gs_emits),
                saw_flat_loc2: Arc::clone(&saw_flat_loc2),
            }),
        };
        let factory = compiler.build_resolver_factory(tools);
        let mut features = GpuFeatureFlags::TIMELINE_SEMAPHORE
            | GpuFeatureFlags::DYNAMIC_RENDERING
            | GpuFeatureFlags::GEOMETRY_SHADER;
        if gpl {
            features |=
                GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY | GpuFeatureFlags::GPL_FAST_LINKING;
        }
        let (mock, counters) = MockDevice::with_features(features);
        let gpl_gs_count = Arc::new(AtomicUsize::new(0));
        let mono_gs_count = Arc::new(AtomicUsize::new(0));
        let spy = Arc::new(SpyGeometryDevice {
            inner: mock,
            gpl_gs_count: Arc::clone(&gpl_gs_count),
            mono_gs_count: Arc::clone(&mono_gs_count),
        });
        let cfg = if gpl {
            tier2_test_config()
        } else {
            PipelineResolverConfig {
                enable_tier2: false,
                cache_dir: None,
                async_graphics_compile: false,
            }
        };
        let Ok(resolver) = factory.create_resolver(spy, &cfg) else {
            panic!("resolver must build");
        };

        let vs_bytes = [1u8, 0x33];
        let fs_bytes = [2u8, 0x44];
        let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes());
        let fs_digest = ContentDigest::from_bytes(*blake3::hash(&fs_bytes).as_bytes());
        let desc = make_graphics_desc(42, false, vs_digest, fs_digest);
        let stages = [
            StageBytecodeRef {
                stage: ShaderStage::Vertex,
                digest: vs_digest,
                bytes: &vs_bytes,
            },
            StageBytecodeRef {
                stage: ShaderStage::Fragment,
                digest: fs_digest,
                bytes: &fs_bytes,
            },
        ];

        let tri = DrawVariantKey {
            primitive_topology: PrimitiveTopology::TriangleList,
            ..DrawVariantKey::default()
        };
        let rect = DrawVariantKey {
            primitive_topology: PrimitiveTopology::RectList,
            ..DrawVariantKey::default()
        };
        assert!(resolver.resolve_graphics(&desc, &tri, &stages).is_ok());
        assert_eq!(gs_emits.load(Ordering::SeqCst), 0);

        assert!(resolver.resolve_graphics(&desc, &rect, &stages).is_ok());
        assert_eq!(gs_emits.load(Ordering::SeqCst), 1);
        assert_eq!(saw_flat_loc2.load(Ordering::SeqCst), 1);
        if gpl {
            assert_eq!(gpl_gs_count.load(Ordering::SeqCst), 1);
            assert_eq!(counters.snapshot().pr_libs_created, 2);
        } else {
            assert_eq!(mono_gs_count.load(Ordering::SeqCst), 1);
        }
    }
}
