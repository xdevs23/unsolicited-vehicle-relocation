// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BufferHandle, ContentDigest,
    DescriptorResourceRef, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsBackendConsumer, GraphicsDevice, InlineSamplerBinding, PipelineCacheStats,
    PipelineHandle, PipelineKind, PipelineResolver, PipelineResolverConfig,
    PipelineResolverFactory, PipelineResolverFactoryConsumer, PipelineStageMask,
    PipelineStateDescriptor, PipelineTier, RecordedGpuOp, ResolvedPipeline, RootArgumentKind,
    RootArgumentLayout, ShaderStage, StageBytecodeRef,
};
use uvr_runtime_core::CreatedComObject;

use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12CommandQueueDesc,
    D3D12DescriptorHeapDesc, D3D12ResourceDesc, DxgiSampleDesc, descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi_types::ParsedPipelineDesc;
use crate::pso_resolve::{SubmittedPipelineJob, resolve_submitted_pipelines};
use crate::state::{
    BundleRootConstantOverlay, CbvSrvUavDescriptor, CommandQueueState, DescriptorHeapState,
    ObjectMeta, RecordedCmdOp, RecordedDispatchState, insert_unique,
};
use crate::tests::create_device_with_iid;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::render_present_tests::committed_resource;

pub(super) struct DualStrideTableResolver {
    pub(super) stride_digest: ContentDigest,
}

impl PipelineResolver for DualStrideTableResolver {
    fn resolve_graphics(
        &self,
        _: &PipelineStateDescriptor,
        _: &DrawVariantKey,
        _: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn resolve_compute(
        &self,
        desc: &PipelineStateDescriptor,
        _: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        let id = if desc.pipeline_digest == self.stride_digest {
            NonZeroU64::MIN
        } else {
            NonZeroU64::MIN.saturating_add(1)
        };
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(id),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn on_frame_boundary(&self, _: FramePaceSample) -> Result<FrameOptimizationReport, GfxError> {
        Ok(FrameOptimizationReport::default())
    }
    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        Ok(())
    }
    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }
    fn pipeline_descriptor_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        Some(4)
    }
    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        Some(0)
    }
    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        Some(Vec::new())
    }
    fn pipeline_uses_sampler_heap(&self, _: PipelineHandle) -> bool {
        false
    }
    fn pipeline_uses_global_va_table(&self, _: PipelineHandle) -> bool {
        false
    }
    fn pipeline_uses_buffer_stride_table(&self, handle: PipelineHandle) -> bool {
        handle == PipelineHandle::new(NonZeroU64::MIN)
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        Some([64, 1, 1])
    }
}

pub(super) struct DualStrideTableResolverFactory {
    pub(super) stride_digest: ContentDigest,
}

impl PipelineResolverFactory for DualStrideTableResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(DualStrideTableResolver {
            stride_digest: self.stride_digest,
        }))
    }
}

pub(super) fn create_committed_buffer(
    module: &D3D12XModule,
    dev: CreatedComObject,
    size: u64,
) -> CreatedComObject {
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    committed_resource(module, dev, D3D12_HEAP_TYPE_DEFAULT, &desc)
}

pub(super) fn compute_job(digest: ContentDigest) -> SubmittedPipelineJob {
    let d = ParsedPipelineDesc::default_d3d12(PipelineKind::Compute);
    SubmittedPipelineJob {
        descriptor: Arc::new(PipelineStateDescriptor {
            pipeline_digest: digest,
            kind: PipelineKind::Compute,
            stages: PipelineStageMask::COMPUTE,
            stage_digests: vec![(ShaderStage::Compute, digest)],
            root_signature_digest: None,
            root_argument_layout: None,
            color_formats: d.color_formats,
            depth_format: d.depth_format,
            sample_count: d.sample_count,
            sample_quality: d.sample_quality,
            topology_class: d.topology_class,
            strip_cut: d.strip_cut,
            blend: d.blend,
            rasterizer: d.rasterizer,
            depth_stencil: d.depth_stencil,
            input_elements: d.input_elements,
            stream_output: d.stream_output,
            view_instancing: d.view_instancing,
            sample_mask: d.sample_mask,
            flags: d.flags,
        }),
        variant: DrawVariantKey::default(),
        stages: vec![(ShaderStage::Compute, digest, Arc::from([0u8; 4]))],
        already_resolved: false,
    }
}

pub(super) struct StrideDispatchFixture {
    pub(super) module: D3D12XModule,
    pub(super) dev_handle: u64,
    pub(super) queue_handle: u64,
    pub(super) stride_digest: ContentDigest,
    pub(super) plain_digest: ContentDigest,
    pub(super) heap_gpu_a: u64,
    pub(super) heap_gpu_b: u64,
    pub(super) root_layout: RootArgumentLayout,
}

impl StrideDispatchFixture {
    pub(super) fn make_dispatch(&self, digest: ContentDigest, table_gpu: u64) -> RecordedCmdOp {
        RecordedCmdOp::Dispatch(Box::new(RecordedDispatchState {
            pipeline_digest: digest,
            variant: DrawVariantKey::default(),
            pso_root_layout: Some(self.root_layout.clone()),
            root_constants: Vec::new(),
            root_constant_overlay: BundleRootConstantOverlay::default(),
            root_views: Vec::new(),
            root_tables: vec![(0, table_gpu)],
            root_signature: None,
            bound_sampler_heap: None,
            group_x: 1,
            group_y: 1,
            group_z: 1,
            use_thread_dimensions: false,
        }))
    }
}

fn install_queue_and_heap(
    tables: &mut crate::state::ObjectTables,
    dev_handle: u64,
    buf_a: u64,
    buf_b: u64,
) -> (u64, Arc<dyn PipelineResolver>, u64, u64) {
    let Ok(qh) = tables.alloc_handle() else {
        panic!("queue handle alloc failed");
    };
    assert!(
        insert_unique(
            &mut tables.command_queues,
            qh,
            CommandQueueState {
                meta: ObjectMeta::default(),
                device_handle: dev_handle,
                desc: D3D12CommandQueueDesc {
                    queue_type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    priority: 0,
                    flags: 0,
                    node_mask: 0,
                },
                last_ticket: None,
                pending_waits: Vec::new(),
                pending_fence_waits: Vec::new(),
                last_write_seq: 0,
            },
        )
        .is_ok()
    );
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let Ok(heap_h) = tables.alloc_handle() else {
        panic!("heap handle alloc failed");
    };
    let cpu_base = 0x0000_0200_0000_1000u64;
    let gpu_base = 0x0000_0300_0000_1000u64;
    assert!(
        insert_unique(
            &mut tables.descriptor_heaps,
            heap_h,
            DescriptorHeapState {
                meta: ObjectMeta::default(),
                device_handle: dev_handle,
                desc: D3D12DescriptorHeapDesc {
                    heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 8,
                    flags: 1,
                    node_mask: 0,
                },
                cpu_start: cpu_base,
                cpu_end: cpu_base + 8 * inc,
                gpu_start: gpu_base,
                gpu_device: None,
                host_alloc: None,
                gpu_sampler_heap_set: None,
                synced_samplers: Vec::new(),
            },
        )
        .is_ok()
    );
    if let Some(d) = tables.devices.get_mut(&dev_handle) {
        d.cbv_srv_uav_views.extend([
            (
                cpu_base,
                CbvSrvUavDescriptor::Buffer {
                    resource_handle: buf_a,
                    offset: 0,
                    size: 256,
                    is_uav: false,
                    stride: 8,
                },
            ),
            (
                cpu_base + 2 * inc,
                CbvSrvUavDescriptor::Buffer {
                    resource_handle: buf_b,
                    offset: 0,
                    size: 512,
                    is_uav: true,
                    stride: 32,
                },
            ),
            (
                cpu_base + 4 * inc,
                CbvSrvUavDescriptor::Buffer {
                    resource_handle: buf_a,
                    offset: 0,
                    size: 256,
                    is_uav: false,
                    stride: 0,
                },
            ),
        ]);
    }
    let Some(res) = tables.pipeline_resolver_for(dev_handle) else {
        panic!("resolver missing");
    };
    (qh, res, gpu_base, gpu_base + 4 * inc)
}

pub(super) fn setup_stride_dispatch_fixture() -> StrideDispatchFixture {
    let gpu_state = Arc::new(Mutex::new(MockGpuState::new()));
    let stride_digest = ContentDigest::from_bytes([0x11; 32]);
    let plain_digest = ContentDigest::from_bytes([0x22; 32]);
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&gpu_state),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(DualStrideTableResolverFactory {
        stride_digest,
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let buf_a = create_committed_buffer(&module, dev, 256);
    let buf_b = create_committed_buffer(&module, dev, 512);
    let (queue_handle, resolver, heap_gpu_a, heap_gpu_b) = {
        let Ok(mut tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        install_queue_and_heap(&mut tables, dev.handle, buf_a.handle, buf_b.handle)
    };
    resolve_submitted_pipelines(
        &module.inner,
        dev.handle,
        resolver.as_ref(),
        &[compute_job(stride_digest), compute_job(plain_digest)],
    );
    StrideDispatchFixture {
        module,
        dev_handle: dev.handle,
        queue_handle,
        stride_digest,
        plain_digest,
        heap_gpu_a,
        heap_gpu_b,
        root_layout: RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: false,
        }]),
    }
}

pub(super) fn find_stride_bindings(ops: &[RecordedGpuOp]) -> Vec<Option<(BufferHandle, u64, u64)>> {
    ops.iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(bind) => Some(bind.writes.iter().find_map(|w| {
                if w.set == BUFFER_STRIDE_TABLE_DESCRIPTOR_SET
                    && w.binding == BUFFER_STRIDE_TABLE_BINDING
                    && let DescriptorResourceRef::Buffer {
                        buffer,
                        offset,
                        range,
                    } = w.resource
                {
                    Some((buffer, offset, range))
                } else {
                    None
                }
            })),
            _ => None,
        })
        .collect()
}
