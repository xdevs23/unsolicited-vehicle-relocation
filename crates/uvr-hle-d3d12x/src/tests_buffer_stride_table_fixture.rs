// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BufferHandle, ContentDigest,
    DescriptorResourceRef, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsBackendConsumer, GraphicsDevice, InlineSamplerBinding, PipelineCacheStats,
    PipelineHandle, PipelineKind, PipelineResolver, PipelineResolverConfig,
    PipelineResolverFactory, PipelineResolverFactoryConsumer, PipelineStageMask,
    PipelineStateDescriptor, PipelineTier, RecordedGpuOp, ResolvedPipeline, RootArgumentKind,
    RootArgumentLayout, ShaderStage, StageBytecodeOwned, StageBytecodeRef,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
    D3D12ResourceDesc, DxgiSampleDesc, descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi_types::ParsedPipelineDesc;
use crate::pso_resolve::{SubmittedPipelineJob, resolve_submitted_pipelines};
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_BUFFER, D3D12ShaderResourceViewDescRaw, D3D12UnorderedAccessViewDescRaw,
};
use crate::state::{BundleRootConstantOverlay, RecordedCmdOp, RecordedDispatchState};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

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
        stages: vec![StageBytecodeOwned {
            stage: ShaderStage::Compute,
            digest,
            bytes: Arc::from([0u8; 4]),
        }],
        already_resolved: false,
    }
}

pub(super) struct StrideDispatchFixture {
    pub(super) module: D3D12XModule,
    pub(super) dev: CreatedComObject,
    pub(super) queue: CreatedComObject,
    pub(super) stride_digest: ContentDigest,
    pub(super) plain_digest: ContentDigest,
    pub(super) heap_gpu_a: u64,
    pub(super) heap_gpu_b: u64,
    pub(super) root_layout: RootArgumentLayout,
    owned: Vec<CreatedComObject>,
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
            bound_resource_heap: None,
            group_x: 1,
            group_y: 1,
            group_z: 1,
            use_thread_dimensions: false,
        }))
    }

    pub(super) fn release_all(self) {
        for obj in self.owned {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module
            .release_com(self.queue.iface_id, self.queue.handle);
        self.module.release_com(self.dev.iface_id, self.dev.handle);
    }
}

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_UINT: u32 = 36;

fn populate_stride_views(
    module: &D3D12XModule,
    dev: CreatedComObject,
    srv_buf: CreatedComObject,
    uav_buf: CreatedComObject,
    cpu_base: u64,
    inc: u64,
) {
    let srv_buf_proxy = make_proxy(ComInterfaceId::D3D12Resource, srv_buf.handle);
    let uav_buf_proxy = make_proxy(ComInterfaceId::D3D12Resource, uav_buf.handle);
    let srv_strided = D3D12ShaderResourceViewDescRaw {
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        payload_u64: 0,
        payload_w2: 32,
        payload_w3: 8,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    let uav_strided = D3D12UnorderedAccessViewDescRaw {
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        payload_u64: 0,
        payload_w2: 16,
        payload_w3: 32,
        ..D3D12UnorderedAccessViewDescRaw::default()
    };
    let srv_typed = D3D12ShaderResourceViewDescRaw {
        format: DXGI_FORMAT_R16G16_UINT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        payload_u64: 0,
        payload_w2: 64,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    let uav_typed = D3D12UnorderedAccessViewDescRaw {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        payload_u64: 0,
        payload_w2: 64,
        ..D3D12UnorderedAccessViewDescRaw::default()
    };
    let srv_plain = D3D12ShaderResourceViewDescRaw {
        format: 0,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        payload_u64: 0,
        payload_w2: 64,
        payload_w3: 0,
        payload_w4: 1,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    ok_slot(
        module,
        dev,
        18,
        &[
            ptr_u64(&raw const srv_buf_proxy),
            ptr_u64(&raw const srv_strided),
            cpu_base,
        ],
    );
    ok_slot(
        module,
        dev,
        19,
        &[
            ptr_u64(&raw const uav_buf_proxy),
            0,
            ptr_u64(&raw const uav_strided),
            cpu_base + 2 * inc,
        ],
    );
    ok_slot(
        module,
        dev,
        18,
        &[
            ptr_u64(&raw const srv_buf_proxy),
            ptr_u64(&raw const srv_plain),
            cpu_base + 4 * inc,
        ],
    );
    ok_slot(
        module,
        dev,
        18,
        &[
            ptr_u64(&raw const srv_buf_proxy),
            ptr_u64(&raw const srv_typed),
            cpu_base + inc,
        ],
    );
    ok_slot(
        module,
        dev,
        19,
        &[
            ptr_u64(&raw const uav_buf_proxy),
            0,
            ptr_u64(&raw const uav_typed),
            cpu_base + 3 * inc,
        ],
    );
}

pub(super) fn setup_stride_dispatch_fixture() -> StrideDispatchFixture {
    clear_com_vtables();
    let gpu_state = MockGpuHandle::new();
    let stride_digest = ContentDigest::from_bytes([0x11; 32]);
    let plain_digest = ContentDigest::from_bytes([0x22; 32]);
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend { state: gpu_state }));
    module.attach_pipeline_resolver_factory(Arc::new(DualStrideTableResolverFactory {
        stride_digest,
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let buf_a = create_committed_buffer(&module, dev, 256);
    let buf_b = create_committed_buffer(&module, dev, 512);

    let q_desc = D3D12CommandQueueDesc {
        queue_type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut out = 0u64;
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 8,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let heap = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
    );
    let cpu_base = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    let gpu_base = module
        .invoke_com(heap.iface_id, heap.handle, 10, &[])
        .return_value;
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    populate_stride_views(&module, dev, buf_a, buf_b, cpu_base, inc);

    let resolver = DualStrideTableResolver { stride_digest };
    assert!(
        resolve_submitted_pipelines(
            &module.inner,
            dev.handle,
            &resolver,
            &[compute_job(stride_digest), compute_job(plain_digest)],
        )
        .is_empty()
    );
    StrideDispatchFixture {
        module,
        dev,
        queue,
        stride_digest,
        plain_digest,
        heap_gpu_a: gpu_base,
        heap_gpu_b: gpu_base + 4 * inc,
        root_layout: RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: false,
        }]),
        owned: vec![heap, buf_b, buf_a],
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
