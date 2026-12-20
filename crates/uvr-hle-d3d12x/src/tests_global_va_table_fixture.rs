// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, ContentDigest, DescriptorResourceRef, DrawVariantKey, FrameOptimizationReport,
    FramePaceSample, GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GfxError,
    GraphicsBackendConsumer, GraphicsDevice, ImageUsageFlags, InlineSamplerBinding,
    PipelineCacheStats, PipelineHandle, PipelineKind, PipelineResolver, PipelineResolverConfig,
    PipelineResolverFactory, PipelineResolverFactoryConsumer, PipelineStageMask,
    PipelineStateDescriptor, PipelineTier, RecordedGpuOp, ResolvedPipeline, RootArgumentKind,
    RootArgumentLayout, ShaderStage, StageBytecodeRef,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12CommandQueueDesc, D3D12HeapProperties, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi_types::ParsedPipelineDesc;
use crate::pso_resolve::{SubmittedPipelineJob, resolve_submitted_pipelines};
use crate::queue_submit::queue_execute_command_lists;
use crate::state::{
    BundleRootConstantOverlay, CommandListState, CommandQueueState, ObjectMeta, RecordedCmdOp,
    RecordedDispatchState, ResourceBackingFlags, ResourceState, insert_unique,
};
use crate::tests::mock_gfx::{BdaSupport, MockGpuState, MockGraphicsBackend};
use crate::tests::{create_device_with_iid, make_proxy, ptr_u64};
use crate::va_map::GpuVaEntry;

struct DualVaTableResolver {
    va_table_digest: ContentDigest,
}

impl PipelineResolver for DualVaTableResolver {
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
        let id = if desc.pipeline_digest == self.va_table_digest {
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
        Some(0)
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
    fn pipeline_uses_global_va_table(&self, handle: PipelineHandle) -> bool {
        handle == PipelineHandle::new(NonZeroU64::MIN)
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        Some([64, 1, 1])
    }
}

struct DualVaTableResolverFactory {
    va_table_digest: ContentDigest,
}

impl PipelineResolverFactory for DualVaTableResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(DualVaTableResolver {
            va_table_digest: self.va_table_digest,
        }))
    }
}

pub(super) struct DispatchFixture {
    pub(super) module: D3D12XModule,
    pub(super) gpu_state: Arc<Mutex<MockGpuState>>,
    pub(super) dev_handle: u64,
    pub(super) queue_handle: u64,
    pub(super) va_digest: ContentDigest,
    pub(super) plain_digest: ContentDigest,
}

pub(super) fn setup_dispatch_fixture(disable_bda: bool) -> DispatchFixture {
    let gpu_state = Arc::new(Mutex::new(MockGpuState {
        bda_support: if disable_bda {
            BdaSupport::Disabled
        } else {
            BdaSupport::Enabled
        },
        ..MockGpuState::new()
    }));
    let va_digest = ContentDigest::from_bytes([0xAA; 32]);
    let plain_digest = ContentDigest::from_bytes([0xBB; 32]);

    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&gpu_state),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(DualVaTableResolverFactory {
        va_table_digest: va_digest,
    }));

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue_handle, resolver) = {
        let Ok(mut tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Ok(qh) = tables.alloc_handle() else {
            panic!("queue handle alloc failed");
        };
        assert!(
            insert_unique(
                &mut tables.command_queues,
                qh,
                CommandQueueState {
                    meta: ObjectMeta::default(),
                    device_handle: dev.handle,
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
        let Some(res) = tables.pipeline_resolver_for(dev.handle) else {
            panic!("pipeline resolver must be attached");
        };
        (qh, res)
    };
    let make_job = |digest: ContentDigest| {
        let defaults = ParsedPipelineDesc::default_d3d12(PipelineKind::Compute);
        SubmittedPipelineJob {
            descriptor: Arc::new(PipelineStateDescriptor {
                pipeline_digest: digest,
                kind: PipelineKind::Compute,
                stages: PipelineStageMask::COMPUTE,
                stage_digests: vec![(ShaderStage::Compute, digest)],
                root_signature_digest: None,
                root_argument_layout: None,
                color_formats: defaults.color_formats,
                depth_format: defaults.depth_format,
                sample_count: defaults.sample_count,
                sample_quality: defaults.sample_quality,
                topology_class: defaults.topology_class,
                strip_cut: defaults.strip_cut,
                blend: defaults.blend,
                rasterizer: defaults.rasterizer,
                depth_stencil: defaults.depth_stencil,
                input_elements: defaults.input_elements,
                stream_output: defaults.stream_output,
                view_instancing: defaults.view_instancing,
                sample_mask: defaults.sample_mask,
                flags: defaults.flags,
            }),
            variant: DrawVariantKey::default(),
            stages: vec![(ShaderStage::Compute, digest, Arc::from([0u8; 4]))],
            already_resolved: false,
        }
    };
    let jobs = vec![make_job(va_digest), make_job(plain_digest)];
    resolve_submitted_pipelines(&module.inner, dev.handle, resolver.as_ref(), &jobs);

    DispatchFixture {
        module,
        gpu_state,
        dev_handle: dev.handle,
        queue_handle,
        va_digest,
        plain_digest,
    }
}

pub(super) fn make_dispatch_op(digest: ContentDigest, root_constants: Vec<u32>) -> RecordedCmdOp {
    let Ok(rc_len) = u32::try_from(root_constants.len()) else {
        panic!("root constant count overflow");
    };
    RecordedCmdOp::Dispatch(Box::new(RecordedDispatchState {
        pipeline_digest: digest,
        variant: DrawVariantKey::default(),
        pso_root_layout: Some(RootArgumentLayout::new(vec![
            RootArgumentKind::RootConstants {
                num_32bit_values: rc_len,
            },
        ])),
        root_constants,
        root_constant_overlay: BundleRootConstantOverlay::default(),
        root_views: Vec::new(),
        root_tables: Vec::new(),
        root_signature: None,
        bound_sampler_heap: None,
        group_x: 1,
        group_y: 1,
        group_z: 1,
        use_thread_dimensions: false,
    }))
}

pub(super) fn register_uma_buffer(
    module: &D3D12XModule,
    dev_handle: u64,
    guest_va: u64,
    byte_size: u64,
) -> u64 {
    let Ok(mut tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let gpu_device = tables.gpu_device_for(dev_handle);
    let Ok(res_handle) = tables.alloc_handle() else {
        panic!("resource handle alloc failed");
    };
    assert!(
        insert_unique(
            &mut tables.resources,
            res_handle,
            ResourceState {
                meta: ObjectMeta::default(),
                device_handle: dev_handle,
                desc: D3D12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    pad0: 0,
                    alignment: 0,
                    width: byte_size,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 0,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 1,
                    flags: 0,
                    pad1: 0,
                },
                heap_props: D3D12HeapProperties {
                    heap_type: D3D12_HEAP_TYPE_DEFAULT,
                    cpu_page_property: 0,
                    memory_pool_preference: 0,
                    creation_node_mask: 1,
                    visible_node_mask: 1,
                },
                heap_flags: 0,
                byte_size,
                gpu_va: guest_va,
                is_placed: false,
                is_uma_backed: true,
                gpu_device,
                gpu_buffer: None,
                gpu_image: None,
                gpu_image_usage: ImageUsageFlags::empty(),
                backing_flags: ResourceBackingFlags::default(),
                cpu_backing: None,
                map_count: 0,
                host_alloc: None,
            },
        )
        .is_ok()
    );
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        assert!(
            dev.va_map
                .insert(GpuVaEntry {
                    resource_handle: res_handle,
                    buffer: None,
                    base_va: guest_va,
                    size: byte_size,
                })
                .is_ok()
        );
    }
    res_handle
}

pub(super) fn execute_recorded_ops(f: &DispatchFixture, ops: Vec<RecordedCmdOp>) -> u64 {
    let cmd_handle = {
        let Ok(mut tables) = f.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Ok(ch) = tables.alloc_handle() else {
            panic!("cmd handle alloc failed");
        };
        let mut cmd =
            CommandListState::new(f.dev_handle, D3D12_COMMAND_LIST_TYPE_COMPUTE, 0, None, true);
        cmd.recorded_ops = ops;
        assert!(insert_unique(&mut tables.command_lists, ch, cmd).is_ok());
        ch
    };
    let proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd_handle);
    let list_ptrs = [ptr_u64(&raw const proxy)];
    let outcome = queue_execute_command_lists(
        &f.module.inner,
        f.queue_handle,
        &[1, ptr_u64(list_ptrs.as_ptr())],
        true,
    );
    if let Ok(mut tables) = f.module.inner.lock_tables() {
        drop(tables.command_lists.remove(&cmd_handle));
    }
    outcome.return_value
}

pub(super) fn split_u64_dwords(va: u64) -> [u32; 2] {
    let Ok(lo) = u32::try_from(va & 0xFFFF_FFFF) else {
        panic!("lo dword overflow");
    };
    let Ok(hi) = u32::try_from(va >> 32) else {
        panic!("hi dword overflow");
    };
    [lo, hi]
}

pub(super) fn find_set5_binding(ops: &[RecordedGpuOp]) -> Option<(BufferHandle, u64, u64)> {
    ops.iter().find_map(|op| match op {
        RecordedGpuOp::BindDescriptors(bind) => bind.writes.iter().find_map(|w| {
            if w.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
                && w.binding == GLOBAL_VA_TABLE_BINDING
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
        }),
        _ => None,
    })
}
