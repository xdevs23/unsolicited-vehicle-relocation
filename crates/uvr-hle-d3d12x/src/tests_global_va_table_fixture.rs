// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, DescriptorResourceRef, DrawVariantKey, FrameOptimizationReport, FramePaceSample,
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GfxError, GraphicsBackendConsumer,
    GraphicsDevice, InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineResolverFactory, PipelineResolverFactoryConsumer,
    PipelineStateDescriptor, PipelineTier, RecordedGpuOp, ResolvedPipeline, StageBytecodeRef,
};
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12CommandQueueDesc,
    D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12ComputePipelineStateDescRaw;
use crate::rootsig::{
    RootParameterKind, RootParameterModel, RootSignatureModel, RootSignatureVersion,
};
use crate::tests::mock_gfx::{BdaSupport, MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct DualVaTableResolver {
    va_shader: Vec<u8>,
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
        _: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        let id = if stage.bytes == self.va_shader.as_slice() {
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
    va_shader: Vec<u8>,
}

impl PipelineResolverFactory for DualVaTableResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(DualVaTableResolver {
            va_shader: self.va_shader.clone(),
        }))
    }
}

pub(super) struct DispatchFixture {
    pub(super) module: D3D12XModule,
    pub(super) gpu_state: MockGpuHandle,
    pub(super) dev: CreatedComObject,
    pub(super) queue: CreatedComObject,
    pub(super) alloc: CreatedComObject,
    pub(super) rs: CreatedComObject,
    pub(super) va_pso: CreatedComObject,
    pub(super) plain_pso: CreatedComObject,
}

impl DispatchFixture {
    pub(super) fn release_all(&self) {
        for obj in [
            self.plain_pso,
            self.va_pso,
            self.rs,
            self.alloc,
            self.queue,
            self.dev,
        ] {
            self.module.release_com(obj.iface_id, obj.handle);
        }
    }
}

fn create_const_root_sig(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::Constants {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
            },
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let Ok(blob) = model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            u64::try_from(blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

pub(super) fn setup_dispatch_fixture(disable_bda: bool) -> DispatchFixture {
    clear_com_vtables();
    let gpu_state = MockGpuHandle::new();
    if disable_bda {
        gpu_state.set_bda_support(BdaSupport::Disabled);
    }
    let va_shader = make_dummy_dxbc(&[(b"SHEX", b"global_va_table_cs")]);
    let plain_shader = make_dummy_dxbc(&[(b"SHEX", b"plain_compute_cs")]);

    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: gpu_state.clone(),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(DualVaTableResolverFactory {
        va_shader: va_shader.clone(),
    }));

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rs = create_const_root_sig(&module, dev);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let mut out = 0u64;
    let va_desc = D3D12ComputePipelineStateDescRaw {
        root_signature_ptr: ptr_u64(&raw const rs_proxy),
        cs: bytecode_ref(&va_shader),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let va_pso = create_com_obj(
        &module,
        dev,
        11,
        &[ptr_u64(&raw const va_desc), 0, ptr_u64(&raw mut out)],
    );
    let plain_desc = D3D12ComputePipelineStateDescRaw {
        root_signature_ptr: ptr_u64(&raw const rs_proxy),
        cs: bytecode_ref(&plain_shader),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let plain_pso = create_com_obj(
        &module,
        dev,
        11,
        &[ptr_u64(&raw const plain_desc), 0, ptr_u64(&raw mut out)],
    );
    let q_desc = D3D12CommandQueueDesc {
        queue_type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(
        &module,
        dev,
        9,
        &[
            u64::from(D3D12_COMMAND_LIST_TYPE_COMPUTE),
            0,
            ptr_u64(&raw mut out),
        ],
    );

    DispatchFixture {
        module,
        gpu_state,
        dev,
        queue,
        alloc,
        rs,
        va_pso,
        plain_pso,
    }
}

pub(super) fn register_uma_buffer(
    module: &D3D12XModule,
    dev: CreatedComObject,
    guest_va: u64,
    byte_size: u64,
) -> CreatedComObject {
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: byte_size,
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
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        133,
        &[
            guest_va,
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

pub(super) fn execute_dispatch(
    f: &DispatchFixture,
    use_va_pso: bool,
    root_constants: &[u32],
) -> u64 {
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, f.alloc.handle);
    let pso = if use_va_pso { f.va_pso } else { f.plain_pso };
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let mut out = 0u64;
    let cmd = create_com_obj(
        &f.module,
        f.dev,
        12,
        &[
            0,
            u64::from(D3D12_COMMAND_LIST_TYPE_COMPUTE),
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let rs_p = make_proxy(ComInterfaceId::D3D12RootSignature, f.rs.handle);
    ok_slot(&f.module, cmd, 33, &[ptr_u64(&raw const rs_p)]);
    if !root_constants.is_empty() {
        ok_slot(
            &f.module,
            cmd,
            39,
            &[
                0,
                u64::try_from(root_constants.len()).unwrap_or(0),
                ptr_u64(root_constants.as_ptr()),
                0,
            ],
        );
    }
    ok_slot(&f.module, cmd, 14, &[1, 1, 1]);
    ok_slot(&f.module, cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let list_ptrs = [ptr_u64(&raw const cmd_p)];
    let ctx = ComInvokeContext {
        has_host_allocator: true,
        ..ComInvokeContext::default()
    };
    let ComInvokeOutcome::Completed(done) = f.module.invoke_com_with_context(
        f.queue.iface_id,
        f.queue.handle,
        10,
        &[1, ptr_u64(list_ptrs.as_ptr())],
        ctx,
    ) else {
        panic!("unexpected host callback on ExecuteCommandLists");
    };
    f.module.release_com(cmd.iface_id, cmd.handle);
    done.return_value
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
