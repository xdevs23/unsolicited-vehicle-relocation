// SPDX-License-Identifier: MIT

#[path = "tests_per_param_table_scan_resolver.rs"]
mod resolver;

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, GraphicsBackendConsumer, ImageHandle, PipelineResolverFactoryConsumer,
};
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use self::resolver::ConfiguredSlotLimitFactory;
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12ConstantBufferViewDesc,
    D3D12DescriptorHeapDesc, D3D12ResourceDesc, DxgiSampleDesc, descriptor_increment_size,
};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

pub(super) struct ScanHarness {
    pub module: D3D12XModule,
    pub mock: Arc<Mutex<MockGpuState>>,
    pub dev: CreatedComObject,
    rtv_cpu: u64,
    cbv_cpu: u64,
    cbv_gpu: u64,
    inc: u64,
    rs: Option<CreatedComObject>,
    queue: CreatedComObject,
    pub cmd: CreatedComObject,
    pub owned: Vec<CreatedComObject>,
}

impl ScanHarness {
    pub(super) fn new(
        descriptor_slots: Option<u32>,
        table_slot_limits: Option<Vec<(u32, u32)>>,
        with_root_sig: bool,
    ) -> Self {
        Self::with_root_params(
            descriptor_slots,
            table_slot_limits,
            with_root_sig.then(four_param_root_params),
        )
    }

    pub(super) fn with_root_params(
        descriptor_slots: Option<u32>,
        table_slot_limits: Option<Vec<(u32, u32)>>,
        root_params: Option<Vec<RootParameterModel>>,
    ) -> Self {
        clear_com_vtables();
        let mock = Arc::new(Mutex::new(MockGpuState::new()));
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: Arc::clone(&mock),
        }));
        module.attach_pipeline_resolver_factory(Arc::new(ConfiguredSlotLimitFactory {
            descriptor_slots,
            table_slot_limits,
        }));

        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
        let rt = committed_resource(
            &module,
            dev,
            D3D12_HEAP_TYPE_DEFAULT,
            &tex2d_desc(32, 32, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        );
        let (rtv_heap, rtv_cpu, _) =
            create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
        let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
        ok_slot(
            &module,
            dev,
            20,
            &[ptr_u64(&raw const rt_proxy), 0, rtv_cpu],
        );

        let heap_ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let (cbv_heap, cbv_host_base, cbv_shader_base) = create_heap(
            &module,
            dev,
            heap_ty,
            8,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        let inc = u64::from(descriptor_increment_size(heap_ty));

        let rs = root_params.map(|params| create_root_sig(&module, dev, params));
        let (pso, queue, alloc, cmd) = create_exec_pipeline(&module, dev, rs);

        let mut owned = vec![cmd, alloc, queue, pso, cbv_heap, rtv_heap, rt];
        if let Some(rs_obj) = rs {
            owned.push(rs_obj);
        }
        Self {
            module,
            mock,
            dev,
            rtv_cpu,
            cbv_cpu: cbv_host_base,
            cbv_gpu: cbv_shader_base,
            inc,
            rs,
            queue,
            cmd,
            owned,
        }
    }

    pub(super) fn slot_cpu(&self, slot: u64) -> u64 {
        self.cbv_cpu + slot * self.inc
    }

    pub(super) fn slot_gpu(&self, slot: u64) -> u64 {
        self.cbv_gpu + slot * self.inc
    }

    pub(super) fn create_cbv_buffers(&self, count: usize) -> Vec<CreatedComObject> {
        (0..count)
            .map(|idx| {
                let b = committed_resource(
                    &self.module,
                    self.dev,
                    D3D12_HEAP_TYPE_UPLOAD,
                    &buf_desc(256),
                );
                let va = self
                    .module
                    .invoke_com(b.iface_id, b.handle, 11, &[])
                    .return_value;
                write_cbv(
                    &self.module,
                    self.dev,
                    va,
                    256,
                    self.slot_cpu(exact_u64(idx)),
                );
                b
            })
            .collect()
    }

    pub(super) fn record_draw_and_submit(&self, tables: &[(u32, u64)], live_guest_mem: bool) {
        if let Some(rs_obj) = self.rs {
            let rs_p = make_proxy(ComInterfaceId::D3D12RootSignature, rs_obj.handle);
            ok_slot(&self.module, self.cmd, 34, &[ptr_u64(&raw const rs_p)]);
        }
        ok_slot(
            &self.module,
            self.cmd,
            50,
            &[1, ptr_u64(&raw const self.rtv_cpu), 1, 0],
        );
        ok_slot(&self.module, self.cmd, 20, &[4]);
        for &(param_idx, gpu_handle) in tables {
            ok_slot(
                &self.module,
                self.cmd,
                36,
                &[u64::from(param_idx), gpu_handle],
            );
        }
        ok_slot(&self.module, self.cmd, 12, &[3, 1, 0, 0]);
        ok_slot(&self.module, self.cmd, 9, &[]);
        self.submit_cmd(live_guest_mem);
    }

    pub(super) fn submit_cmd(&self, live_guest_mem: bool) {
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, self.cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        let ctx = ComInvokeContext {
            has_host_allocator: live_guest_mem,
            ..ComInvokeContext::default()
        };
        let ComInvokeOutcome::Completed(outcome) = self.module.invoke_com_with_context(
            self.queue.iface_id,
            self.queue.handle,
            10,
            &[1, ptr_u64(lists.as_ptr())],
            ctx,
        ) else {
            panic!("unexpected host callback on ExecuteCommandLists");
        };
        assert_eq!(outcome.return_value, HRESULT_S_OK);
    }

    pub(super) fn gpu_buffer(&self, res_handle: u64) -> Option<BufferHandle> {
        let Ok(tables) = self.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        tables.resources.get(&res_handle).and_then(|r| r.gpu_buffer)
    }

    pub(super) fn gpu_image(&self, res_handle: u64) -> Option<ImageHandle> {
        let Ok(tables) = self.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        tables.resources.get(&res_handle).and_then(|r| r.gpu_image)
    }

    pub(super) fn release(self) {
        for obj in self.owned {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.release_com(self.dev.iface_id, self.dev.handle);
    }
}

fn create_exec_pipeline(
    module: &D3D12XModule,
    dev: CreatedComObject,
    rs: Option<CreatedComObject>,
) -> (
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
) {
    let root_sig_proxy = rs.map(|r| make_proxy(ComInterfaceId::D3D12RootSignature, r.handle));
    let rs_ptr = root_sig_proxy
        .as_ref()
        .map_or(0, |p| ptr_u64(&raw const *p));
    let vs = make_dummy_dxbc(&[(b"SHEX", b"per_param_scan_vs")]);
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = 28;
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        root_signature_ptr: rs_ptr,
        vs: bytecode_ref(&vs),
        num_render_targets: 1,
        rtv_formats,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    let pso = create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    (pso, queue, alloc, cmd)
}

fn create_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    num_descriptors: u32,
    flags: u32,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type,
        num_descriptors,
        flags,
        node_mask: 1,
    };
    let mut out = 0u64;
    let obj = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    );
    let cpu = module
        .invoke_com(obj.iface_id, obj.handle, 9, &[])
        .return_value;
    let gpu = module
        .invoke_com(obj.iface_id, obj.handle, 10, &[])
        .return_value;
    (obj, cpu, gpu)
}

pub(super) fn exact_u64(value: usize) -> u64 {
    let Ok(converted) = u64::try_from(value) else {
        panic!("slot index overflow");
    };
    converted
}

pub(super) fn table_param(range_type: u32, num_descriptors: u32) -> RootParameterModel {
    RootParameterModel {
        shader_visibility: 0,
        kind: RootParameterKind::DescriptorTable(vec![DescriptorRangeModel {
            range_type,
            num_descriptors,
            base_shader_register: 0,
            register_space: 0,
            flags: 0,
            offset_in_descriptors_from_table_start: u32::MAX,
        }]),
    }
}

fn four_param_root_params() -> Vec<RootParameterModel> {
    vec![
        table_param(2, u32::MAX),
        table_param(2, u32::MAX),
        table_param(2, u32::MAX),
        table_param(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 2),
    ]
}

pub(super) fn create_root_sig(
    module: &D3D12XModule,
    dev: CreatedComObject,
    parameters: Vec<RootParameterModel>,
) -> CreatedComObject {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters,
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
            exact_u64(blob.len()),
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

pub(super) fn buf_desc(size: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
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
    }
}

pub(super) fn write_cbv(
    module: &D3D12XModule,
    dev: CreatedComObject,
    gpu_va: u64,
    size: u32,
    cpu_slot: u64,
) {
    let desc = D3D12ConstantBufferViewDesc {
        buffer_location: gpu_va,
        size_in_bytes: size,
        pad0: 0,
    };
    ok_slot(module, dev, 17, &[ptr_u64(&raw const desc), cpu_slot]);
}
