// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    ExportImageOp, GraphicsBackendConsumer, ImageHandle, ImageUsageFlags, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PixelFormat, RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{D3D12DepthStencilDescRaw, D3D12GraphicsPipelineStateDescRaw};
use crate::srv_decode::{D3D12_SRV_DIMENSION_TEXTURE2D, D3D12UnorderedAccessViewDescRaw};
use crate::tests::mock_gfx::{MockGpuHandle, MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_image_aliasing_and_upgrade::placed_tex;
use crate::tests_resource_heap_sync::create_comp_pso;
use crate::tests_root_uma_and_upgrade::{create_heap, create_queue_alloc_cmd};

pub(crate) const SHARED_VA: u64 = 0x0000_0800_0000_0000;
pub(crate) const R16_UNORM: u32 = 56;
pub(crate) const D16_UNORM_S8: u32 = 118;
pub(crate) const NO_EXPORTS: [(ImageHandle, ImageHandle); 0] = [];

pub(crate) struct AliasScene {
    pub(crate) module: D3D12XModule,
    pub(crate) mock: MockGpuHandle,
    pub(crate) dev: CreatedComObject,
    pub(crate) uav_cpu: u64,
    pub(crate) srv_cpu: u64,
    uav_heap: CreatedComObject,
    uav_table: u64,
    srv_heap: CreatedComObject,
    srv_table: u64,
    dsv_cpu: u64,
    compute_pso: CreatedComObject,
    depth_test_pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn create_depth_equal_pso(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let vs = make_dummy_dxbc(&[(b"SHEX", b"depth_equal_vs")]);
    let desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        dsv_format: D16_UNORM_S8,
        depth_stencil_state: D3D12DepthStencilDescRaw {
            depth_enable: 1,
            depth_write_mask: 0,
            depth_func: 3,
            ..D3D12DepthStencilDescRaw::default()
        },
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

impl AliasScene {
    pub(crate) fn new(resolver: Arc<dyn PipelineResolverFactory>, compute_marker: &[u8]) -> Self {
        Self::with_mock_state(resolver, compute_marker, MockGpuState::new())
    }

    pub(crate) fn with_mock_state(
        resolver: Arc<dyn PipelineResolverFactory>,
        compute_marker: &[u8],
        mock_state: MockGpuState,
    ) -> Self {
        clear_com_vtables();
        let mock = MockGpuHandle::with_state(mock_state);
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        }));
        module.attach_pipeline_resolver_factory(resolver);
        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
        let shader_heap = || {
            create_heap(
                &module,
                dev,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                2,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            )
        };
        let (uav_heap, uav_cpu, uav_table) = shader_heap();
        let (srv_heap, srv_cpu, srv_table) = shader_heap();
        let (dsv_heap, dsv_cpu, _) =
            create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, 0);
        let compute_pso = create_comp_pso(&module, dev, compute_marker);
        let depth_test_pso = create_depth_equal_pso(&module, dev);
        let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, None);
        let owned = vec![
            cmd,
            alloc,
            queue,
            depth_test_pso,
            compute_pso,
            dsv_heap,
            srv_heap,
            uav_heap,
        ];
        Self {
            module,
            mock,
            dev,
            uav_cpu,
            srv_cpu,
            uav_heap,
            uav_table,
            srv_heap,
            srv_table,
            dsv_cpu,
            compute_pso,
            depth_test_pso,
            queue,
            alloc,
            cmd,
            owned,
        }
    }

    pub(crate) fn placed(&self, format: u32, flags: u32) -> CreatedComObject {
        placed_tex(
            &self.module,
            self.dev,
            SHARED_VA,
            &tex2d_desc(64, 32, format, flags),
        )
    }

    pub(crate) fn create_uav(&self, resource: CreatedComObject, format: u32) {
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, resource.handle);
        let desc = D3D12UnorderedAccessViewDescRaw {
            format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            ..D3D12UnorderedAccessViewDescRaw::default()
        };
        let args = [
            ptr_u64(&raw const proxy),
            0,
            ptr_u64(&raw const desc),
            self.uav_cpu,
        ];
        ok_slot(&self.module, self.dev, 19, &args);
    }

    pub(crate) fn create_srv(&self, resource: CreatedComObject) {
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, resource.handle);
        let args = [ptr_u64(&raw const proxy), 0, self.srv_cpu];
        ok_slot(&self.module, self.dev, 18, &args);
    }

    pub(crate) fn create_srv_in_uav_heap_slot(&self, resource: CreatedComObject, slot_index: u64) {
        let inc = u64::from(descriptor_increment_size(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        ));
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, resource.handle);
        let args = [
            ptr_u64(&raw const proxy),
            0,
            self.uav_cpu + slot_index * inc,
        ];
        ok_slot(&self.module, self.dev, 18, &args);
    }

    pub(crate) fn create_dsv(&self, resource: CreatedComObject) {
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, resource.handle);
        let args = [ptr_u64(&raw const proxy), 0, self.dsv_cpu];
        ok_slot(&self.module, self.dev, 21, &args);
    }

    fn set_pipeline(&self, pso: CreatedComObject) {
        let proxy = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
        ok_slot(&self.module, self.cmd, 25, &[ptr_u64(&raw const proxy)]);
    }

    fn record_dispatch_pso(&self, pso: CreatedComObject, heap: CreatedComObject, table: u64) {
        self.set_pipeline(pso);
        let proxy = make_proxy(ComInterfaceId::D3D12DescriptorHeap, heap.handle);
        let heaps = [ptr_u64(&raw const proxy)];
        ok_slot(&self.module, self.cmd, 32, &[1, ptr_u64(heaps.as_ptr())]);
        ok_slot(&self.module, self.cmd, 35, &[0, table]);
        ok_slot(&self.module, self.cmd, 14, &[8, 4, 1]);
    }

    pub(crate) fn add_compute_pso(&mut self, marker: &[u8]) -> CreatedComObject {
        let pso = create_comp_pso(&self.module, self.dev, marker);
        self.owned.push(pso);
        pso
    }

    pub(crate) fn add_graphics_pso(
        &mut self,
        marker: &[u8],
        depth_stencil_state: D3D12DepthStencilDescRaw,
    ) -> CreatedComObject {
        let vs = make_dummy_dxbc(&[(b"SHEX", marker)]);
        let desc = D3D12GraphicsPipelineStateDescRaw {
            vs: bytecode_ref(&vs),
            primitive_topology_type: 3,
            dsv_format: D16_UNORM_S8,
            depth_stencil_state,
            ..D3D12GraphicsPipelineStateDescRaw::default()
        };
        let mut out = 0u64;
        let pso = create_com_obj(
            &self.module,
            self.dev,
            10,
            &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        );
        self.owned.push(pso);
        pso
    }

    pub(crate) fn record_draw_with_pso(&self, pso: CreatedComObject, bind_uav_heap: bool) {
        self.set_pipeline(pso);
        if bind_uav_heap {
            let proxy = make_proxy(ComInterfaceId::D3D12DescriptorHeap, self.uav_heap.handle);
            let heaps = [ptr_u64(&raw const proxy)];
            ok_slot(&self.module, self.cmd, 32, &[1, ptr_u64(heaps.as_ptr())]);
        }
        ok_slot(&self.module, self.cmd, 20, &[4]);
        let args = [0, 0, 0, ptr_u64(&raw const self.dsv_cpu)];
        ok_slot(&self.module, self.cmd, 50, &args);
        ok_slot(&self.module, self.cmd, 12, &[3, 1, 0, 0]);
    }

    pub(crate) fn queue_handle(&self) -> u64 {
        self.queue.handle
    }

    pub(crate) fn cmd_handle(&self) -> u64 {
        self.cmd.handle
    }

    pub(crate) fn close_and_reset_cmd(&self) {
        ok_slot(&self.module, self.cmd, 9, &[]);
    }

    pub(crate) fn reset_cmd(&self) {
        let alloc = make_proxy(ComInterfaceId::D3D12CommandAllocator, self.alloc.handle);
        ok_slot(&self.module, self.cmd, 10, &[ptr_u64(&raw const alloc), 0]);
    }

    pub(crate) fn record_sampling_dispatch_with(&self, pso: CreatedComObject) {
        self.record_dispatch_pso(pso, self.srv_heap, self.srv_table);
    }

    pub(crate) fn record_uav_heap_dispatch_with(&self, pso: CreatedComObject) {
        self.record_dispatch_pso(pso, self.uav_heap, self.uav_table);
    }

    pub(crate) fn record_copy_resource(&self, dst: CreatedComObject, src: CreatedComObject) {
        let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
        let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
        ok_slot(
            &self.module,
            self.cmd,
            17,
            &[ptr_u64(&raw const dst_proxy), ptr_u64(&raw const src_proxy)],
        );
    }

    pub(crate) fn record_storage_dispatch(&self) {
        self.record_dispatch_pso(self.compute_pso, self.uav_heap, self.uav_table);
    }

    pub(crate) fn record_sampling_dispatch(&self) {
        self.record_dispatch_pso(self.compute_pso, self.srv_heap, self.srv_table);
    }

    pub(crate) fn record_depth_equal_draw(&self) {
        self.set_pipeline(self.depth_test_pso);
        ok_slot(&self.module, self.cmd, 20, &[4]);
        let args = [0, 0, 0, ptr_u64(&raw const self.dsv_cpu)];
        ok_slot(&self.module, self.cmd, 50, &args);
        ok_slot(&self.module, self.cmd, 12, &[3, 1, 0, 0]);
    }

    pub(crate) fn record_depth_clear(&self) {
        self.record_depth_stencil_clear(D3D12_CLEAR_FLAG_DEPTH, 0);
    }

    pub(crate) fn record_depth_stencil_clear(&self, flags: u32, stencil: u8) {
        let args = [
            self.dsv_cpu,
            u64::from(flags),
            u64::from(1.0f32.to_bits()),
            u64::from(stencil),
            0,
            0,
        ];
        ok_slot(&self.module, self.cmd, 51, &args);
    }

    pub(crate) fn record_storage_clear(&self, resource: CreatedComObject, value: u32) {
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, resource.handle);
        let values = [value; 4];
        let args = [
            self.uav_table,
            self.uav_cpu,
            ptr_u64(&raw const proxy),
            ptr_u64(values.as_ptr()),
            0,
            0,
        ];
        ok_slot(&self.module, self.cmd, 53, &args);
    }

    pub(crate) fn submit_status_with_live(&self, live_guest_mem: bool) -> u64 {
        ok_slot(&self.module, self.cmd, 9, &[]);
        let proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, self.cmd.handle);
        let lists = [ptr_u64(&raw const proxy)];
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
            panic!("ExecuteCommandLists must complete synchronously");
        };
        let alloc = make_proxy(ComInterfaceId::D3D12CommandAllocator, self.alloc.handle);
        ok_slot(&self.module, self.cmd, 10, &[ptr_u64(&raw const alloc), 0]);
        outcome.return_value
    }

    pub(crate) fn submit_status(&self) -> u64 {
        self.submit_status_with_live(false)
    }

    pub(crate) fn submit(&self) -> Vec<RecordedGpuOp> {
        assert_eq!(self.submit_status(), 0);
        self.mock.take_submitted_ops()
    }

    pub(crate) fn submit_live(&self) -> Vec<RecordedGpuOp> {
        assert_eq!(self.submit_status_with_live(true), 0);
        self.mock.take_submitted_ops()
    }

    pub(crate) fn image_with_format(&self, format: PixelFormat) -> ImageHandle {
        let snap = self.mock.snapshot();
        let mut matching = snap
            .created_image_formats
            .iter()
            .filter(|&&(_, created)| created == format)
            .map(|&(image, _)| image);
        let (Some(image), None) = (matching.next(), matching.next()) else {
            panic!("expected exactly one {format:?} image");
        };
        image
    }

    pub(crate) fn image_usage(&self, image: ImageHandle) -> ImageUsageFlags {
        self.mock
            .snapshot()
            .created_image_usages
            .iter()
            .find(|&&(created, _)| created == image)
            .map_or(ImageUsageFlags::empty(), |&(_, usage)| usage)
    }

    pub(crate) fn release(self, resources: &[CreatedComObject]) {
        for &obj in self.owned.iter().chain(resources).chain([&self.dev]) {
            self.module.release_com(obj.iface_id, obj.handle);
        }
    }
}

pub(crate) fn exports(ops: &[RecordedGpuOp]) -> Vec<(ImageHandle, ImageHandle)> {
    ops.iter()
        .filter_map(|op| match *op {
            RecordedGpuOp::ExportImage(ExportImageOp { src, dst, .. }) => Some((src, dst)),
            _ => None,
        })
        .collect()
}

pub(crate) fn bound_images(ops: &[RecordedGpuOp]) -> Vec<(u32, ImageHandle)> {
    ops.iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(bind) => Some(&bind.writes),
            _ => None,
        })
        .flatten()
        .filter_map(|write| match write.resource {
            uvr_gfx_core::DescriptorResourceRef::Image { image, .. } => Some((write.set, image)),
            _ => None,
        })
        .collect()
}
