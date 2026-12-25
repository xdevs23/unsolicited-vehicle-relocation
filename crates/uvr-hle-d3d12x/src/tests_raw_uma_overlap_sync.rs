// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::DrainReceiver;
use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferCopyOp, GraphicsBackendConsumer, PipelineResolverFactoryConsumer, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
    PhysicalPageStore, PhysicalPageStoreConsumer,
};

use super::{descriptor_buffer_bindings, reset_and_record_draw, submit_cmd};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::tests::mock_gfx::{MockGpuHandle, MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_live_uma_fixture::UniformPageStore;
use crate::tests_raw_uma_bound_fixture::write_placed_buffer_uav_live;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};
use crate::uma_upload_pipeline::tests::CapsOverrideBackend;

const HEAP_VA: u64 = 0x0000_2F00_0000_0000;
const MIB: u64 = 1024 * 1024;

fn begin_draw(module: &D3D12XModule, cmd: CreatedComObject, rtv_cpu: u64) {
    ok_slot(module, cmd, 50, &[1, ptr_u64(&raw const rtv_cpu), 1, 0]);
    ok_slot(module, cmd, 20, &[4]);
}

struct CappedHarness {
    module: D3D12XModule,
    mock: MockGpuHandle,
    submit_rx: DrainReceiver<(uvr_gfx_core::QueueRole, Vec<RecordedGpuOp>)>,
    dev: CreatedComObject,
    rt: CreatedComObject,
    rtv_heap: CreatedComObject,
    rtv_cpu: u64,
    pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
}

impl CappedHarness {
    fn new(shader_tag: &[u8], max_buffer_size: u64) -> Self {
        clear_com_vtables();
        let mock = MockGpuHandle::new();
        let inner_backend = Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        });
        let max_u32 = u32::try_from(max_buffer_size).unwrap_or(u32::MAX);
        let (capped, _, submit_rx) = CapsOverrideBackend::new(inner_backend, max_u32);
        let capped = capped.with_max_buffer_size(max_buffer_size);
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(capped));
        module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
        let dev = create_device_with_iid(&module, crate::guids::IID_ID3D12DEVICE);
        let rt = committed_resource(
            &module,
            dev,
            D3D12_HEAP_TYPE_DEFAULT,
            &tex2d_desc(32, 32, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        );
        let mut out = 0u64;
        let rtv_desc = D3D12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 1,
        };
        let rtv_heap = create_com_obj(
            &module,
            dev,
            14,
            &[ptr_u64(&raw const rtv_desc), 0, ptr_u64(&raw mut out)],
        );
        let rtv_cpu = module
            .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
            .return_value;
        let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
        ok_slot(
            &module,
            dev,
            20,
            &[ptr_u64(&raw const rt_proxy), 0, rtv_cpu],
        );
        let vs = make_dummy_dxbc(&[(b"SHEX", shader_tag)]);
        let pso_desc = D3D12GraphicsPipelineStateDescRaw {
            vs: bytecode_ref(&vs),
            primitive_topology_type: 3,
            num_render_targets: 1,
            ..D3D12GraphicsPipelineStateDescRaw::default()
        };
        let pso = create_com_obj(
            &module,
            dev,
            10,
            &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
        );
        let q_desc = D3D12CommandQueueDesc::default();
        let queue = create_com_obj(
            &module,
            dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
        );
        let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
        let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
        let cmd = create_com_obj(
            &module,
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
        Self {
            module,
            mock,
            submit_rx,
            dev,
            rt,
            rtv_heap,
            rtv_cpu,
            pso,
            queue,
            alloc,
            cmd,
        }
    }

    fn reset_and_record(&self, record: impl FnOnce()) {
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, self.alloc.handle);
        let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, self.pso.handle);
        ok_slot(
            &self.module,
            self.cmd,
            10,
            &[ptr_u64(&raw const alloc_p), ptr_u64(&raw const pso_p)],
        );
        begin_draw(&self.module, self.cmd, self.rtv_cpu);
        record();
        ok_slot(&self.module, self.cmd, 12, &[3, 1, 0, 0]);
        ok_slot(&self.module, self.cmd, 9, &[]);
    }

    fn submit(&self) -> MockGpuState {
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, self.cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        ok_live(&self.module, self.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
        self.mock.snapshot()
    }

    fn release(mut self) {
        assert!(self.submit_rx.drain(drop) > 0);
        for obj in [
            self.cmd,
            self.alloc,
            self.queue,
            self.pso,
            self.rtv_heap,
            self.rt,
            self.dev,
        ] {
            self.module.release_com(obj.iface_id, obj.handle);
        }
    }
}

#[test]
fn partial_overlap_s1_to_s5_union_merges_and_retires_old_span() {
    let h = DrawHarness::new(b"union_merge_s1_s5_vs");
    let store = Arc::new(UniformPageStore::new(
        0x41,
        &[(HEAP_VA, HEAP_VA + 256 * MIB)],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);
    let Ok(heap_mem) = GuestBuffer::new_zeroed(256) else {
        panic!("descriptor heap memory must allocate");
    };
    let (heap, cpu_base, gpu_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    let s4_va = HEAP_VA + 13 * MIB + 32 * 1024;
    write_placed_buffer_uav_live(&h.module, h.dev, s4_va, BUFFER_SYNC_PAGE_SIZE, cpu_base);

    begin_draw(&h.module, h.cmd, h.rtv_cpu);
    ok_slot(&h.module, h.cmd, 46, &[1, HEAP_VA]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let s1 = submit_cmd(&h);
    assert_eq!(s1.created_buffers, 1);
    let buf1 = descriptor_buffer_bindings(&s1)[0].1;

    reset_and_record_draw(&h, || {
        ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA + 13 * MIB]);
    });
    let s2 = submit_cmd(&h);
    assert_eq!(s2.created_buffers, 2);
    assert_eq!(s2.destroyed_buffers, 1);
    let buf2 = descriptor_buffer_bindings(&s2)[0].1;
    assert_ne!(buf2, buf1);
    assert_eq!(descriptor_buffer_bindings(&s2)[0].2, 13 * MIB);

    reset_and_record_draw(&h, || {
        ok_slot(&h.module, h.cmd, 46, &[1, HEAP_VA + 12 * MIB]);
    });
    let s3 = submit_cmd(&h);
    assert_eq!(s3.created_buffers, 2);
    assert_eq!(descriptor_buffer_bindings(&s3)[0].1, buf2);

    reset_and_record_draw(&h, || {
        ok_slot(&h.module, h.cmd, 36, &[0, gpu_base]);
    });
    let s4 = submit_cmd(&h);
    assert_eq!(s4.created_buffers, 2);
    assert_eq!(descriptor_buffer_bindings(&s4)[0].1, buf2);

    reset_and_record_draw(&h, || {
        ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA + 13 * MIB]);
    });
    let s5 = submit_cmd(&h);
    assert_eq!(s5.created_buffers, 2);
    assert_eq!(descriptor_buffer_bindings(&s5)[0].1, buf2);

    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
}

#[test]
fn partial_overlap_s1_to_s5_with_capped_max_buffer_size_syncs_newer_writes() {
    let h = CappedHarness::new(b"capped_overlap_s1_s5_vs", 20 * MIB);
    let store = Arc::new(UniformPageStore::new(
        0x42,
        &[(HEAP_VA, HEAP_VA + 256 * MIB)],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);
    let Ok(heap_mem) = GuestBuffer::new_zeroed(256) else {
        panic!("descriptor heap memory must allocate");
    };
    let (heap, cpu_base, gpu_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    let s4_va = HEAP_VA + 13 * MIB + 32 * 1024;
    write_placed_buffer_uav_live(&h.module, h.dev, s4_va, BUFFER_SYNC_PAGE_SIZE, cpu_base);

    begin_draw(&h.module, h.cmd, h.rtv_cpu);
    ok_slot(&h.module, h.cmd, 46, &[1, HEAP_VA]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let s1 = h.submit();
    assert_eq!(s1.created_buffers, 1);
    let buf1 = descriptor_buffer_bindings(&s1)[0].1;

    h.reset_and_record(|| {
        ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA + 13 * MIB]);
    });
    let s2 = h.submit();
    assert_eq!(s2.created_buffers, 2);
    assert_eq!(s2.destroyed_buffers, 0);
    let buf2 = descriptor_buffer_bindings(&s2)[0].1;
    assert_ne!(buf2, buf1);

    h.reset_and_record(|| {
        ok_slot(&h.module, h.cmd, 46, &[1, HEAP_VA + 12 * MIB]);
    });
    let s3 = h.submit();
    assert_eq!(descriptor_buffer_bindings(&s3)[0].1, buf1);

    h.reset_and_record(|| {
        ok_slot(&h.module, h.cmd, 36, &[0, gpu_base]);
    });
    let s4 = h.submit();
    assert_eq!(descriptor_buffer_bindings(&s4)[0].1, buf1);
    let ops_before_s5 = s4.submitted_ops.len();

    h.reset_and_record(|| {
        ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA + 13 * MIB]);
    });
    let s5 = h.submit();
    assert_eq!(descriptor_buffer_bindings(&s5)[0].1, buf2);
    let s5_ops = &s5.submitted_ops[ops_before_s5..];
    let s4_off_in_buf2 = 32 * 1024;
    let copy_pos = s5_ops.iter().position(|op| {
        matches!(
            op,
            RecordedGpuOp::CopyBuffer(BufferCopyOp {
                src,
                dst,
                dst_offset,
                size,
                ..
            }) if *src == buf1
                && *dst == buf2
                && *dst_offset <= s4_off_in_buf2
                && dst_offset.saturating_add(*size) >= s4_off_in_buf2 + BUFFER_SYNC_PAGE_SIZE
        )
    });
    let draw_pos = s5_ops
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::Draw(_)));
    assert!(
        copy_pos.is_some() && draw_pos.is_some() && copy_pos < draw_pos,
        "S5 must sync buf1 -> buf2 covering S4 write before Draw: ops={s5_ops:?}"
    );
    let ops_before_s6 = s5.submitted_ops.len();

    h.reset_and_record(|| {
        ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA + 13 * MIB]);
    });
    let s6 = h.submit();
    let s6_has_copy = s6.submitted_ops[ops_before_s6..]
        .iter()
        .any(|op| matches!(op, RecordedGpuOp::CopyBuffer(_)));
    assert!(!s6_has_copy, "S6 must not re-copy already synced overlap");

    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
}

#[test]
fn failed_submit_then_unmap_prunes_pending_span_copies_for_subsequent_submits() {
    let h = DrawHarness::new(b"failed_s2_unmap_s3_s6_vs");
    let store = Arc::new(UniformPageStore::new(
        0x61,
        &[
            (HEAP_VA, HEAP_VA + 16 * MIB),
            (HEAP_VA + 32 * MIB, HEAP_VA + 33 * MIB),
        ],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);
    let Ok(heap_mem) = GuestBuffer::new_zeroed(256) else {
        panic!("descriptor heap memory must allocate");
    };
    let (heap, cpu_base, gpu_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    write_placed_buffer_uav_live(&h.module, h.dev, HEAP_VA, BUFFER_SYNC_PAGE_SIZE, cpu_base);

    begin_draw(&h.module, h.cmd, h.rtv_cpu);
    ok_slot(&h.module, h.cmd, 36, &[0, gpu_base]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let s1 = submit_cmd(&h);
    assert_eq!(s1.created_buffers, 1);

    reset_and_record_draw(&h, || {
        ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA]);
    });
    h.mock.set_fail_next_submit(true);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    let s2_out = h.module.invoke_com_with_context(
        h.queue.iface_id,
        h.queue.handle,
        10,
        &[1, ptr_u64(lists.as_ptr())],
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: None,
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(s2_res) = s2_out else {
        panic!("unexpected callback on failing S2");
    };
    assert_ne!(s2_res.return_value, crate::error::HRESULT_S_OK);
    let after_s2 = h.mock.snapshot();
    assert_eq!(after_s2.created_buffers, 2);
    assert_eq!(after_s2.destroyed_buffers, 0);

    let unmap_pages = u32::try_from(16 * MIB / 65_536).unwrap_or(0);
    let unmap = [D3D12PageMappingRangeRaw {
        range_type: 2,
        pool_page_start: 0,
        page_count: unmap_pages,
    }];
    let batches = [D3D12PageMappingBatchRaw {
        destination: HEAP_VA,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(unmap.as_ptr()),
    }];
    let unmap_out = h.module.invoke_com(
        h.queue.iface_id,
        h.queue.handle,
        31,
        &[1, ptr_u64(batches.as_ptr()), 0x0000_7000_0000_0000, 4],
    );
    assert_eq!(unmap_out.status, ApiStatus::Ok);
    let after_unmap = h.mock.snapshot();
    assert_eq!(
        after_unmap.destroyed_buffers, 2,
        "unmapping dst must destroy dst AND orphaned retired src"
    );

    for step in 3..=6u64 {
        reset_and_record_draw(&h, || {
            ok_slot(&h.module, h.cmd, 42, &[1, HEAP_VA + 32 * MIB]);
        });
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
        let snap = h.mock.snapshot();
        assert!(
            snap.submitted_ops
                .iter()
                .all(|op| !matches!(op, RecordedGpuOp::CopyBuffer(_))),
            "submit {step} must not emit stale pruned CopyBuffer"
        );
    }

    h.module.release_com(heap.iface_id, heap.handle);
    let mock = h.mock.clone();
    h.release();
    let end = mock.snapshot();
    assert_eq!(end.created_buffers, end.destroyed_buffers);
}
