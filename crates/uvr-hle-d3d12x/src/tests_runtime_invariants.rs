// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::{AskError, ConsistentCell};
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{BarrierStage, DispatchOp, MemoryBarrierOp, RecordedGpuOp};
use uvr_guest_mem::{GuestBuffer, GuestMemError};
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, DxMetricKind, DxTraceEvent,
    IoMetricKind, MissingApiEvent, MissingApiKind, PhysicalPageStore, PhysicalPageStoreConsumer,
    ShaderCompileActivity, TelemetryConsumer, TelemetrySink,
};

use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12PlacedSubresourceFootprint, D3D12ResourceDesc, D3D12SamplerDesc,
    D3D12SubresourceFootprint, D3D12TextureCopyLocationRaw, DxgiSampleDesc,
};
use crate::error::{
    D3D12XError, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK,
};
use crate::pso_abi::D3D12ComputePipelineStateDescRaw;
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::state::RecordedCmdOp;
use crate::tests::direct::DirectTables;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_srv_views::{DrawHarness, ok_live};
use crate::tests_uma_image_sync_state::{
    create_placed_tex, execute_cmd, guest_buf, placed_tex_desc, release_all, setup_sync_harness,
};
use crate::uma_read::read_live_uma_bytes;

fn invoke_copy_region(
    h: &DrawHarness,
    dst: &D3D12TextureCopyLocationRaw,
    src: &D3D12TextureCopyLocationRaw,
) -> u64 {
    h.module
        .invoke_com(
            h.cmd.iface_id,
            h.cmd.handle,
            16,
            &[ptr_u64(dst), 0, 0, 0, ptr_u64(src), 0],
        )
        .return_value
}

#[test]
fn copy_texture_region_rejects_unaligned_pitch_unknown_type_and_handles_stencil_plane() {
    let h = DrawHarness::new(b"copy_err_vs");
    let ds_desc = tex2d_desc(32, 32, 45, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let ds = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &ds_desc);
    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 4096,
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
    let buf = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc);
    let ds_p = make_proxy(ComInterfaceId::D3D12Resource, ds.handle);
    let buf_p = make_proxy(ComInterfaceId::D3D12Resource, buf.handle);

    let bad_pitch_src = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const buf_p),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset: 0,
            footprint: D3D12SubresourceFootprint {
                format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 33,
            },
            pad0: 0,
        },
    };
    let mut sub_dst = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const ds_p),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint::default(),
    };
    assert_eq!(
        invoke_copy_region(&h, &sub_dst, &bad_pitch_src),
        HRESULT_E_INVALIDARG
    );

    let unknown_type = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const buf_p),
        copy_type: 99,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint::default(),
    };
    assert_eq!(
        invoke_copy_region(&h, &sub_dst, &unknown_type),
        HRESULT_E_INVALIDARG
    );

    sub_dst.placed_footprint.offset = 1;
    assert_eq!(invoke_copy_region(&h, &sub_dst, &sub_dst), HRESULT_S_OK);

    sub_dst.placed_footprint.offset = 2;
    assert_eq!(
        invoke_copy_region(&h, &sub_dst, &sub_dst),
        HRESULT_E_INVALIDARG
    );

    ok_slot(&h.module, h.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let ops = h.mock.snapshot().submitted_ops;
    assert_eq!(ops.len(), 1);
    assert!(matches!(
        ops[0],
        RecordedGpuOp::CopyImage(c) if c.src_mip == 0 && c.src_layer == 0 && c.dst_layer == 0
    ));

    for obj in [buf, ds] {
        h.module.release_com(obj.iface_id, obj.handle);
    }
    h.release();
}

#[test]
fn page_mapping_marks_writable_texture_dirty_and_errors_without_page_store() {
    let hx = setup_sync_harness(true, None);
    let ranges = [D3D12PageMappingRangeRaw {
        range_type: 0,
        pool_page_start: 0,
        page_count: 1,
    }];
    let tex_buf = guest_buf(64 * 1024);
    assert!(tex_buf.write_at(0, &[0x33u8; 64]));
    let batch = [D3D12PageMappingBatchRaw {
        destination: tex_buf.addr() & !0xFFFFu64,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(ranges.as_ptr()),
    }];

    let no_store = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[1, ptr_u64(batch.as_ptr()), 0x0000_7000_0000_0000, 1],
    );
    assert_eq!(no_store.return_value, HRESULT_E_NOTIMPL);
    assert_eq!(no_store.status, ApiStatus::NotImplemented);

    let store = MockPageStore::new();
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);
    let rt_desc = placed_tex_desc(16, 4, 28, 0x100, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = create_placed_tex(&hx.module, hx.dev, tex_buf.addr(), &rt_desc);
    let remap = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[1, ptr_u64(batch.as_ptr()), 0x0000_7000_0000_0000, 1],
    );
    assert_eq!(remap.return_value, HRESULT_S_OK);

    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt_tex.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        18,
        &[ptr_u64(&raw const tex_proxy), 0, hx.srv_host],
    );
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 36, &[0, hx.srv_shader]);
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    let has_upload = hx
        .mock
        .snapshot()
        .submitted_ops
        .iter()
        .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)));
    assert!(has_upload);

    release_all(&hx.module, [rt_tex]);
    release_all(&hx.module, hx.owned);
    drop(tex_buf);
}

#[test]
fn guest_mem_syscall_and_poison_map_to_fault_and_overflow_is_not_swallowed() {
    let syscall_err = D3D12XError::from(GuestMemError::SyscallFailed { errno: 1 });
    assert_eq!(syscall_err.to_api_status(), ApiStatus::Fault);
    assert_eq!(syscall_err.to_hresult(), HRESULT_E_FAIL);
    assert_eq!(
        D3D12XError::ActorStopped(AskError::ActorStopped).to_api_status(),
        ApiStatus::Fault
    );
    assert_eq!(
        D3D12XError::ActorStopped(AskError::ActorStopped).to_hresult(),
        HRESULT_E_FAIL
    );
    assert_eq!(D3D12XError::RuntimeFault.to_api_status(), ApiStatus::Fault);
    assert_eq!(D3D12XError::RuntimeFault.to_hresult(), HRESULT_E_FAIL);

    assert!(matches!(
        read_live_uma_bytes(u64::MAX - 8, 64, None),
        Err(D3D12XError::InvalidArgument)
    ));
    assert!(matches!(
        read_live_uma_bytes(0x0000_7F00_0000_0000, 64, None),
        Ok(None)
    ));

    let Ok(live_buf) = GuestBuffer::new_zeroed(16) else {
        panic!("guest buf failed");
    };
    let h = DrawHarness::new(b"ctx_check_vs");
    let ctx = ComInvokeContext::default();
    let bad_sampler = D3D12SamplerDesc {
        filter: 0x95,
        comparison_func: 99,
        ..D3D12SamplerDesc::default()
    };
    let out = h.module.invoke_com_with_context(
        h.dev.iface_id,
        h.dev.handle,
        22,
        &[ptr_u64(&raw const bad_sampler), live_buf.addr()],
        ctx,
    );
    let ComInvokeOutcome::Completed(done) = out else {
        panic!("expected completed outcome");
    };
    assert_eq!(done.return_value, HRESULT_E_INVALIDARG);
    h.release();
}

struct RecordingMissingApiSink {
    missing_apis: ConsistentCell<Vec<(MissingApiKind, Option<String>)>>,
}

impl RecordingMissingApiSink {
    fn new() -> Self {
        Self {
            missing_apis: ConsistentCell::new(Vec::new()),
        }
    }

    fn snapshot(&self) -> Vec<(MissingApiKind, Option<String>)> {
        (*self.missing_apis.read()).clone()
    }
}

impl TelemetrySink for RecordingMissingApiSink {
    fn metrics_enabled(&self) -> bool {
        true
    }

    fn record_dx_metric(&self, _kind: DxMetricKind, _count: u64) {}

    fn dx_trace_enabled(&self) -> bool {
        false
    }

    fn record_dx_trace(&self, _event: DxTraceEvent<'_>) {}

    fn record_io(&self, _kind: IoMetricKind, _ops: u64, _bytes: u64) {}

    fn record_io_file(&self, _path: &str, _bytes: u64) {}

    fn record_audio_playback(&self, _: uvr_runtime_core::AudioPlaybackTelemetry) {}
    fn record_missing_api(&self, event: MissingApiEvent<'_>) {
        self.missing_apis.modify(|current| {
            let mut next = current.clone();
            next.push((event.kind, event.symbol.map(str::to_owned)));
            (next, ())
        });
    }

    fn set_shader_compile_activity(&self, _token: u64, _activity: Option<ShaderCompileActivity>) {}
}

#[test]
fn cmdlist_barrier_slot_131_lowers_barrier_and_slot_83_traps() {
    let h = DrawHarness::new(b"slot131_vs");
    let sink = Arc::new(RecordingMissingApiSink::new());
    h.module
        .attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);

    let cs_bc = make_dummy_dxbc(&[(b"SHEX", b"slot131_cs")]);
    let cs_desc = D3D12ComputePipelineStateDescRaw {
        cs: bytecode_ref(&cs_bc),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let mut out_slot = 0u64;
    let comp_pso = create_com_obj(
        &h.module,
        h.dev,
        11,
        &[ptr_u64(&raw const cs_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let comp_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, comp_pso.handle);
    ok_slot(&h.module, h.cmd, 25, &[ptr_u64(&raw const comp_proxy)]);
    ok_slot(&h.module, h.cmd, 14, &[2, 1, 1]);

    let barrier_res = h.module.invoke_com(h.cmd.iface_id, h.cmd.handle, 131, &[]);
    assert_eq!(barrier_res.status, ApiStatus::Ok);
    assert_eq!(barrier_res.return_value, HRESULT_S_OK);

    ok_slot(&h.module, h.cmd, 14, &[3, 1, 1]);

    let trap_res = h
        .module
        .invoke_com(h.cmd.iface_id, h.cmd.handle, 83, &[1, 1, 1]);
    assert_eq!(trap_res.status, ApiStatus::Ok);
    assert_eq!(trap_res.return_value, HRESULT_E_NOTIMPL);

    ok_slot(&h.module, h.cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let submitted = h.mock.snapshot().submitted_ops;
    let action_ops: Vec<&RecordedGpuOp> = submitted
        .iter()
        .filter(|op| {
            matches!(
                op,
                RecordedGpuOp::Dispatch(_) | RecordedGpuOp::MemoryBarrier(_)
            )
        })
        .collect();
    assert_eq!(
        action_ops,
        vec![
            &RecordedGpuOp::Dispatch(DispatchOp {
                group_x: 2,
                group_y: 1,
                group_z: 1,
            }),
            &RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
                src_stage: BarrierStage::All,
                dst_stage: BarrierStage::All,
            }),
            &RecordedGpuOp::Dispatch(DispatchOp {
                group_x: 3,
                group_y: 1,
                group_z: 1,
            }),
        ]
    );
    assert_eq!(
        sink.snapshot(),
        vec![(
            MissingApiKind::TrapSlot,
            Some("ID3D12GraphicsCommandList::slot_83".to_owned()),
        )]
    );

    h.module.release_com(comp_pso.iface_id, comp_pso.handle);
    h.release();
    assert_direct_slot_131_recorded_ops(&cs_desc);
}

fn assert_direct_slot_131_recorded_ops(cs_desc: &D3D12ComputePipelineStateDescRaw) {
    let mut dt = DirectTables::new();
    let dt_dev = dt.create_device(None, None);
    let mut dt_out = 0u64;
    let dt_pso = dt.create_com_obj(dt_dev, 11, &[ptr_u64(cs_desc), 0, ptr_u64(&raw mut dt_out)]);
    let dt_alloc = dt.create_com_obj(dt_dev, 9, &[0, 0, ptr_u64(&raw mut dt_out)]);
    let dt_alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, dt_alloc.handle);
    let dt_pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, dt_pso.handle);
    let dt_cmd = dt.create_com_obj(
        dt_dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const dt_alloc_p),
            ptr_u64(&raw const dt_pso_p),
            0,
            ptr_u64(&raw mut dt_out),
        ],
    );
    dt.ok_slot(dt_cmd, 14, &[2, 1, 1]);
    dt.ok_slot(dt_cmd, 131, &[]);
    dt.ok_slot(dt_cmd, 14, &[3, 1, 1]);
    let Some(cmd_state) = dt.tables.command_lists.get(&dt_cmd.handle) else {
        panic!("missing command list");
    };
    assert_eq!(cmd_state.recorded_ops.len(), 3);
    assert!(matches!(
        &cmd_state.recorded_ops[0],
        RecordedCmdOp::Dispatch(state) if (state.group_x, state.group_y, state.group_z) == (2, 1, 1)
    ));
    assert!(matches!(
        &cmd_state.recorded_ops[1],
        RecordedCmdOp::MemoryBarrier {
            src_stage: BarrierStage::All,
            dst_stage: BarrierStage::All,
        }
    ));
    assert!(matches!(
        &cmd_state.recorded_ops[2],
        RecordedCmdOp::Dispatch(state) if (state.group_x, state.group_y, state.group_z) == (3, 1, 1)
    ));
    for obj in [dt_cmd, dt_alloc, dt_pso, dt_dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn cmdlist_slot_129_rejects_closed_command_list_and_unknown_handle() {
    let h = DrawHarness::new(b"slot129_err_vs");
    ok_slot(&h.module, h.cmd, 9, &[]);

    let closed_res = h
        .module
        .invoke_com(h.cmd.iface_id, h.cmd.handle, 129, &[1, 1, 1]);
    assert_eq!(closed_res.status, ApiStatus::Ok);
    assert_eq!(closed_res.return_value, HRESULT_E_INVALIDARG);

    let unknown_res = h
        .module
        .invoke_com(h.cmd.iface_id, 0xDEAD_BEEF, 129, &[1, 1, 1]);
    assert_eq!(unknown_res.status, ApiStatus::Ok);
    assert_eq!(unknown_res.return_value, HRESULT_E_FAIL);

    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    assert_eq!(h.mock.snapshot().submitted_ops, Vec::new());

    h.release();
}
