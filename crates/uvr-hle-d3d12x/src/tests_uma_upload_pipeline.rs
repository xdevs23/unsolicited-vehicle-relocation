// SPDX-License-Identifier: MIT

#[path = "tests_uma_upload_pipeline_dev.rs"]
mod dev;

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use uvr_actor::DrainReceiver;
use uvr_bridge_abi::clear_com_vtables;
use uvr_gfx_core::{
    BufferHandle, DeviceOpenRequest, GraphicsBackend, GraphicsBackendConsumer, GraphicsDevice,
    QueueRole, RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

pub(crate) use self::dev::CapsOverrideBackend;
use self::dev::PRESSURE_ELEVATED;
use crate::D3D12XModule;
use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12CommandQueueDesc, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::buffer_page_sync::{
    BufferFlushCandidate, BufferPageRun, BufferRunData, SourceFlushSnapshot,
};
use crate::error::D3D12XError;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_submit_prepare::PreparedExecution;
use crate::queue_submit_stages::{SubmitRequest, prepare_execution_submission};
use crate::raw_uma_heap_buffers::UncoveredHeapStaging;
use crate::resource_materialize::materialize_recorded_ops_resources;
use crate::state::D3D12XInner;
use crate::state::RecordedCmdOp;
use crate::submit_profile::SubmitProfile;
use crate::tables_msg::SubmitTranslateInput;
use crate::tests::mock_gfx::{MockGpuHandle, MockGpuState, MockGraphicsBackend, TicketWaitMode};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::{create_com_obj, create_device_with_iid, ptr_u64};
use crate::tests_live_uma_fixture::with_readability;
use crate::uma_image_chunks::preupload_overflow_uma_image_chunks;
use crate::uma_mirror::UmaStagingSnapshot;
use crate::uma_upload_pipeline::prepare_uma_and_flushes;

struct PipelineFixture {
    module: D3D12XModule,
    mock: MockGpuHandle,
    backend: Arc<CapsOverrideBackend>,
    pressure_code: Arc<AtomicU8>,
    submit_rx: DrainReceiver<(QueueRole, Vec<RecordedGpuOp>)>,
    dev: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

impl PipelineFixture {
    fn new(deferred: bool) -> Self {
        clear_com_vtables();
        let mut mock_init = MockGpuState::new();
        if deferred {
            mock_init.ticket_wait_mode = TicketWaitMode::Deferred;
        }
        let mock = MockGpuHandle::with_state(mock_init);
        let raw_backend = Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        });
        let (override_backend, pressure_code, submit_rx) =
            CapsOverrideBackend::new(raw_backend, 4096);
        let backend = Arc::new(override_backend);
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::clone(&backend) as Arc<dyn GraphicsBackend>);
        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
        Self {
            module,
            mock,
            backend,
            pressure_code,
            submit_rx,
            dev,
            owned: Vec::new(),
        }
    }

    fn create_linear_texture(&mut self, format: u32, flags: u32, fill: u8) -> u64 {
        let desc = D3D12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            pad0: 0,
            alignment: 65_536,
            width: 64,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags,
            pad1: 0,
        };
        let res = committed_resource(&self.module, self.dev, 0, &desc);
        let payload = vec![fill; 4096];
        ok_slot(
            &self.module,
            res,
            12,
            &[0, 0, ptr_u64(payload.as_ptr()), 256, 4096],
        );
        self.owned.push(res);
        res.handle
    }

    fn copy_ops_for(&mut self, src_handles: &[u64]) -> Arc<[RecordedCmdOp]> {
        let dst = self.create_linear_texture(28, 0, 0);
        let ops: Vec<RecordedCmdOp> = src_handles
            .iter()
            .map(|&src| RecordedCmdOp::CopyImage {
                src_image: src,
                src_mip: 0,
                src_layer: 0,
                src_offset: [0, 0, 0],
                dst_image: dst,
                dst_mip: 0,
                dst_layer: 0,
                dst_offset: [0, 0, 0],
                extent: [64, 16, 1],
            })
            .collect();
        Arc::from(ops)
    }

    fn real_snapshot_for(&mut self, src_handles: &[u64]) -> UmaStagingSnapshot {
        let ops = self.copy_ops_for(src_handles);
        let (inner, dev) = (&self.module.inner, self.dev.handle);
        let Ok(uncovered) = with_readability(None, |map| {
            materialize_recorded_ops_resources(inner, dev, Arc::clone(&ops), false, map)
        }) else {
            panic!("materialize_recorded_ops_resources must succeed");
        };
        let Ok(snap_out) = inner
            .tables
            .snapshot_submit_prep(dev, ops, false, uncovered, None)
        else {
            panic!("snapshot_submit_prep must succeed");
        };
        let Some(uma_snap) = snap_out.uma_snapshot else {
            panic!("expected non-empty UmaStagingSnapshot");
        };
        uma_snap
    }

    fn create_queue(&mut self) -> CreatedComObject {
        let q_desc = D3D12CommandQueueDesc::default();
        let mut out = 0u64;
        let queue = create_com_obj(
            &self.module,
            self.dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
        );
        self.owned.push(queue);
        queue
    }

    fn drain_submits(&mut self) -> Vec<(QueueRole, Vec<RecordedGpuOp>)> {
        let mut out = Vec::new();
        let drained = self.submit_rx.drain(|entry| out.push(entry));
        assert_eq!(drained, out.len());
        out
    }

    fn run_overflow_preupload(
        &mut self,
        fills: &[u8],
    ) -> crate::uma_upload_pipeline::UmaImagePreuploadResult {
        let handles: Vec<u64> = fills
            .iter()
            .map(|&fill| self.create_linear_texture(28, 0, fill))
            .collect();
        let mut snap = self.real_snapshot_for(&handles);
        preupload(&self.module.inner, self.dev.handle, &mut snap)
            .unwrap_or_else(|err| panic!("overflow preupload must succeed: {err:?}"))
    }

    fn shutdown(mut self) {
        for obj in self.owned.drain(..).rev() {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.release_com(self.dev.iface_id, self.dev.handle);
        self.module.shutdown();
    }
}

fn preupload(
    inner: &D3D12XInner,
    dev_handle: u64,
    snap: &mut UmaStagingSnapshot,
) -> Result<crate::uma_upload_pipeline::UmaImagePreuploadResult, D3D12XError> {
    with_readability(None, |map| {
        preupload_overflow_uma_image_chunks(inner, dev_handle, QueueRole::Graphics, snap, map)
    })
}

fn make_flush_snapshot(
    gpu_device: Arc<dyn GraphicsDevice>,
    buf_handle: BufferHandle,
    buf_data: Vec<u8>,
) -> SourceFlushSnapshot {
    SourceFlushSnapshot {
        candidates: vec![BufferFlushCandidate {
            source_kind: crate::buffer_page_sync::FlushSourceKind::Resource,
            gpu_device,
            gpu_buffer: buf_handle,
            byte_size: 4096,
            dirty_generation: 3,
            remap_seq: 0,
            global_va_write_epoch: 0,
            prev_digests: None,
            armed_runs: None,
            diverged_pages: Vec::new(),
            runs: vec![BufferPageRun {
                start_page: 0,
                end_page: 1,
                upload: true,
                data: BufferRunData::PreRead(buf_data),
            }],
        }],
        dirty_tracker: None,
    }
}

#[test]
fn non_blocking_pipelined_preupload_returns_tickets_reuses_slots_and_destroys_on_teardown() {
    let mut fx = PipelineFixture::new(true);
    let res1 = fx.run_overflow_preupload(&[0x11, 0x22]);
    assert_eq!(res1.digest_commits.len(), 2);
    assert_eq!(res1.tickets.len(), 1);
    assert_eq!(res1.tickets[0].role, QueueRole::Transfer);
    assert_eq!(res1.tickets[0].point.get(), 2);

    let gpu_snap = fx.mock.snapshot();
    assert_eq!(gpu_snap.wait_ticket_calls, 0);
    assert_eq!(gpu_snap.created_buffers, 2);
    assert_eq!(gpu_snap.destroyed_buffers, 0);
    assert_eq!(gpu_snap.uploads.len(), 2);
    let (slot0_buf, slot1_buf) = (gpu_snap.uploads[0].0, gpu_snap.uploads[1].0);
    assert_ne!(slot0_buf, slot1_buf);

    fx.mock.set_completed_point(2);
    let res2 = fx.run_overflow_preupload(&[0x33, 0x44]);
    assert_eq!(res2.digest_commits.len(), 2);
    let gpu_snap2 = fx.mock.snapshot();
    assert_eq!(gpu_snap2.wait_ticket_calls, 0);
    assert_eq!(gpu_snap2.created_buffers, 2);
    assert_eq!(gpu_snap2.destroyed_buffers, 0);
    assert_eq!(gpu_snap2.uploads[2].0, slot0_buf);
    assert_eq!(gpu_snap2.uploads[3].0, slot1_buf);

    let mock = fx.mock.clone();
    fx.shutdown();
    let final_snap = mock.snapshot();
    assert_eq!(final_snap.destroyed_buffers, 2);
    assert!(final_snap.destroyed_buffer_handles.contains(&slot0_buf));
    assert!(final_snap.destroyed_buffer_handles.contains(&slot1_buf));
}

#[test]
fn reusing_in_flight_staging_slot_waits_for_gpu_ticket_before_overwriting() {
    let mut fx = PipelineFixture::new(true);
    let t1 = fx.create_linear_texture(28, 0, 0x11);
    let t2 = fx.create_linear_texture(28, 0, 0x22);
    let t3 = fx.create_linear_texture(28, 0, 0x33);
    let mut snap = fx.real_snapshot_for(&[t1, t2, t3]);
    let mock = fx.mock.clone();
    let res = std::thread::scope(|scope| {
        let releaser = scope.spawn(move || {
            mock.wait_for_wait_ticket_calls(1);
            let mid = mock.snapshot();
            assert_eq!(mid.uploads.len(), 2);
            mock.set_completed_point(1);
        });
        let res = preupload(&fx.module.inner, fx.dev.handle, &mut snap);
        assert!(releaser.join().is_ok());
        res
    });
    let Ok(res) = res else {
        panic!("three-chunk overflow preupload must succeed");
    };
    assert_eq!(res.digest_commits.len(), 3);
    let gpu_snap = fx.mock.snapshot();
    assert_eq!(gpu_snap.created_buffers, 2);
    assert_eq!(gpu_snap.wait_ticket_calls, 1);
    assert_eq!(gpu_snap.uploads.len(), 3);
    assert_eq!(gpu_snap.uploads[2].0, gpu_snap.uploads[0].0);
    fx.shutdown();
}

#[test]
fn depth_stencil_chunks_route_to_graphics_while_color_chunks_route_to_transfer() {
    let mut fx = PipelineFixture::new(false);
    let color_tex = fx.create_linear_texture(28, 0, 0x41);
    let depth_tex = fx.create_linear_texture(40, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, 0x42);
    let mut snap = fx.real_snapshot_for(&[color_tex, depth_tex]);
    let Ok(res) = preupload(&fx.module.inner, fx.dev.handle, &mut snap) else {
        panic!("mixed color and depth preupload must succeed");
    };
    assert_eq!(res.digest_commits.len(), 2);
    assert_eq!(res.tickets.len(), 2);
    assert!(res.tickets.iter().any(|t| t.role == QueueRole::Transfer));
    assert!(res.tickets.iter().any(|t| t.role == QueueRole::Graphics));

    let submits = fx.drain_submits();
    assert_eq!(submits.len(), 2);
    assert_eq!(submits[0].0, QueueRole::Transfer);
    assert_eq!(submits[1].0, QueueRole::Graphics);
    fx.shutdown();
}

#[test]
fn idle_chunk_staging_slots_persist_within_frame_evict_after_quiet_present_and_under_pressure() {
    let mut fx = PipelineFixture::new(true);
    let queue = fx.create_queue();
    let _res1 = fx.run_overflow_preupload(&[0x10, 0x20]);
    assert_eq!(fx.mock.snapshot().created_buffers, 2);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 0);

    let Ok(_) = prepare_execution_submission(
        &fx.module.inner,
        SubmitRequest {
            queue_handle: queue.handle,
            dev_handle: fx.dev.handle,
            role: QueueRole::Graphics,
            recorded_ops: Arc::from([]),
            live_guest_mem: false,
            pending_async: PendingAsyncPipelines::new(),
        },
        &SubmitProfile::default(),
    ) else {
        panic!("non-overflow submit prepare must succeed");
    };
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 0);

    ok_slot(&fx.module, queue, 32, &[0, 0, 0]);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 0);

    ok_slot(&fx.module, queue, 32, &[0, 0, 0]);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 2);

    fx.pressure_code.store(PRESSURE_ELEVATED, Ordering::Release);
    let _res2 = fx.run_overflow_preupload(&[0x30, 0x40]);
    assert_eq!(fx.mock.snapshot().created_buffers, 4);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 4);
    fx.shutdown();
}

#[test]
fn chunk_staging_slots_survive_multi_present_frame_until_all_direct_queues_go_quiet() {
    let mut fx = PipelineFixture::new(false);
    let q1 = fx.create_queue();
    let q2 = fx.create_queue();
    let _res1 = fx.run_overflow_preupload(&[0x10, 0x20]);
    assert_eq!(fx.mock.snapshot().created_buffers, 2);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 0);

    ok_slot(&fx.module, q1, 32, &[0, 0, 0]);
    ok_slot(&fx.module, q2, 32, &[0, 0, 0]);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 0);

    let _res2 = fx.run_overflow_preupload(&[0x30, 0x40]);
    assert_eq!(fx.mock.snapshot().created_buffers, 2);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 0);

    ok_slot(&fx.module, q1, 32, &[0, 0, 0]);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 0);
    ok_slot(&fx.module, q2, 32, &[0, 0, 0]);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 0);
    ok_slot(&fx.module, q1, 32, &[0, 0, 0]);
    assert_eq!(fx.mock.snapshot().destroyed_buffers, 2);
    fx.shutdown();
}

#[test]
fn concurrent_preupload_and_resolve_source_flushes_preserves_outputs_without_dead_barrier() {
    let mut fx = PipelineFixture::new(false);
    let t1 = fx.create_linear_texture(28, 0, 0xA1);
    let t2 = fx.create_linear_texture(28, 0, 0xB2);
    let t3 = fx.create_linear_texture(28, 0, 0xC3);
    let uma_snap = fx.real_snapshot_for(&[t1, t2, t3]);

    let Ok(gpu_dev) = fx.backend.open_device(&DeviceOpenRequest {
        enable_presentation: false,
        preferred_device_uuid: None,
        run_pipeline_cache_probe: false,
    }) else {
        panic!("override device must open");
    };
    let Some(buf_nz) = NonZeroU64::new(77) else {
        panic!("non-zero buffer id");
    };
    let buf_handle = BufferHandle::new(buf_nz);
    let buf_data = vec![0x5Au8; 4096];
    let flush_snap = make_flush_snapshot(gpu_dev, buf_handle, buf_data.clone());

    let Ok((preupload, uma_prep, resolved_flushes)) = with_readability(None, |map| {
        prepare_uma_and_flushes(
            &fx.module.inner,
            fx.dev.handle,
            QueueRole::Graphics,
            Some(uma_snap),
            &flush_snap,
            map,
        )
    }) else {
        panic!("concurrent prepare_uma_and_flushes must succeed");
    };
    assert!(uma_prep.is_none());
    assert_eq!(preupload.digest_commits.len(), 3);
    assert_eq!(preupload.tickets.len(), 1);
    assert_eq!(preupload.tickets[0].role, QueueRole::Transfer);
    assert_eq!(resolved_flushes.flushes.len(), 1);
    assert_eq!(resolved_flushes.flushes[0].1, buf_handle);
    assert_eq!(resolved_flushes.flushes[0].3, buf_data);
    assert_eq!(
        resolved_flushes.digest_commits[0].digest,
        *blake3::hash(&buf_data).as_bytes()
    );

    let queue = fx.create_queue();
    let Ok(snap_out) = fx.module.inner.tables.snapshot_submit_prep(
        fx.dev.handle,
        Arc::from([]),
        false,
        UncoveredHeapStaging::Skip,
        None,
    ) else {
        panic!("empty snapshot_submit_prep must succeed");
    };
    let Ok(prepared): Result<PreparedExecution, _> = fx
        .module
        .inner
        .tables
        .translate_submit_execution(SubmitTranslateInput {
            queue_handle: queue.handle,
            dev_handle: fx.dev.handle,
            role: QueueRole::Graphics,
            recorded_ops: Arc::from([]),
            live_guest_mem: false,
            pending_async: PendingAsyncPipelines::new(),
            desc_cache: snap_out.desc_cache,
            pooled_raw_uma: snap_out.pooled_raw_uma,
            uma_prep,
            new_uma_staging: None,
            resolved_flushes,
            preupload,
            page_store: None,
        })
    else {
        panic!("translate_submit_execution must succeed");
    };
    assert_eq!(prepared.preupload_tickets.len(), 1);
    assert_eq!(
        prepared.submission.map(|s| s.gpu_ops.is_empty()),
        Some(true)
    );
    fx.shutdown();
}
