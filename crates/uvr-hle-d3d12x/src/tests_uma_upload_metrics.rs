// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{BufferHandle, DeviceOpenRequest, GraphicsBackend};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ComDispatcher, DxMetricKind, SubmitDetail, SubmitStage, SubmitSubStage, TelemetryConsumer,
    UmaSyncCounter, UmaUploadSource,
};

use super::{FlushAttribution, HeapSpanUploadBytes};
use crate::D3D12XModule;
use crate::abi::D3D12VertexBufferView;
use crate::queue_submit::flush_prepared_buffers;
use crate::tests::mock_gfx::{MockGpuHandle, MockGpuState, MockGraphicsBackend};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_pso_metrics::fixtures::RecordingTelemetrySink;
use crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer;
use crate::tests_resource_heap_sync::write_cbv_live;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};

const MISALIGNED: u64 = 0x50;

#[test]
fn submit_reports_bytes_per_source_that_add_up_to_the_total() {
    let h = DrawHarness::new(b"uma_source_metrics_vs");
    let sink = Arc::new(RecordingTelemetrySink::new(true));
    h.module.attach_telemetry(Arc::clone(&sink) as _);
    let heap_mem = GuestBuffer::new_zeroed(4 * 32)
        .unwrap_or_else(|err| panic!("descriptor heap alloc failed: {err}"));
    let (heap, first_slot, table_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    let memory = PageAlignedGuestBuffer::new(32);
    write_cbv_live(
        &h.module,
        h.dev,
        memory.va() + 4096 + MISALIGNED,
        512,
        first_slot,
    );
    let vbv = D3D12VertexBufferView {
        buffer_location: memory.va(),
        size_in_bytes: 4096,
        stride_in_bytes: 16,
    };
    let rtv = [1, ptr_u64(&raw const h.rtv_cpu), 1, 0];
    ok_slot(&h.module, h.cmd, 50, &rtv);
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 36, &[0, table_base]);
    ok_slot(
        &h.module,
        h.cmd,
        42,
        &[5, memory.va() + 8 * 4096 + MISALIGNED],
    );
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let bytes_from = |source| sink.count_metric(DxMetricKind::UmaSourceBytes(source));
    assert_eq!(bytes_from(UmaUploadSource::HeapSpans), 4096);
    assert_eq!(bytes_from(UmaUploadSource::RawStaging), 512);
    assert!(bytes_from(UmaUploadSource::RootViews) >= 64 * 1024);
    let total: u64 = [
        UmaUploadSource::RawStaging,
        UmaUploadSource::HeapSpans,
        UmaUploadSource::Buffers,
        UmaUploadSource::Images,
        UmaUploadSource::RootViews,
        UmaUploadSource::LookupTables,
    ]
    .into_iter()
    .map(bytes_from)
    .sum();
    assert_eq!(total, sink.count_metric(DxMetricKind::UmaUploadBytes));
    assert!(
        sink.dx_metrics()
            .iter()
            .any(|(kind, _)| *kind == DxMetricKind::PageDirtyTrackerActive)
    );
    let synced = |counter| sink.count_metric(DxMetricKind::UmaSync(counter));
    assert_eq!(synced(UmaSyncCounter::HeapSpanBytesNoDigest), 4096);
    assert_eq!(synced(UmaSyncCounter::HeapSpanBytesContentChanged), 0);
    for stage in [
        SubmitStage::Materialize,
        SubmitStage::DirtyPlan,
        SubmitStage::ReadHash,
        SubmitStage::Upload,
        SubmitStage::Translate,
        SubmitStage::GpuSubmit,
        SubmitStage::Commit,
    ] {
        let recorded = sink.count_metric(DxMetricKind::SubmitStageMicros(stage));
        assert!(recorded > 0, "{stage:?}");
    }
    let detail = |detail| sink.count_metric(DxMetricKind::SubmitDetail(detail));
    for sub_stage in [
        SubmitSubStage::MaterializeScanOps,
        SubmitSubStage::MaterializeProbePlan,
        SubmitSubStage::MaterializeAllocBuffers,
    ] {
        let recorded = detail(SubmitDetail::SubStageMicros(sub_stage));
        assert!(recorded > 0, "{sub_stage:?}");
    }
    assert_eq!(detail(SubmitDetail::RawSpansCreated), 1);
    assert!(detail(SubmitDetail::RawSpansResidentBytes) >= 4096);
    assert_eq!(detail(SubmitDetail::UploadedPages), 1);

    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
    let last_resident = sink
        .dx_metrics()
        .into_iter()
        .rev()
        .find_map(|(kind, value)| {
            (kind == DxMetricKind::SubmitDetail(SubmitDetail::RawSpansResidentBytes))
                .then_some(value)
        });
    assert_eq!(last_resident, Some(0));
}

#[test]
fn heap_span_reason_bytes_equal_uploaded_heap_spans_on_success_drop_and_failure() {
    let make_buf = |raw: u64| {
        let Some(nz) = NonZeroU64::new(raw) else {
            panic!("non-zero buffer handle required");
        };
        BufferHandle::new(nz)
    };
    let mut state = MockGpuState::new();
    state.fail_next_upload_count = 1;
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::with_state(state),
    };
    let Ok(gpu_dev) = backend.open_device(&DeviceOpenRequest {
        enable_presentation: false,
        preferred_device_uuid: None,
        run_pipeline_cache_probe: false,
    }) else {
        panic!("mock open_device failed");
    };
    let module = D3D12XModule::new();
    let sink = Arc::new(RecordingTelemetrySink::new(true));
    module.attach_telemetry(Arc::clone(&sink) as _);

    let failed_job = (
        Arc::clone(&gpu_dev),
        make_buf(1),
        0u64,
        vec![0x11u8; 4096],
        FlushAttribution::HeapSpan(HeapSpanUploadBytes {
            no_digest: 4096,
            content_changed: 0,
        }),
    );
    let succeeded_job = (
        Arc::clone(&gpu_dev),
        make_buf(2),
        0u64,
        vec![0x22u8; 8192],
        FlushAttribution::HeapSpan(HeapSpanUploadBytes {
            no_digest: 4096,
            content_changed: 4096,
        }),
    );
    let dropped_job = (
        Arc::clone(&gpu_dev),
        make_buf(3),
        0u64,
        vec![0x33u8; 4096],
        FlushAttribution::HeapSpan(HeapSpanUploadBytes {
            no_digest: 0,
            content_changed: 4096,
        }),
    );
    drop(dropped_job);

    assert!(flush_prepared_buffers(&module.inner, vec![failed_job, succeeded_job]).is_err());

    let heap_spans = sink.count_metric(DxMetricKind::UmaSourceBytes(UmaUploadSource::HeapSpans));
    let no_digest = sink.count_metric(DxMetricKind::UmaSync(UmaSyncCounter::HeapSpanBytesNoDigest));
    let changed = sink.count_metric(DxMetricKind::UmaSync(
        UmaSyncCounter::HeapSpanBytesContentChanged,
    ));
    assert_eq!(heap_spans, 8192);
    assert_eq!(no_digest, 4096);
    assert_eq!(changed, 4096);
    assert_eq!(no_digest + changed, heap_spans);
    module.shutdown();
}
