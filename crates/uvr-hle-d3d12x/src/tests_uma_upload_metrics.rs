// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, DxMetricKind, TelemetryConsumer, UmaUploadSource};

use crate::abi::D3D12VertexBufferView;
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

    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
}
