// SPDX-License-Identifier: MIT

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use rustix::event::{EventfdFlags, eventfd};
use uvr_actor::default_parallelism;
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, DecompressionCodec, DxMetricKind, DxTraceEvent, IoMetricKind,
    IoStreamer, MissingApiEvent, ShaderCompileActivity, StreamPriority, StreamRequest,
    TelemetrySink,
};

use super::{create_factory, mut_ptr_u64, ptr_u64};
use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_SOURCE_MEMORY, DStorageQueueDesc, IID_IDSTORAGE_QUEUE,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::finalize::FinalizePool;
use crate::queue::{QueueState, StagedRequest};
use crate::queue_priority::{PendingJobs, QueuePriority};
use crate::queue_request::QueueAbiKind;
use crate::staged_transfer::{StagedDestination, StagedSource};
use crate::status::{CompletionHub, LateSlot};
use crate::uring_actor::{ActorJob, JobCompletionMeta, JobDestination, JobSource, UringActor};
use crate::uring_ring::{EventFdWaker, derive_ring_entries};

const SUBMITTED_LEAST_URGENT_FIRST: [QueuePriority; 4] = [
    QueuePriority::Low,
    QueuePriority::Normal,
    QueuePriority::High,
    QueuePriority::Realtime,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobEvent {
    BlockerStarted,
    Started(QueuePriority),
    Discarded,
}

struct JobProbe {
    event: JobEvent,
    events: Sender<JobEvent>,
    gate: Option<SyncSender<()>>,
}

impl TelemetrySink for JobProbe {
    fn metrics_enabled(&self) -> bool {
        true
    }

    fn record_dx_metric(&self, _kind: DxMetricKind, _count: u64) {}

    fn dx_trace_enabled(&self) -> bool {
        false
    }

    fn record_dx_trace(&self, _event: DxTraceEvent<'_>) {}

    fn record_io(&self, kind: IoMetricKind, _ops: u64, _bytes: u64) {
        let reports = match kind {
            IoMetricKind::DecompressIn => self.event != JobEvent::Discarded,
            IoMetricKind::InflightDone => self.event == JobEvent::Discarded,
            _ => false,
        };
        if !reports {
            return;
        }
        assert!(self.events.send(self.event).is_ok());
        if let Some(gate) = &self.gate {
            assert!(gate.send(()).is_ok());
        }
    }

    fn record_io_file(&self, _path: &str, _bytes: u64) {}

    fn record_audio_playback(&self, _: uvr_runtime_core::AudioPlaybackTelemetry) {}
    fn record_missing_api(&self, _event: MissingApiEvent<'_>) {}

    fn set_shader_compile_activity(&self, _token: u64, _activity: Option<ShaderCompileActivity>) {}
}

fn next<T>(receiver: &Receiver<T>) -> T {
    match receiver.recv() {
        Ok(value) => value,
        Err(err) => panic!("job pipeline closed early: {err}"),
    }
}

fn empty_zlib_stream() -> Box<[u8]> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    match encoder.write_all(&[]).and_then(|()| encoder.finish()) {
        Ok(bytes) => bytes.into_boxed_slice(),
        Err(err) => panic!("zlib fixture failed: {err}"),
    }
}

fn job(seq: u64, priority: QueuePriority, probe: Option<JobProbe>) -> ActorJob {
    let telemetry: LateSlot<dyn TelemetrySink> = LateSlot::new();
    let discarded = probe
        .as_ref()
        .is_some_and(|probe| probe.event == JobEvent::Discarded);
    if let Some(probe) = probe {
        assert!(telemetry.set(Arc::new(probe)));
    }
    ActorJob {
        source: JobSource::Memory {
            bytes: empty_zlib_stream(),
        },
        meta: JobCompletionMeta {
            request_id: seq,
            seq,
            uncompressed_len: 0,
            codec: DecompressionCodec::Zlib,
            destination: JobDestination::VirtualAddress(0),
            cancelled: Arc::new(AtomicBool::new(discarded)),
            priority,
            queue_target: None,
            notify_hub: false,
            inflight_recorded: discarded,
            telemetry,
            profile_observer: LateSlot::new(),
        },
    }
}

#[test]
fn pending_jobs_leave_by_priority_and_in_submission_order_within_one_priority() {
    let mut pending = PendingJobs::default();
    for round in 0..2 {
        for (index, priority) in (0u64..).zip(SUBMITTED_LEAST_URGENT_FIRST) {
            pending.push(job(round * 4 + index, priority, None));
        }
    }
    let Some(first) = pending.pop_most_urgent() else {
        panic!("jobs are pending");
    };
    pending.return_unstarted(first);
    let order: Vec<u64> = std::iter::from_fn(|| pending.pop_most_urgent())
        .map(|job| job.meta.seq)
        .collect();
    assert_eq!(order, [3, 7, 2, 6, 1, 5, 0, 4]);
    assert!(pending.is_empty());
}

#[test]
fn decompression_starts_urgent_streams_before_bulk_streams() {
    let wake_fd = match eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK) {
        Ok(fd) => Arc::new(fd),
        Err(err) => panic!("eventfd failed: {err}"),
    };
    let pool = match FinalizePool::spawn(
        CompletionHub::new(),
        LateSlot::new(),
        Arc::new(AtomicBool::new(false)),
        EventFdWaker::new(wake_fd, Arc::new(AtomicU64::new(0))),
    ) {
        Ok(pool) => pool,
        Err(err) => panic!("finalize pool failed: {err}"),
    };
    let (events, observed) = channel();
    let (gate, releases) = sync_channel(0);
    let submit = |priority, event| {
        let probe = JobProbe {
            event,
            events: events.clone(),
            gate: Some(gate.clone()),
        };
        pool.submit(job(0, priority, Some(probe)).meta, empty_zlib_stream());
    };
    let workers = default_parallelism().get();
    for _ in 0..workers {
        submit(QueuePriority::High, JobEvent::BlockerStarted);
    }
    for _ in 0..workers {
        assert_eq!(next(&observed), JobEvent::BlockerStarted);
    }
    for priority in SUBMITTED_LEAST_URGENT_FIRST {
        submit(priority, JobEvent::Started(priority));
    }

    let workers_left_for_urgent = usize::from(workers > 1);
    for (priority, releases_needed) in [
        (QueuePriority::Realtime, 1),
        (QueuePriority::High, 1),
        (QueuePriority::Normal, 1 + workers_left_for_urgent),
        (QueuePriority::Low, 1),
    ] {
        for _ in 0..releases_needed {
            next(&releases);
        }
        assert_eq!(next(&observed), JobEvent::Started(priority));
    }
    for _ in 0..(workers - workers_left_for_urgent) {
        next(&releases);
    }
    pool.shutdown();
}

#[test]
fn full_io_ring_admits_waiting_urgent_streams_before_waiting_bulk_streams() {
    let actor = match UringActor::spawn(CompletionHub::new(), LateSlot::new()) {
        Ok(actor) => actor,
        Err(err) => panic!("io_uring actor failed: {err}"),
    };
    let (events, observed) = channel();
    let (gate, releases) = sync_channel(0);
    let submit = |priority, event, gate: Option<SyncSender<()>>| {
        let probe = JobProbe {
            event,
            events: events.clone(),
            gate,
        };
        assert!(actor.submit(job(0, priority, Some(probe))).is_ok());
    };
    let blockers = derive_ring_entries() - 1;
    for _ in 0..blockers {
        submit(
            QueuePriority::Low,
            JobEvent::BlockerStarted,
            Some(gate.clone()),
        );
    }
    submit(QueuePriority::Low, JobEvent::Discarded, None);
    while next(&observed) != JobEvent::Discarded {}
    for priority in SUBMITTED_LEAST_URGENT_FIRST {
        submit(priority, JobEvent::Started(priority), None);
    }

    let mut started = Vec::new();
    next(&releases);
    if default_parallelism().get() > 1 {
        while started.len() < 2 {
            if let JobEvent::Started(priority) = next(&observed) {
                started.push(priority);
            }
        }
    }
    for _ in 1..blockers {
        next(&releases);
    }
    while started.len() < SUBMITTED_LEAST_URGENT_FIRST.len() {
        if let JobEvent::Started(priority) = next(&observed) {
            started.push(priority);
        }
    }
    assert_eq!(
        started,
        [
            QueuePriority::Realtime,
            QueuePriority::High,
            QueuePriority::Normal,
            QueuePriority::Low,
        ]
    );
}

fn queue_desc(priority: i8) -> DStorageQueueDesc {
    DStorageQueueDesc {
        source_type: u64::from(DSTORAGE_SOURCE_MEMORY),
        capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
        priority,
        pad0: 0,
        pad1: 0,
        name_ptr: 0,
        device_ptr: 0,
    }
}

#[test]
fn queue_creation_accepts_exactly_the_defined_priorities() {
    let module = XcrdModule::new();
    let factory = create_factory(&module);
    for (raw, expected) in [
        (-2, HRESULT_E_INVALIDARG),
        (-1, HRESULT_S_OK),
        (0, HRESULT_S_OK),
        (1, HRESULT_S_OK),
        (2, HRESULT_S_OK),
        (3, HRESULT_E_INVALIDARG),
    ] {
        let desc = queue_desc(raw);
        let iid = IID_IDSTORAGE_QUEUE;
        let mut out_slot = 0u64;
        let outcome = module.invoke_com(
            ComInterfaceId::DStorageFactory.as_u32(),
            factory,
            3,
            &[
                ptr_u64(&raw const desc),
                ptr_u64(&raw const iid),
                mut_ptr_u64(&raw mut out_slot),
            ],
        );
        assert_eq!(outcome.return_value, expected, "priority {raw}");
    }
}

#[test]
fn submitted_requests_carry_the_priority_of_their_queue() {
    for (raw, expected) in [
        (2, QueuePriority::Realtime),
        (1, QueuePriority::High),
        (0, QueuePriority::Normal),
        (-1, QueuePriority::Low),
    ] {
        let Some(priority) = QueuePriority::from_dstorage(raw) else {
            panic!("priority {raw} is defined");
        };
        let mut queue = QueueState::new(queue_desc(raw), priority, QueueAbiKind::Pc);
        queue.staged.push(StagedRequest {
            seq: 1,
            source: StagedSource::Ready(JobSource::Memory {
                bytes: Box::new([]),
            }),
            uncompressed_len: 0,
            codec: DecompressionCodec::None,
            destination: StagedDestination::VirtualAddress(0),
            cancellation_tag: 0,
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        let (jobs, barriers) = queue.drain_for_submit(
            1,
            None,
            || 1,
            &LateSlot::new(),
            &LateSlot::new(),
            &LateSlot::new(),
        );
        assert!(barriers.is_empty());
        let priorities: Vec<QueuePriority> = jobs.iter().map(|job| job.meta.priority).collect();
        assert_eq!(priorities, [expected]);
    }
}

#[test]
fn sustained_realtime_traffic_cannot_starve_lower_priority_pending_jobs() {
    let mut pending = PendingJobs::default();
    pending.push(job(100, QueuePriority::High, None));
    pending.push(job(200, QueuePriority::Normal, None));
    pending.push(job(300, QueuePriority::Low, None));

    let mut seen_high = false;
    let mut seen_normal = false;
    let mut seen_low = false;
    let mut realtime_count = 0usize;

    for next_rt in 1_000u64..1_040u64 {
        pending.push(job(next_rt, QueuePriority::Realtime, None));
        let Some(popped) = pending.pop_most_urgent() else {
            panic!("queue always has realtime work");
        };
        match popped.meta.priority {
            QueuePriority::Realtime => realtime_count += 1,
            QueuePriority::High => seen_high = true,
            QueuePriority::Normal => seen_normal = true,
            QueuePriority::Low => seen_low = true,
        }
    }

    assert!(seen_high);
    assert!(seen_normal);
    assert!(seen_low);
    assert!(realtime_count > 30);
}

#[test]
fn normal_decompression_saturates_all_workers_when_no_urgent_work_is_pending() {
    let wake_fd = match eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK) {
        Ok(fd) => Arc::new(fd),
        Err(err) => panic!("eventfd failed: {err}"),
    };
    let pool = match FinalizePool::spawn(
        CompletionHub::new(),
        LateSlot::new(),
        Arc::new(AtomicBool::new(false)),
        EventFdWaker::new(wake_fd, Arc::new(AtomicU64::new(0))),
    ) {
        Ok(pool) => pool,
        Err(err) => panic!("finalize pool failed: {err}"),
    };
    let (events, observed) = channel();
    let (gate, releases) = sync_channel(0);
    let workers = default_parallelism().get();
    for seq in 0..workers {
        let probe = JobProbe {
            event: JobEvent::Started(QueuePriority::Normal),
            events: events.clone(),
            gate: Some(gate.clone()),
        };
        pool.submit(
            job(
                u64::try_from(seq).unwrap_or(0),
                QueuePriority::Normal,
                Some(probe),
            )
            .meta,
            empty_zlib_stream(),
        );
    }
    for _ in 0..workers {
        assert_eq!(next(&observed), JobEvent::Started(QueuePriority::Normal));
    }
    for _ in 0..workers {
        next(&releases);
    }
    pool.shutdown();
}

#[test]
fn io_streamer_maps_caller_priorities_and_completes_submission() {
    assert_eq!(
        QueuePriority::from_stream_priority(StreamPriority::Realtime),
        QueuePriority::Realtime
    );
    assert_eq!(
        QueuePriority::from_stream_priority(StreamPriority::High),
        QueuePriority::High
    );
    assert_eq!(
        QueuePriority::from_stream_priority(StreamPriority::Normal),
        QueuePriority::Normal
    );
    assert_eq!(
        QueuePriority::from_stream_priority(StreamPriority::Low),
        QueuePriority::Low
    );

    let module = XcrdModule::new();
    let src = [1u8, 2, 3, 4];
    let mut dst = [0u8; 4];
    assert!(
        module
            .submit(StreamRequest {
                request_id: 42,
                source_offset: ptr_u64(src.as_ptr()),
                compressed_size: 4,
                uncompressed_size: 4,
                codec: DecompressionCodec::None,
                destination_address: mut_ptr_u64(dst.as_mut_ptr()),
                priority: StreamPriority::High,
            })
            .is_ok()
    );
    let completion = match module.wait_completion() {
        Ok(Some(done)) => done,
        Ok(None) => panic!("stream closed before completion"),
        Err(err) => panic!("stream completion failed: {err}"),
    };
    assert_eq!(completion.request_id, 42);
    assert_eq!(completion.bytes_written, 4);
    assert_eq!(completion.status, ApiStatus::Ok);
    assert_eq!(dst, src);
}
