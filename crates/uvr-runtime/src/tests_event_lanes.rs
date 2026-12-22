// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroU64;
use std::sync::Arc;
use std::thread;

use uvr_actor::{ThreadSchedulingClass, current_thread_scheduling, set_current_thread_scheduling};
use uvr_bridge_abi::{COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER, COM_OUT_FLAG_ENSURE_EVENT_WORKER};
use uvr_runtime_core::{CarrierHost, EventLane};

use crate::bridge_packet::take_requested_event_worker_flags;
use crate::event_worker::EventSignalCmd;
use crate::tests::lock_runtime_tests;
use crate::wine_host::WineCarrierHost;

const FILE_COMPLETION_BURST: u64 = 10_000;

fn event(raw: u64) -> NonZeroU64 {
    match NonZeroU64::new(raw) {
        Some(handle) => handle,
        None => panic!("event handles are non-zero"),
    }
}

fn on_own_thread<R: Send + 'static>(body: impl FnOnce() -> R + Send + 'static) -> R {
    match thread::spawn(body).join() {
        Ok(result) => result,
        Err(payload) => panic!("lane worker panicked: {payload:?}"),
    }
}

#[test]
fn audio_wakeup_bypasses_a_flooded_general_lane() {
    let guard = lock_runtime_tests();
    let host = WineCarrierHost::new();
    for raw in 1..=FILE_COMPLETION_BURST {
        assert_eq!(host.signal_event(EventLane::General, event(raw)), Ok(()));
    }
    let audio_event = event(0xA0D10);
    assert_eq!(host.signal_event(EventLane::Audio, audio_event), Ok(()));
    assert_eq!(host.close_handle(EventLane::Audio, audio_event), Ok(()));

    assert_eq!(
        host.wait_event_signal(EventLane::Audio),
        Some(EventSignalCmd::SetEvent(audio_event))
    );
    assert_eq!(
        host.wait_event_signal(EventLane::Audio),
        Some(EventSignalCmd::CloseHandle(audio_event))
    );
    for raw in 1..=FILE_COMPLETION_BURST {
        assert_eq!(
            host.wait_event_signal(EventLane::General),
            Some(EventSignalCmd::SetEvent(event(raw)))
        );
    }
    host.shutdown_event_workers();
    assert_eq!(host.wait_event_signal(EventLane::Audio), None);
    assert_eq!(host.wait_event_signal(EventLane::General), None);
    drop(guard);
}

#[test]
fn each_lane_requests_its_own_worker_until_that_worker_waits() {
    let guard = lock_runtime_tests();
    let host = WineCarrierHost::new();
    let both = COM_OUT_FLAG_ENSURE_EVENT_WORKER | COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER;
    assert_eq!(take_requested_event_worker_flags(), both);
    assert_eq!(take_requested_event_worker_flags(), 0);

    assert_eq!(host.signal_event(EventLane::Audio, event(1)), Ok(()));
    assert!(host.wait_event_signal(EventLane::Audio).is_some());
    assert_eq!(host.signal_event(EventLane::General, event(2)), Ok(()));
    assert_eq!(host.signal_event(EventLane::Audio, event(3)), Ok(()));
    assert!(host.wait_event_signal(EventLane::Audio).is_some());
    drop(host);
    assert_eq!(
        take_requested_event_worker_flags(),
        COM_OUT_FLAG_ENSURE_EVENT_WORKER
    );
    drop(guard);
}

#[test]
fn only_the_audio_lane_worker_is_raised_to_realtime() {
    let guard = lock_runtime_tests();
    let granted = on_own_thread(|| {
        set_current_thread_scheduling(ThreadSchedulingClass::Realtime)
            .map_or(ThreadSchedulingClass::Normal, |()| {
                ThreadSchedulingClass::Realtime
            })
    });
    let host = Arc::new(WineCarrierHost::new());
    for (lane, expected) in [
        (EventLane::Audio, granted),
        (EventLane::General, ThreadSchedulingClass::Normal),
    ] {
        assert_eq!(host.signal_event(lane, event(5)), Ok(()));
        let worker_host = Arc::clone(&host);
        let class = on_own_thread(move || {
            let delivered = worker_host.wait_event_signal(lane);
            assert_eq!(delivered, Some(EventSignalCmd::SetEvent(event(5))));
            current_thread_scheduling().map_err(|err| err.kind())
        });
        assert_eq!(class, Ok(expected));
    }
    drop(host);
    drop(guard);
}
