// SPDX-License-Identifier: MIT

use std::io;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use rustix::io::Errno;
use uvr_actor::{ConsistentCell, ReactorWaker};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    AudioBackend, AudioBackendConsumer, CarrierHost, CarrierHostConsumer, CarrierVmError,
    ComDispatcher, EventLane, VaReserveMode,
};

use crate::error::HRESULT_S_OK;
use crate::quantum_cadence::{MAX_CATCHUP_QUANTA, advance_periodic_deadline};
use crate::reactor_wake::{EventFdWaker, drain_with, signal_with, wait_until_with};
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::tests_audio_pipeline::TestFrameRecorder;
use crate::tests_wasapi_harness::{
    DUP_HANDLE_OFFSET, RecordingBackend, create_default_device, invoke_start,
};
use crate::tests_xaudio2_submix::{create_master, create_source, new_engine_on, submit_f32};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::{AudioClientShareMode, mix_stereo_48k_f32_extensible_bytes};
use crate::wasapi_constants::{AUDCLNT_STREAMFLAGS_EVENTCALLBACK, WASAPI_QUANTUM_DURATION};
use crate::wasapi_guids::IID_IAUDIOCLIENT;
use crate::xaudio2::XAudio2Module;

#[test]
fn eventfd_waker_handles_timeout_coalesced_wake_and_cross_thread_signal() {
    let waker = match EventFdWaker::new() {
        Ok(w) => w,
        Err(err) => panic!("eventfd creation failed: {err}"),
    };
    assert!(matches!(waker.wait_until(Some(Instant::now())), Ok(false)));
    assert!(waker.signal().is_ok());
    assert!(waker.signal().is_ok());
    assert!(matches!(
        waker.wait_until(Some(Instant::now() + Duration::from_millis(50))),
        Ok(true)
    ));
    assert!(matches!(waker.wait_until(Some(Instant::now())), Ok(false)));

    let peer = waker.clone();
    let thread_handle = thread::spawn(move || {
        peer.wake();
    });
    assert!(matches!(waker.wait_until(None), Ok(true)));
    assert!(thread_handle.join().is_ok());
}

#[test]
fn eventfd_waker_retries_eintr_with_monotonic_deadline_and_propagates_errors() {
    let deadline = Instant::now() + Duration::from_millis(50);
    let mut poll_calls = 0usize;
    let mut drain_calls = 0usize;
    let timed_out = wait_until_with(
        Some(deadline),
        |ts| {
            poll_calls += 1;
            assert!(ts.is_some());
            if poll_calls < 3 {
                Err(Errno::INTR)
            } else {
                Ok(0)
            }
        },
        || {
            drain_calls += 1;
            Ok(())
        },
    );
    assert!(matches!(timed_out, Ok(false)));
    assert_eq!(poll_calls, 3);
    assert_eq!(drain_calls, 0);

    let mut ready_calls = 0usize;
    let mut ready_drains = 0usize;
    let woken = wait_until_with(
        Some(Instant::now() + Duration::from_millis(50)),
        |_| {
            ready_calls += 1;
            if ready_calls == 1 {
                Err(Errno::INTR)
            } else {
                Ok(1)
            }
        },
        || {
            ready_drains += 1;
            Ok(())
        },
    );
    assert!(matches!(woken, Ok(true)));
    assert_eq!(ready_calls, 2);
    assert_eq!(ready_drains, 1);

    let mut drain_reads = 0usize;
    let drained = drain_with(|_| {
        drain_reads += 1;
        match drain_reads {
            1 => Err(Errno::INTR),
            2 => Ok(8),
            _ => Err(Errno::AGAIN),
        }
    });
    assert!(drained.is_ok());
    assert_eq!(drain_reads, 3);

    let bad_drain = drain_with(|_| Err(Errno::BADF));
    assert!(matches!(
        bad_drain,
        Err(err) if err.kind() == io::ErrorKind::InvalidInput || err.raw_os_error() == Some(Errno::BADF.raw_os_error())
    ));

    assert!(signal_with(|_| Err(Errno::AGAIN)).is_ok());
    let mut signal_writes = 0usize;
    assert!(
        signal_with(|_| {
            signal_writes += 1;
            if signal_writes == 1 {
                Err(Errno::INTR)
            } else {
                Ok(8)
            }
        })
        .is_ok()
    );
    assert_eq!(signal_writes, 2);
    assert!(signal_with(|_| Err(Errno::BADF)).is_err());
}

#[test]
fn xaudio2_mixer_starts_only_on_attach_detaches_flushes_and_drops_cleanly() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(fallback);
    assert!(xaudio2.inner.mixer.read().is_none());

    let eng = new_engine_on(&xaudio2);
    let master = create_master(&xaudio2, eng, 2, 48_000);
    let src = create_source(&xaudio2, eng, 1, 2.0);
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    let audio = vec![0.5f32; 4800];
    submit_f32(&xaudio2, src, &audio);
    assert_eq!(
        xaudio2.invoke_com(src_id, src, 19, &[0, 0]).return_value,
        HRESULT_S_OK
    );
    assert!(xaudio2.inner.mixer.read().is_none());

    let rec1 = Arc::new(TestFrameRecorder::new());
    xaudio2.attach_audio_backend(Arc::clone(&rec1) as Arc<dyn AudioBackend>);
    assert!(xaudio2.inner.mixer.read().is_some());
    assert!(rec1.wait_for_voice_nonzero(src));

    xaudio2.shutdown();
    assert!(xaudio2.inner.mixer.read().is_none());
    assert_eq!(rec1.flush_count(), 1);

    let rec2 = Arc::new(TestFrameRecorder::new());
    xaudio2.attach_audio_backend(Arc::clone(&rec2) as Arc<dyn AudioBackend>);
    assert!(xaudio2.inner.mixer.read().is_some());
    submit_f32(&xaudio2, src, &audio);
    assert!(rec2.wait_for_voice_nonzero(src));

    assert_ne!(master, 0);
    drop(xaudio2);
}

struct BlockingSignalCarrierHost {
    block_first_signal: AtomicBool,
    entered: EventFdWaker,
    release: EventFdWaker,
    signal_count: AtomicUsize,
    closed: ConsistentCell<Vec<NonZeroU64>>,
}

impl BlockingSignalCarrierHost {
    fn new() -> Self {
        let entered = match EventFdWaker::new() {
            Ok(w) => w,
            Err(err) => panic!("entered eventfd failed: {err}"),
        };
        let release = match EventFdWaker::new() {
            Ok(w) => w,
            Err(err) => panic!("release eventfd failed: {err}"),
        };
        Self {
            block_first_signal: AtomicBool::new(true),
            entered,
            release,
            signal_count: AtomicUsize::new(0),
            closed: ConsistentCell::new(Vec::new()),
        }
    }

    fn closed_handles(&self) -> Vec<NonZeroU64> {
        self.closed.read().to_vec()
    }
}

impl CarrierHost for BlockingSignalCarrierHost {
    fn create_event(
        &self,
        _manual_reset: bool,
        _initial_state: bool,
    ) -> Result<NonZeroU64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn signal_event(&self, _: EventLane, _event_handle: NonZeroU64) -> Result<(), CarrierVmError> {
        let prev = self.signal_count.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
        if self.block_first_signal.swap(false, Ordering::AcqRel) {
            self.entered.wake();
            if let Err(err) = self.release.wait_until(None) {
                panic!("release wait failed: {err}");
            }
        }
        Ok(())
    }

    fn duplicate_handle(&self, handle: NonZeroU64) -> Result<NonZeroU64, CarrierVmError> {
        NonZeroU64::new(handle.get().saturating_add(DUP_HANDLE_OFFSET))
            .ok_or(CarrierVmError::InvalidAddress)
    }

    fn close_handle(&self, _: EventLane, handle: NonZeroU64) -> Result<(), CarrierVmError> {
        self.closed.modify(|cur| {
            let mut next = cur.clone();
            next.push(handle);
            (next, ())
        });
        Ok(())
    }

    fn reserve_va(
        &self,
        _base_hint: u64,
        _size: usize,
        _mode: VaReserveMode,
    ) -> Result<u64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn release_va(&self, _base: u64, _size: usize) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }
}

#[test]
fn wasapi_pacer_start_runs_outside_actor_turn_and_restarts_cleanly() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let wasapi = WasapiModule::new(fallback);
    let recorder = Arc::new(RecordingBackend::new());
    let host = Arc::new(BlockingSignalCarrierHost::new());
    wasapi.attach_audio_backend(Arc::clone(&recorder) as Arc<dyn AudioBackend>);
    wasapi.attach_carrier_host(Arc::clone(&host) as Arc<dyn CarrierHost>);

    let (_cf, _enumerator, dev) = create_default_device(&wasapi);
    let iid_client = IID_IAUDIOCLIENT;
    let mut client_out: u64 = 0;
    let Some(cl_obj) = wasapi
        .invoke_com(
            ComInterfaceId::MMDevice.as_u32(),
            dev,
            3,
            &[
                ptr_u64(&raw const iid_client),
                0,
                0,
                ptr_u64(&raw mut client_out),
            ],
        )
        .created_object
    else {
        panic!("expected IAudioClient");
    };
    let cl_id = cl_obj.iface_id;
    let cl_h = cl_obj.handle;
    let mix = mix_stereo_48k_f32_extensible_bytes();
    assert_eq!(
        wasapi
            .invoke_com(
                cl_id,
                cl_h,
                3,
                &[
                    u64::from(AudioClientShareMode::Shared as u32),
                    u64::from(AUDCLNT_STREAMFLAGS_EVENTCALLBACK),
                    200_000,
                    0,
                    ptr_u64(mix.as_ptr()),
                    0,
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 13, &[0x4100]).return_value,
        HRESULT_S_OK
    );

    let wasapi_bg = wasapi.clone();
    let start_thread = thread::spawn(move || invoke_start(&wasapi_bg, cl_id, cl_h, 10));

    assert!(matches!(
        host.entered
            .wait_until(Some(Instant::now() + Duration::from_secs(2))),
        Ok(true)
    ));

    let mut buffer_frames: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(cl_id, cl_h, 4, &[ptr_u64(&raw mut buffer_frames)])
            .return_value,
        HRESULT_S_OK
    );
    assert!(buffer_frames > 0);
    let mut padding: u32 = u32::MAX;
    assert_eq!(
        wasapi
            .invoke_com(cl_id, cl_h, 6, &[ptr_u64(&raw mut padding)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(padding, 0);

    host.release.wake();
    let Ok(start_res) = start_thread.join() else {
        panic!("start thread panicked");
    };
    assert_eq!(start_res, (HRESULT_S_OK, true));

    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 11, &[]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 13, &[0x4200]).return_value,
        HRESULT_S_OK
    );
    let Some(dup1) = NonZeroU64::new(0x4100 + DUP_HANDLE_OFFSET) else {
        panic!("non-zero dup1");
    };
    assert!(host.closed_handles().contains(&dup1));

    assert_eq!(invoke_start(&wasapi, cl_id, cl_h, 10), (HRESULT_S_OK, true));
    wasapi.shutdown();

    let Some(dup2) = NonZeroU64::new(0x4200 + DUP_HANDLE_OFFSET) else {
        panic!("non-zero dup2");
    };
    assert!(host.closed_handles().contains(&dup2));
    assert!(recorder.take_removed_voices().contains(&cl_h));
}

#[test]
fn periodic_cadence_preserves_grid_on_jitter_slip_and_clamps_long_stall() {
    let period = WASAPI_QUANTUM_DURATION;
    let origin = Instant::now();
    let target0 = origin + period;

    let slip_fired = target0 + Duration::from_millis(15);
    let next1 = advance_periodic_deadline(target0, slip_fired, period, MAX_CATCHUP_QUANTA);
    assert_eq!(next1, origin + period * 2);
    assert!(slip_fired >= next1);

    let next2 = advance_periodic_deadline(next1, slip_fired, period, MAX_CATCHUP_QUANTA);
    assert_eq!(next2, origin + period * 3);
    assert!(next2 > slip_fired);

    let stall_fired = target0 + Duration::from_secs(5);
    let clamped = advance_periodic_deadline(target0, stall_fired, period, MAX_CATCHUP_QUANTA);
    assert_eq!(clamped, stall_fired + period);
}
