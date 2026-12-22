// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_audio_codec::PitchResampler;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    AudioFormat, AudioPacing, CarrierVmError, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome,
    EventLane, OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ,
};

use crate::error::{
    HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK, report_error,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::WaveSampleEncoding;
use crate::wasapi_cmd::{
    EventHandleCommit, StartPrep, StopPrep, WasapiClientCommand, WasapiCommand,
};
use crate::wasapi_constants::{WASAPI_OUTPUT_QUANTUM_FRAMES, quantum_frames_for_rate};
use crate::wasapi_io::{com_error, com_hresult, completed};
use crate::wasapi_pacer::{OwnedEventHandle, QuantumPacer};

pub(crate) struct AudioClientInner {
    pub(crate) voice_id: u64,
    pub(crate) ref_count: usize,
    pub(crate) initialized: bool,
    pub(crate) event_callback: bool,
    pub(crate) format: AudioFormat,
    pub(crate) encoding: WaveSampleEncoding,
    pub(crate) block_align: u16,
    pub(crate) buffer_frames: u32,
    pub(crate) started: bool,
    pub(crate) locked_frames: Option<u32>,
    pub(crate) buffered_frames: u64,
    pub(crate) last_drain_at: Option<Instant>,
    played_device_periods: u64,
    pub(crate) resampler: Option<PitchResampler>,
    pub(crate) render_buffer: Option<GuestBuffer>,
    pub(crate) pacer: Option<Arc<QuantumPacer>>,
    pub(crate) event_handle: Option<Arc<OwnedEventHandle>>,
}

impl AudioClientInner {
    #[must_use]
    pub(crate) const fn new(voice_id: u64) -> Self {
        Self {
            voice_id,
            ref_count: 1,
            initialized: false,
            event_callback: false,
            format: AudioFormat {
                sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
                channels: OUTPUT_CHANNELS,
                bits_per_sample: 32,
            },
            encoding: WaveSampleEncoding::F32,
            block_align: OUTPUT_CHANNELS * 4,
            buffer_frames: WASAPI_OUTPUT_QUANTUM_FRAMES,
            started: false,
            locked_frames: None,
            buffered_frames: 0,
            last_drain_at: None,
            played_device_periods: 0,
            resampler: None,
            render_buffer: None,
            pacer: None,
            event_handle: None,
        }
    }

    pub(crate) fn begin_playback(&mut self, now: Instant) {
        self.started = true;
        self.last_drain_at = Some(now);
        self.played_device_periods = self
            .pacer
            .as_ref()
            .map_or(0, |pacer| pacer.playback().requested_periods);
    }

    fn advance_device_periods(&mut self, now: Instant) -> bool {
        let Some(playback) = self.pacer.as_ref().map(|pacer| pacer.playback()) else {
            return false;
        };
        let periods = playback
            .requested_periods
            .wrapping_sub(self.played_device_periods);
        if periods == 0 && playback.pacing == AudioPacing::MonotonicFallback {
            return false;
        }
        let period_frames = u64::from(quantum_frames_for_rate(self.format.sample_rate_hz));
        self.buffered_frames = self
            .buffered_frames
            .saturating_sub(periods.saturating_mul(period_frames));
        self.played_device_periods = playback.requested_periods;
        self.last_drain_at = Some(now);
        true
    }

    pub(crate) fn advance_playback(&mut self, now: Instant) {
        if !self.started || self.advance_device_periods(now) {
            return;
        }
        let Some(last) = self.last_drain_at else {
            self.last_drain_at = Some(now);
            return;
        };
        let elapsed_ns = now.saturating_duration_since(last).as_nanos();
        let rate = u128::from(self.format.sample_rate_hz);
        let drained_u128 = elapsed_ns.saturating_mul(rate) / 1_000_000_000;
        if drained_u128 == 0 {
            return;
        }
        if drained_u128 >= u128::from(self.buffered_frames) {
            self.buffered_frames = 0;
            self.last_drain_at = Some(now);
        } else if let Ok(drained) = u64::try_from(drained_u128) {
            self.buffered_frames -= drained;
            let consumed_ns = (u128::from(drained) * 1_000_000_000) / rate;
            let step = if let Ok(ns) = u64::try_from(consumed_ns) {
                Duration::from_nanos(ns)
            } else {
                now.saturating_duration_since(last)
            };
            self.last_drain_at = Some(last + step);
        }
    }

    pub(crate) fn current_padding(&mut self, now: Instant) -> u32 {
        self.advance_playback(now);
        let effective = self.buffered_frames.min(u64::from(self.buffer_frames));
        u32::try_from(effective).unwrap_or(self.buffer_frames)
    }

    pub(crate) fn record_written_frames(&mut self, now: Instant, written_frames: u32) {
        self.advance_playback(now);
        self.buffered_frames = self
            .buffered_frames
            .saturating_add(u64::from(written_frames))
            .min(u64::from(self.buffer_frames));
    }
}

impl WasapiModule {
    pub(crate) fn audio_client_start(&self, handle: u64) -> ComInvokeOutcome {
        let host = self.inner.carrier_host();
        let now = Instant::now();
        let (voice_id, event_handle, existing_pacer) = match self.inner.ask(|reply| {
            WasapiCommand::Client(WasapiClientCommand::PrepareStart { handle, now, reply })
        }) {
            Ok(Ok(StartPrep::StartedNoEvent { voice_id })) => {
                if let Err(err) = self.inner.backend().activate_stream(voice_id) {
                    eprintln!("uvr-hle-audio: WASAPI stream activate failed: {err}");
                }
                return completed(com_hresult(HRESULT_S_OK));
            }
            Ok(Ok(StartPrep::NeedsPacer {
                voice_id,
                event_handle,
                existing_pacer,
            })) => (voice_id, event_handle, existing_pacer),
            Ok(Err(err)) => return completed(err.into_com_outcome()),
            Err(err) => return completed(com_error(&err)),
        };

        let (pacer, newly_spawned) = match existing_pacer {
            Some(existing) => (existing, false),
            None => match QuantumPacer::spawn(voice_id, Arc::clone(&event_handle), host) {
                Ok(spawned) => (Arc::new(spawned), true),
                Err(err) => {
                    eprintln!("uvr-hle-audio: {err}");
                    return completed(com_hresult(HRESULT_E_FAIL));
                }
            },
        };

        let commit = match self.inner.ask(|reply| {
            WasapiCommand::Client(WasapiClientCommand::CommitStart {
                handle,
                now: Instant::now(),
                pacer: Arc::clone(&pacer),
                reply,
            })
        }) {
            Ok(Ok(commit)) => commit,
            Ok(Err(err)) => {
                if newly_spawned {
                    pacer.shutdown();
                }
                return completed(err.into_com_outcome());
            }
            Err(err) => {
                if newly_spawned {
                    pacer.shutdown();
                }
                return completed(com_error(&err));
            }
        };

        if let Some(extra) = commit.extra_pacer
            && newly_spawned
        {
            extra.shutdown();
        }
        drop(pacer);

        if let Err(err) = commit
            .active_pacer
            .start(&commit.event_handle, &self.inner.backend())
        {
            eprintln!("uvr-hle-audio: {err}");
            if let Err(rb_err) = self.inner.ask(|reply| {
                WasapiCommand::Client(WasapiClientCommand::RollbackStart { handle, reply })
            }) {
                report_error(&rb_err);
            }
            return completed(com_hresult(HRESULT_E_FAIL));
        }
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureEventWorker {
            lane: EventLane::Audio,
            return_value: HRESULT_S_OK,
        })
    }

    pub(crate) fn audio_client_stop(&self, handle: u64) -> ComCallOutcome {
        let now = Instant::now();
        let pacer = match self.inner.ask(|reply| {
            WasapiCommand::Client(WasapiClientCommand::PrepareStop { handle, now, reply })
        }) {
            Ok(Ok(StopPrep::NeedsPacerStop(pacer))) => pacer,
            Ok(Ok(StopPrep::StoppedNoEvent { voice_id })) => {
                if let Err(err) = self.inner.backend().deactivate_stream(voice_id) {
                    eprintln!("uvr-hle-audio: WASAPI stream deactivate failed: {err}");
                }
                return com_hresult(HRESULT_S_OK);
            }
            Ok(Err(err)) => return err.into_com_outcome(),
            Err(err) => return com_error(&err),
        };
        if let Err(err) = pacer.stop() {
            eprintln!("uvr-hle-audio: {err}");
            return com_hresult(HRESULT_E_FAIL);
        }
        match self.inner.ask(|reply| {
            WasapiCommand::Client(WasapiClientCommand::CommitStop {
                handle,
                now: Instant::now(),
                reply,
            })
        }) {
            Ok(Ok(())) => com_hresult(HRESULT_S_OK),
            Ok(Err(err)) => err.into_com_outcome(),
            Err(err) => com_error(&err),
        }
    }

    pub(crate) fn audio_client_reset(&self, handle: u64) -> ComCallOutcome {
        let voice_id = match self
            .inner
            .ask(|reply| WasapiCommand::Client(WasapiClientCommand::Reset { handle, reply }))
        {
            Ok(Ok(id)) => id,
            Ok(Err(err)) => return err.into_com_outcome(),
            Err(err) => return com_error(&err),
        };
        if let Err(err) = self.inner.backend().remove_voice(voice_id) {
            eprintln!("uvr-hle-audio: WASAPI remove_voice on reset failed: {err}");
        }
        com_hresult(HRESULT_S_OK)
    }

    pub(crate) fn audio_client_set_event_handle(
        &self,
        handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let Some(&raw_ev) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let Some(ev) = NonZeroU64::new(raw_ev) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        match self.inner.ask(|reply| {
            WasapiCommand::Client(WasapiClientCommand::CheckEventEligible { handle, reply })
        }) {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return err.into_com_outcome(),
            Err(err) => return com_error(&err),
        }
        let host = self.inner.carrier_host();
        let owned = match OwnedEventHandle::acquire(ev, host) {
            Ok(owned) => Arc::new(owned),
            Err(CarrierVmError::OutOfMemory) => return com_hresult(HRESULT_E_OUTOFMEMORY),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to duplicate WASAPI event handle: {err}");
                return com_hresult(HRESULT_E_INVALIDARG);
            }
        };
        let mut updated_pacer: Option<Arc<QuantumPacer>> = None;
        loop {
            match self.inner.ask(|reply| {
                WasapiCommand::Client(WasapiClientCommand::CommitEventHandle {
                    handle,
                    owned: Arc::clone(&owned),
                    updated_pacer: updated_pacer.clone(),
                    reply,
                })
            }) {
                Ok(Ok(EventHandleCommit::Committed { previous })) => {
                    drop(previous);
                    return com_hresult(HRESULT_S_OK);
                }
                Ok(Ok(EventHandleCommit::UpdatePacer(pacer))) => {
                    if let Err(err) = pacer.set_event_handle(Arc::clone(&owned)) {
                        eprintln!("uvr-hle-audio: {err}");
                        return com_hresult(HRESULT_E_FAIL);
                    }
                    updated_pacer = Some(pacer);
                }
                Ok(Err(err)) => return err.into_com_outcome(),
                Err(err) => return com_error(&err),
            }
        }
    }
}
