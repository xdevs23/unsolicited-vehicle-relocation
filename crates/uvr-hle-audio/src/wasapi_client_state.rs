// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use uvr_audio_codec::PitchResampler;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    AudioFormat, CarrierVmError, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome,
    OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ,
};

use crate::error::{
    AudioError, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK,
};
use crate::wasapi::{WasapiInner, WasapiModule};
use crate::wasapi_abi::WaveSampleEncoding;
use crate::wasapi_constants::{
    AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED, AUDCLNT_E_EVENTHANDLE_NOT_SET, AUDCLNT_E_NOT_INITIALIZED,
    AUDCLNT_E_NOT_STOPPED, HRESULT_S_FALSE, WASAPI_OUTPUT_QUANTUM_FRAMES,
};
use crate::wasapi_io::{com_error, com_hresult, completed};
use crate::wasapi_pacer::{OwnedEventHandle, QuantumPacer};

pub(crate) struct AudioClientInner {
    pub(crate) voice_id: u64,
    wasapi: Weak<WasapiInner>,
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
    pub(crate) resampler: Option<PitchResampler>,
    pub(crate) render_buffer: Option<GuestBuffer>,
    pub(crate) pacer: Option<Arc<QuantumPacer>>,
    pub(crate) event_handle: Option<Arc<OwnedEventHandle>>,
}

impl AudioClientInner {
    #[must_use]
    pub(crate) const fn new(voice_id: u64, wasapi: Weak<WasapiInner>) -> Self {
        Self {
            voice_id,
            wasapi,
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
            resampler: None,
            render_buffer: None,
            pacer: None,
            event_handle: None,
        }
    }

    pub(crate) fn advance_playback(&mut self, now: Instant) {
        if !self.started {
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

impl Drop for AudioClientInner {
    fn drop(&mut self) {
        if let Some(pacer) = self.pacer.take() {
            pacer.shutdown();
        }
        if let Some(wasapi) = self.wasapi.upgrade()
            && let Ok(backend) = wasapi.backend()
            && let Err(err) = backend.remove_voice(self.voice_id)
        {
            eprintln!("uvr-hle-audio: WASAPI remove_voice on client drop failed: {err}");
        }
    }
}

struct StartCommit {
    target: Option<(Arc<QuantumPacer>, Arc<OwnedEventHandle>)>,
    extra: Option<Arc<QuantumPacer>>,
}

impl WasapiModule {
    pub(crate) fn lookup_audio_client(
        &self,
        handle: u64,
    ) -> Result<Arc<Mutex<AudioClientInner>>, AudioError> {
        let tables = self.inner.lock_tables()?;
        tables
            .audio_clients
            .get(&handle)
            .map(Arc::clone)
            .ok_or(AudioError::InvalidHandle)
    }

    pub(crate) fn audio_client_start(&self, handle: u64) -> ComInvokeOutcome {
        if self.inner.is_shutting_down() {
            return completed(com_hresult(HRESULT_E_FAIL));
        }
        let host = match self.inner.carrier_host() {
            Ok(h) => h,
            Err(err) => return completed(com_error(&err)),
        };
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => return completed(com_error(&err)),
        };
        let (ev_opt, existing_pacer) = {
            let Ok(client) = client_arc.lock() else {
                return completed(com_error(&AudioError::StatePoisoned));
            };
            if !client.initialized {
                return completed(com_hresult(AUDCLNT_E_NOT_INITIALIZED));
            }
            if client.started {
                return completed(com_hresult(AUDCLNT_E_NOT_STOPPED));
            }
            if client.event_callback && client.event_handle.is_none() {
                return completed(com_hresult(AUDCLNT_E_EVENTHANDLE_NOT_SET));
            }
            (
                client.event_handle.as_ref().map(Arc::clone),
                client.pacer.as_ref().map(Arc::clone),
            )
        };
        let spawned_pacer = match (ev_opt, existing_pacer) {
            (Some(ev), None) => match QuantumPacer::spawn(ev, host) {
                Ok(pacer) => Some(Arc::new(pacer)),
                Err(err) => {
                    eprintln!("uvr-hle-audio: {err}");
                    return completed(com_hresult(HRESULT_E_FAIL));
                }
            },
            _ => None,
        };
        let commit = match self.commit_audio_client_start(&client_arc, spawned_pacer) {
            Ok(commit) => commit,
            Err(outcome) => return completed(outcome),
        };
        if let Some(pacer) = commit.extra {
            pacer.shutdown();
        }
        if let Some((pacer, ev)) = commit.target {
            if let Err(err) = pacer.start(&ev) {
                eprintln!("uvr-hle-audio: {err}");
                return completed(com_hresult(HRESULT_E_FAIL));
            }
            return ComInvokeOutcome::Callback(ComCallbackRequest::EnsureEventWorker {
                return_value: HRESULT_S_OK,
            });
        }
        completed(com_hresult(HRESULT_S_OK))
    }

    fn commit_audio_client_start(
        &self,
        client_arc: &Mutex<AudioClientInner>,
        spawned_pacer: Option<Arc<QuantumPacer>>,
    ) -> Result<StartCommit, ComCallOutcome> {
        let Ok(mut client) = client_arc.lock() else {
            if let Some(pacer) = spawned_pacer {
                pacer.shutdown();
            }
            return Err(com_error(&AudioError::StatePoisoned));
        };
        let early_err = if self.inner.is_shutting_down() {
            Some(com_hresult(HRESULT_E_FAIL))
        } else if !client.initialized {
            Some(com_hresult(AUDCLNT_E_NOT_INITIALIZED))
        } else if client.started {
            Some(com_hresult(AUDCLNT_E_NOT_STOPPED))
        } else if client.event_callback && client.event_handle.is_none() {
            Some(com_hresult(AUDCLNT_E_EVENTHANDLE_NOT_SET))
        } else {
            None
        };
        if let Some(outcome) = early_err {
            drop(client);
            if let Some(pacer) = spawned_pacer {
                pacer.shutdown();
            }
            return Err(outcome);
        }
        client.started = true;
        client.last_drain_at = Some(Instant::now());
        let mut extra = None;
        if let Some(new_pacer) = spawned_pacer {
            if client.pacer.is_none() {
                client.pacer = Some(new_pacer);
            } else {
                extra = Some(new_pacer);
            }
        }
        let target = client
            .event_handle
            .as_ref()
            .map(Arc::clone)
            .and_then(|ev| client.pacer.as_ref().map(|p| (Arc::clone(p), ev)));
        Ok(StartCommit { target, extra })
    }

    pub(crate) fn audio_client_stop(&self, handle: u64) -> ComCallOutcome {
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let pacer_to_stop = {
            let Ok(mut client) = client_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            if !client.initialized {
                return com_hresult(AUDCLNT_E_NOT_INITIALIZED);
            }
            if !client.started {
                return com_hresult(HRESULT_S_FALSE);
            }
            client.advance_playback(Instant::now());
            client.started = false;
            client.last_drain_at = None;
            client.pacer.as_ref().map(Arc::clone)
        };
        if let Some(pacer) = pacer_to_stop
            && let Err(err) = pacer.stop()
        {
            eprintln!("uvr-hle-audio: {err}");
            return com_hresult(HRESULT_E_FAIL);
        }
        com_hresult(HRESULT_S_OK)
    }

    pub(crate) fn audio_client_reset(&self, handle: u64) -> ComCallOutcome {
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let voice_id = {
            let Ok(mut client) = client_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            if !client.initialized {
                return com_hresult(AUDCLNT_E_NOT_INITIALIZED);
            }
            if client.started {
                return com_hresult(AUDCLNT_E_NOT_STOPPED);
            }
            client.locked_frames = None;
            client.buffered_frames = 0;
            client.last_drain_at = None;
            if let Some(resampler) = client.resampler.as_mut() {
                resampler.reset();
            }
            client.voice_id
        };
        if let Ok(backend) = self.inner.backend()
            && let Err(err) = backend.remove_voice(voice_id)
        {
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
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        match client_arc.lock() {
            Ok(client) => {
                if !client.initialized {
                    return com_hresult(AUDCLNT_E_NOT_INITIALIZED);
                }
                if !client.event_callback {
                    return com_hresult(AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED);
                }
            }
            Err(_) => return com_error(&AudioError::StatePoisoned),
        }
        let host = match self.inner.carrier_host() {
            Ok(h) => h,
            Err(err) => return com_error(&err),
        };
        let owned = match OwnedEventHandle::acquire(ev, host) {
            Ok(owned) => Arc::new(owned),
            Err(CarrierVmError::OutOfMemory) => return com_hresult(HRESULT_E_OUTOFMEMORY),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to duplicate WASAPI event handle: {err}");
                return com_hresult(HRESULT_E_INVALIDARG);
            }
        };
        let (prev, active_pacer) = {
            let Ok(mut client) = client_arc.lock() else {
                drop(owned);
                return com_error(&AudioError::StatePoisoned);
            };
            if !client.initialized {
                drop(client);
                drop(owned);
                return com_hresult(AUDCLNT_E_NOT_INITIALIZED);
            }
            if !client.event_callback {
                drop(client);
                drop(owned);
                return com_hresult(AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED);
            }
            let prev = client.event_handle.replace(Arc::clone(&owned));
            let active_pacer = client.pacer.as_ref().map(Arc::clone);
            (prev, active_pacer)
        };
        if let Some(pacer) = active_pacer
            && let Err(err) = pacer.set_event_handle(Arc::clone(&owned))
        {
            eprintln!("uvr-hle-audio: {err}");
            drop(prev);
            return com_hresult(HRESULT_E_FAIL);
        }
        drop(prev);
        com_hresult(HRESULT_S_OK)
    }
}
