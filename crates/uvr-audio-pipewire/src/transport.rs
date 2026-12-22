// SPDX-License-Identifier: MIT

use std::mem;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use uvr_actor::SpscRing;
use uvr_runtime_core::{OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

use crate::backend::pipewire_socket_available;
use crate::error::PipeWireError;
use crate::feeder::RingFeed;
use crate::ffi_abi::{LibraryLoadError, PipeWireLib};
use crate::ffi_stream::{PipeWireStreamHandle, StreamConnectConfig};
use crate::meters::StreamMeters;
use crate::reactor::EventFdWaker;
use crate::rt_process::{RT_RING_CAPACITY, TaggedFrame};

const RETRY_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetryReason {
    SocketUnavailable,
    ConnectFailed,
    StreamFailed,
}

struct ActiveStream {
    handle: PipeWireStreamHandle,
    feed: RingFeed,
}

impl ActiveStream {
    fn connect(
        lib: PipeWireLib,
        initial_target_frames: usize,
        wake_armed: Arc<AtomicBool>,
        wake: EventFdWaker,
        suppress_error_log: bool,
    ) -> Result<Self, PipeWireError> {
        let (pcm_tx, consumer) = SpscRing::<TaggedFrame>::channel(RT_RING_CAPACITY);
        let meters = Arc::new(StreamMeters::new(initial_target_frames));
        let handle = PipeWireStreamHandle::connect(StreamConnectConfig {
            lib,
            consumer,
            meters: Arc::clone(&meters),
            wake_armed,
            wake,
            suppress_error_log,
        })?;
        Ok(Self {
            handle,
            feed: RingFeed::new(pcm_tx, meters),
        })
    }
}

enum TransportState {
    Uninitialized,
    Active(Box<ActiveStream>),
    RetryLater {
        next_retry: Instant,
        reason: RetryReason,
    },
    SilentFallback,
}

pub(crate) struct PipeWireTransport {
    state: TransportState,
    retired_underruns: u64,
}

impl PipeWireTransport {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            state: TransportState::Uninitialized,
            retired_underruns: 0,
        }
    }

    #[must_use]
    pub(crate) fn feed(&self) -> Option<&RingFeed> {
        match &self.state {
            TransportState::Active(active) => Some(&active.feed),
            _ => None,
        }
    }

    pub(crate) fn streaming_feed(&mut self) -> Option<&mut RingFeed> {
        match &mut self.state {
            TransportState::Active(active)
                if !active.handle.is_failed() && active.handle.is_streaming() =>
            {
                Some(&mut active.feed)
            }
            _ => None,
        }
    }

    #[must_use]
    pub(crate) fn is_streaming(&self) -> bool {
        matches!(
            &self.state,
            TransportState::Active(active)
                if !active.handle.is_failed() && active.handle.is_streaming()
        )
    }

    #[must_use]
    pub(crate) fn underruns(&self) -> u64 {
        let current = self.feed().map_or(0, |feed| {
            feed.meters.underrun_events.load(Ordering::Acquire)
        });
        self.retired_underruns.saturating_add(current)
    }

    pub(crate) fn should_attempt_connect(&self, now: Instant) -> bool {
        match &self.state {
            TransportState::Uninitialized => true,
            TransportState::RetryLater { next_retry, .. } => now >= *next_retry,
            TransportState::Active(active) => active.handle.is_failed(),
            TransportState::SilentFallback => false,
        }
    }

    pub(crate) fn retire(&mut self) {
        self.replace_active(TransportState::SilentFallback);
    }

    pub(crate) fn retire_failed_stream(&mut self) {
        if let TransportState::Active(active) = &self.state
            && active.handle.is_failed()
        {
            self.replace_active(TransportState::RetryLater {
                next_retry: Instant::now() + RETRY_INTERVAL,
                reason: RetryReason::StreamFailed,
            });
        }
    }

    fn replace_active(&mut self, next: TransportState) {
        self.retired_underruns = self.underruns();
        drop(mem::replace(&mut self.state, next));
    }

    pub(crate) fn try_connect(
        &mut self,
        initial_target_frames: usize,
        wake_armed: &Arc<AtomicBool>,
        wake: EventFdWaker,
    ) -> bool {
        self.retire_failed_stream();
        let now = Instant::now();
        let prev_reason = match &self.state {
            TransportState::Active(active) => return active.handle.is_streaming(),
            TransportState::RetryLater { next_retry, .. } if now < *next_retry => return false,
            TransportState::RetryLater { reason, .. } => Some(*reason),
            TransportState::SilentFallback => return false,
            TransportState::Uninitialized => None,
        };

        if !pipewire_socket_available() {
            if prev_reason != Some(RetryReason::SocketUnavailable) {
                eprintln!(
                    "uvr-audio-pipewire: PipeWire socket not found; using silent audio drain and retrying"
                );
            }
            self.state = TransportState::RetryLater {
                next_retry: now + RETRY_INTERVAL,
                reason: RetryReason::SocketUnavailable,
            };
            return false;
        }

        let suppress_error_log = prev_reason == Some(RetryReason::StreamFailed);
        let connect_res = PipeWireLib::load()
            .map_err(LibraryLoadError::into_pipewire_error)
            .and_then(|lib| {
                ActiveStream::connect(
                    lib,
                    initial_target_frames,
                    Arc::clone(wake_armed),
                    wake,
                    suppress_error_log,
                )
            });

        match connect_res {
            Ok(active) => {
                let streaming = active.handle.is_streaming();
                if !suppress_error_log {
                    eprintln!(
                        "uvr-audio-pipewire: initiated PipeWire playback stream connection ({OUTPUT_SAMPLE_RATE_HZ} Hz {OUTPUT_CHANNELS}ch f32)"
                    );
                }
                self.state = TransportState::Active(Box::new(active));
                streaming
            }
            Err(err) if err.is_permanent_library_error() => {
                eprintln!(
                    "uvr-audio-pipewire: falling back permanently to silent audio drain: {err}"
                );
                self.state = TransportState::SilentFallback;
                false
            }
            Err(err) => {
                if prev_reason != Some(RetryReason::ConnectFailed) {
                    eprintln!(
                        "uvr-audio-pipewire: PipeWire stream connect failed ({err}); using silent audio drain and retrying"
                    );
                }
                self.state = TransportState::RetryLater {
                    next_retry: now + RETRY_INTERVAL,
                    reason: RetryReason::ConnectFailed,
                };
                false
            }
        }
    }
}
