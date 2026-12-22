// SPDX-License-Identifier: MIT

use std::io;
use std::mem;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::{Errno, read, write};
use rustix::process::setpriority_process;
use rustix::thread::gettid;
use uvr_actor::{Flow, ReactorBackend, ReactorWaker, ReplySender, SpscProducer, SpscRing};
use uvr_runtime_core::{OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ, RuntimeError};

use crate::backend::pipewire_socket_available;
use crate::error::PipeWireError;
use crate::ffi_abi::{LibraryLoadError, PipeWireLib};
use crate::ffi_stream::{PipeWireStreamHandle, StreamConnectConfig};
use crate::ring::AudioMixRing;
use crate::rt_process::{
    AdaptiveJitterCushion, DEFAULT_QUANTUM_FRAMES, RT_RING_CAPACITY, STEREO_CHANNELS, TaggedFrame,
    increment_atomic_u64, refill_target_frames,
};

const RETRY_INTERVAL: Duration = Duration::from_secs(1);
const AUDIO_THREAD_NICE: i32 = -5;

fn try_boost_audio_thread_priority() {
    if let Err(err) = setpriority_process(Some(gettid()), AUDIO_THREAD_NICE)
        && err != Errno::PERM
        && err != Errno::ACCESS
    {
        eprintln!("uvr-audio-pipewire: failed setting audio reactor priority: {err}");
    }
}

#[derive(Clone)]
pub(crate) struct EventFdWaker {
    fd: Arc<OwnedFd>,
    wake_errors: Arc<AtomicU64>,
}

impl EventFdWaker {
    fn new(fd: Arc<OwnedFd>, wake_errors: Arc<AtomicU64>) -> Self {
        Self { fd, wake_errors }
    }
}

impl ReactorWaker for EventFdWaker {
    fn wake(&self) {
        let one = 1u64.to_ne_bytes();
        match write(&self.fd, &one) {
            Ok(written) => {
                if written != one.len() {
                    increment_atomic_u64(&self.wake_errors);
                }
            }
            Err(Errno::AGAIN) => {}
            Err(_) => {
                increment_atomic_u64(&self.wake_errors);
            }
        }
    }
}

pub(crate) fn pump_ring_into_spsc(
    ring: &mut AudioMixRing,
    mix_buf: &mut Vec<f32>,
    pcm_tx: &mut SpscProducer<TaggedFrame>,
    target_frames: usize,
    flush_epoch: u64,
) -> usize {
    if !ring.has_audio() {
        return 0;
    }
    let in_ring = pcm_tx.len();
    if in_ring >= target_frames {
        return 0;
    }
    let free = pcm_tx.capacity().saturating_sub(in_ring);
    let need = (target_frames - in_ring).min(free);
    if need == 0 {
        return 0;
    }
    let sample_count = need.saturating_mul(STEREO_CHANNELS);
    mix_buf.resize(sample_count, 0.0);
    let mixed_frames = ring.mix_into(&mut mix_buf[..sample_count]);
    let mut pushed = 0usize;
    for frame_idx in 0..mixed_frames {
        let base = frame_idx * STEREO_CHANNELS;
        let frame = TaggedFrame {
            epoch: flush_epoch,
            samples: [mix_buf[base], mix_buf[base + 1]],
        };
        if pcm_tx.push(frame).is_err() {
            break;
        }
        pushed += 1;
    }
    pushed
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetryReason {
    SocketUnavailable,
    ConnectFailed,
    StreamFailed,
}

struct ActiveStream {
    handle: PipeWireStreamHandle,
    pcm_tx: SpscProducer<TaggedFrame>,
    flush_epoch: Arc<AtomicU64>,
    requested_quantum_frames: Arc<AtomicUsize>,
    adaptive_target_frames: Arc<AtomicUsize>,
    underrun_events: Arc<AtomicU64>,
    jitter_cushion: AdaptiveJitterCushion,
}

impl ActiveStream {
    fn target_frames(&self) -> usize {
        self.adaptive_target_frames
            .load(Ordering::Acquire)
            .max(refill_target_frames(
                self.requested_quantum_frames.load(Ordering::Acquire),
            ))
    }

    fn record_pump(&mut self, pushed_frames: usize) {
        let quantum = self.requested_quantum_frames.load(Ordering::Acquire);
        let underruns = self.underrun_events.load(Ordering::Acquire);
        let target = self
            .jitter_cushion
            .update(quantum, underruns, pushed_frames);
        self.adaptive_target_frames.store(target, Ordering::Release);
    }

    fn refresh_target(&mut self) -> usize {
        self.record_pump(0);
        self.adaptive_target_frames.load(Ordering::Acquire)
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

pub(crate) enum PipeWireCommand {
    TryConnect {
        reply: ReplySender<Result<bool, PipeWireError>>,
    },
    SubmitVoice {
        voice_id: u64,
        samples: Vec<f32>,
        reply: ReplySender<Result<(), RuntimeError>>,
    },
    RemoveVoice {
        voice_id: u64,
        reply: ReplySender<()>,
    },
    Flush {
        reply: ReplySender<()>,
    },
}

pub(crate) enum PipeWireReactorEvent {
    Wake,
}

pub(crate) struct PipeWireReactor {
    wake_fd: Arc<OwnedFd>,
    wake_errors: Arc<AtomicU64>,
    wake_armed: Arc<AtomicBool>,
    ring: AudioMixRing,
    transport: TransportState,
    mix_buf: Vec<f32>,
    priority_applied: bool,
}

impl PipeWireReactor {
    pub(crate) fn new(wake_fd: Arc<OwnedFd>) -> Self {
        Self {
            wake_fd,
            wake_errors: Arc::new(AtomicU64::new(0)),
            wake_armed: Arc::new(AtomicBool::new(false)),
            ring: AudioMixRing::new(),
            transport: TransportState::Uninitialized,
            mix_buf: Vec::new(),
            priority_applied: false,
        }
    }

    fn ensure_thread_priority(&mut self) {
        if !self.priority_applied {
            self.priority_applied = true;
            try_boost_audio_thread_priority();
        }
    }

    fn is_active_streaming(&self) -> bool {
        matches!(
            &self.transport,
            TransportState::Active(active)
                if !active.handle.is_failed() && active.handle.is_streaming()
        )
    }

    fn should_attempt_connect(&self, now: Instant) -> bool {
        match &self.transport {
            TransportState::Uninitialized => true,
            TransportState::RetryLater { next_retry, .. } => now >= *next_retry,
            TransportState::Active(active) => active.handle.is_failed(),
            TransportState::SilentFallback => false,
        }
    }

    fn try_connect(&mut self) -> bool {
        let now = Instant::now();
        let prev_reason = match &self.transport {
            TransportState::Active(active) if !active.handle.is_failed() => {
                return active.handle.is_streaming();
            }
            TransportState::Active(_) => {
                let stale = mem::replace(
                    &mut self.transport,
                    TransportState::RetryLater {
                        next_retry: now + RETRY_INTERVAL,
                        reason: RetryReason::StreamFailed,
                    },
                );
                drop(stale);
                return false;
            }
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
            self.transport = TransportState::RetryLater {
                next_retry: now + RETRY_INTERVAL,
                reason: RetryReason::SocketUnavailable,
            };
            return false;
        }

        let suppress_error_log = prev_reason == Some(RetryReason::StreamFailed);
        let connect_res = PipeWireLib::load()
            .map_err(LibraryLoadError::into_pipewire_error)
            .and_then(|lib| {
                let (pcm_tx, consumer) = SpscRing::<TaggedFrame>::channel(RT_RING_CAPACITY);
                let flush_epoch = Arc::new(AtomicU64::new(0));
                let requested_quantum_frames = Arc::new(AtomicUsize::new(DEFAULT_QUANTUM_FRAMES));
                let adaptive_target_frames = Arc::new(AtomicUsize::new(refill_target_frames(
                    DEFAULT_QUANTUM_FRAMES,
                )));
                let underrun_events = Arc::new(AtomicU64::new(0));
                let handle = PipeWireStreamHandle::connect(StreamConnectConfig {
                    lib,
                    consumer,
                    flush_epoch: Arc::clone(&flush_epoch),
                    requested_quantum_frames: Arc::clone(&requested_quantum_frames),
                    adaptive_target_frames: Arc::clone(&adaptive_target_frames),
                    underrun_events: Arc::clone(&underrun_events),
                    wake_armed: Arc::clone(&self.wake_armed),
                    wake: EventFdWaker::new(
                        Arc::clone(&self.wake_fd),
                        Arc::clone(&self.wake_errors),
                    ),
                    suppress_error_log,
                })?;
                Ok(ActiveStream {
                    handle,
                    pcm_tx,
                    flush_epoch,
                    requested_quantum_frames,
                    adaptive_target_frames,
                    underrun_events,
                    jitter_cushion: AdaptiveJitterCushion::new(),
                })
            });

        match connect_res {
            Ok(active) => {
                let streaming = active.handle.is_streaming();
                if !suppress_error_log {
                    eprintln!(
                        "uvr-audio-pipewire: initiated PipeWire playback stream connection ({OUTPUT_SAMPLE_RATE_HZ} Hz {OUTPUT_CHANNELS}ch f32)"
                    );
                }
                self.transport = TransportState::Active(Box::new(active));
                streaming
            }
            Err(err) if err.is_permanent_library_error() => {
                eprintln!(
                    "uvr-audio-pipewire: falling back permanently to silent audio drain: {err}"
                );
                self.transport = TransportState::SilentFallback;
                false
            }
            Err(err) => {
                if prev_reason != Some(RetryReason::ConnectFailed) {
                    eprintln!(
                        "uvr-audio-pipewire: PipeWire stream connect failed ({err}); using silent audio drain and retrying"
                    );
                }
                self.transport = TransportState::RetryLater {
                    next_retry: now + RETRY_INTERVAL,
                    reason: RetryReason::ConnectFailed,
                };
                false
            }
        }
    }

    fn should_arm_rt_wake(&self) -> bool {
        self.is_active_streaming() && self.ring.has_audio()
    }

    fn needs_rt_pump(&self) -> bool {
        if !self.ring.has_audio() {
            return false;
        }
        match &self.transport {
            TransportState::Active(active)
                if !active.handle.is_failed() && active.handle.is_streaming() =>
            {
                active.pcm_tx.len() < active.target_frames()
            }
            _ => false,
        }
    }

    fn pump_rt_ring(&mut self) {
        if let TransportState::Active(active) = &self.transport
            && active.handle.is_failed()
        {
            let stale = mem::replace(
                &mut self.transport,
                TransportState::RetryLater {
                    next_retry: Instant::now() + RETRY_INTERVAL,
                    reason: RetryReason::StreamFailed,
                },
            );
            drop(stale);
            return;
        }
        let TransportState::Active(active) = &mut self.transport else {
            return;
        };
        if !active.handle.is_streaming() {
            return;
        }
        let target = active.refresh_target();
        let epoch = active.flush_epoch.load(Ordering::Relaxed);
        let pushed = pump_ring_into_spsc(
            &mut self.ring,
            &mut self.mix_buf,
            &mut active.pcm_tx,
            target,
            epoch,
        );
        if pushed > 0 {
            active.record_pump(pushed);
            self.ring.reset_silent_clock(Instant::now());
        }
    }
}

impl ReactorBackend for PipeWireReactor {
    type Command = PipeWireCommand;
    type Event = PipeWireReactorEvent;
    type Error = io::Error;
    type Waker = EventFdWaker;

    fn waker(&self) -> Self::Waker {
        EventFdWaker::new(Arc::clone(&self.wake_fd), Arc::clone(&self.wake_errors))
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        self.ensure_thread_priority();
        match command {
            PipeWireCommand::TryConnect { reply } => {
                let streaming = self.try_connect();
                reply.send(Ok(streaming));
            }
            PipeWireCommand::SubmitVoice {
                voice_id,
                samples,
                reply,
            } => {
                let now = Instant::now();
                if self.is_active_streaming() {
                    self.ring.reset_silent_clock(now);
                } else {
                    self.ring.drain_silent_clock(now);
                }
                self.ring
                    .push_sanitized_voice_stereo_f32(voice_id, &samples);
                reply.send(Ok(()));
            }
            PipeWireCommand::RemoveVoice { voice_id, reply } => {
                self.ring.remove_voice(voice_id);
                reply.send(());
            }
            PipeWireCommand::Flush { reply } => {
                self.ring.flush();
                if let TransportState::Active(active) = &self.transport {
                    let next_epoch = active.flush_epoch.load(Ordering::Relaxed).wrapping_add(1);
                    active.flush_epoch.store(next_epoch, Ordering::Release);
                }
                reply.send(());
            }
        }
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        self.ensure_thread_priority();
        let now = Instant::now();
        if self.ring.has_audio() && self.should_attempt_connect(now) {
            let connected = self.try_connect();
            if connected {
                self.ring.reset_silent_clock(Instant::now());
            }
        }
        self.pump_rt_ring();
        if self.should_arm_rt_wake() {
            self.wake_armed.store(true, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            if self.needs_rt_pump() {
                self.wake_armed.store(false, Ordering::Release);
                events.push(PipeWireReactorEvent::Wake);
                return Ok(());
            }
        } else {
            self.wake_armed.store(false, Ordering::Release);
        }

        let mut fds = [PollFd::new(&self.wake_fd, PollFlags::IN)];
        let ready = poll(&mut fds, None).map_err(io::Error::from)?;
        self.wake_armed.store(false, Ordering::Release);
        if ready > 0 {
            let mut counter = [0u8; 8];
            loop {
                match read(&self.wake_fd, &mut counter) {
                    Ok(bytes) if bytes > 0 => {}
                    Ok(_) | Err(Errno::AGAIN) => break,
                    Err(Errno::INTR) => {}
                    Err(err) => return Err(io::Error::from(err)),
                }
            }
            events.push(PipeWireReactorEvent::Wake);
        }
        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        match event {
            PipeWireReactorEvent::Wake => self.pump_rt_ring(),
        }
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        if error.kind() == io::ErrorKind::Interrupted {
            Flow::Continue
        } else {
            eprintln!("uvr-audio-pipewire: control reactor poll failed: {error}");
            Flow::Stop
        }
    }

    fn on_stop(&mut self) {
        self.wake_armed.store(false, Ordering::Release);
        self.transport = TransportState::SilentFallback;
        self.ring.flush();
    }
}
