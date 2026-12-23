// SPDX-License-Identifier: MIT

use std::io;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::time::Instant;

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::io::{Errno, read, write};
use uvr_actor::{Flow, ReactorBackend, ReactorWaker, ReplySender, ThreadSchedulingClass};
use uvr_runtime_core::{AudioDemandSource, AudioPacing, RuntimeError, TelemetrySink};

use crate::error::PipeWireError;
use crate::feeder::{MixFeeder, RingFeed};
use crate::rt_process::increment_atomic_u64;
use crate::transport::PipeWireTransport;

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

pub(crate) enum PipeWireCommand {
    TryConnect {
        reply: ReplySender<Result<bool, PipeWireError>>,
    },
    SubmitQuantum {
        source_id: u64,
        voices: Vec<(u64, Vec<f32>)>,
        reply: ReplySender<Result<(), RuntimeError>>,
    },
    RemoveVoice {
        voice_id: u64,
        reply: ReplySender<()>,
    },
    AttachDemandSource {
        source: AudioDemandSource,
        reply: ReplySender<()>,
    },
    DetachDemandSource {
        source_id: u64,
        reply: ReplySender<()>,
    },
    ActivateStream {
        source_id: u64,
        reply: ReplySender<()>,
    },
    DeactivateStream {
        source_id: u64,
        reply: ReplySender<()>,
    },
    AttachTelemetry {
        sink: Arc<dyn TelemetrySink>,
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
    feeder: MixFeeder,
    transport: PipeWireTransport,
    telemetry: Option<Arc<dyn TelemetrySink>>,
}

impl PipeWireReactor {
    pub(crate) fn new(wake_fd: Arc<OwnedFd>) -> Self {
        Self {
            wake_fd,
            wake_errors: Arc::new(AtomicU64::new(0)),
            wake_armed: Arc::new(AtomicBool::new(false)),
            feeder: MixFeeder::new(),
            transport: PipeWireTransport::new(),
            telemetry: None,
        }
    }

    fn try_connect(&mut self) -> bool {
        let initial_target_frames = self.feeder.initial_target_frames();
        let wake = self.waker();
        self.transport
            .try_connect(initial_target_frames, &self.wake_armed, wake)
    }

    fn service_stream(&mut self) {
        self.transport.retire_failed_stream();
        let now = Instant::now();
        if let Some(feed) = self.transport.streaming_feed() {
            self.feeder.set_pacing(AudioPacing::DeviceDemand);
            if self.feeder.service(feed, now) > 0 {
                self.feeder.ring.reset_silent_clock(now);
            }
        } else {
            self.feeder.set_pacing(AudioPacing::MonotonicFallback);
        }
        self.publish_telemetry();
    }

    fn publish_telemetry(&self) {
        if let Some(sink) = self.telemetry.as_deref() {
            self.feeder
                .publish_telemetry(sink, self.transport.feed(), self.transport.underruns());
        }
    }

    fn submit_quantum(&mut self, source_id: u64, voices: &[(u64, Vec<f32>)]) {
        let now = Instant::now();
        if self.transport.is_streaming() {
            self.feeder.ring.reset_silent_clock(now);
        } else {
            self.feeder.ring.drain_silent_clock(now);
        }
        let device_clock = self
            .transport
            .feed()
            .map_or(0, |feed| feed.meters.device_frames.load(Ordering::Acquire));
        self.feeder.submit(source_id, voices, now, device_clock);
    }

    fn time_until_next_service(&self) -> Option<Timespec> {
        let deadline = self.feeder.next_service_deadline()?;
        Timespec::try_from(deadline.saturating_duration_since(Instant::now())).ok()
    }

    fn flush(&mut self) {
        self.feeder.flush();
        if let Some(feed) = self.transport.feed() {
            feed.meters.begin_flush();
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

    fn scheduling_class(&self) -> ThreadSchedulingClass {
        ThreadSchedulingClass::Realtime
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        match command {
            PipeWireCommand::TryConnect { reply } => {
                let streaming = self.try_connect();
                reply.send(Ok(streaming));
            }
            PipeWireCommand::SubmitQuantum {
                source_id,
                voices,
                reply,
            } => {
                self.submit_quantum(source_id, &voices);
                reply.send(Ok(()));
            }
            PipeWireCommand::RemoveVoice { voice_id, reply } => {
                self.feeder.ring.remove_voice(voice_id);
                self.feeder.deactivate_stream(voice_id);
                reply.send(());
            }
            PipeWireCommand::AttachDemandSource { source, reply } => {
                self.feeder.attach_source(source);
                reply.send(());
            }
            PipeWireCommand::DetachDemandSource { source_id, reply } => {
                self.feeder.detach_source(source_id);
                reply.send(());
            }
            PipeWireCommand::ActivateStream { source_id, reply } => {
                self.feeder.activate_stream(source_id);
                reply.send(());
            }
            PipeWireCommand::DeactivateStream { source_id, reply } => {
                self.feeder.deactivate_stream(source_id);
                reply.send(());
            }
            PipeWireCommand::AttachTelemetry { sink } => self.telemetry = Some(sink),
            PipeWireCommand::Flush { reply } => {
                self.flush();
                reply.send(());
            }
        }
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        let now = Instant::now();
        if self.feeder.wants_output()
            && self.transport.should_attempt_connect(now)
            && self.try_connect()
        {
            self.feeder.ring.reset_silent_clock(Instant::now());
        }
        self.service_stream();
        let arm = self.transport.is_streaming() && self.feeder.wants_output();
        self.wake_armed.store(arm, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        if arm
            && self
                .transport
                .feed()
                .is_some_and(RingFeed::has_unserviced_playback)
        {
            self.wake_armed.store(false, Ordering::Release);
            events.push(PipeWireReactorEvent::Wake);
            return Ok(());
        }

        let mut fds = [PollFd::new(&self.wake_fd, PollFlags::IN)];
        let ready =
            poll(&mut fds, self.time_until_next_service().as_ref()).map_err(io::Error::from)?;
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
            PipeWireReactorEvent::Wake => self.service_stream(),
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
        self.feeder.detach_all_sources();
        self.transport.retire();
        self.feeder.ring.flush();
    }
}
