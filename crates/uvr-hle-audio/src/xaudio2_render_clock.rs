// SPDX-License-Identifier: MIT

use std::time::{Duration, Instant};

use uvr_runtime_core::AudioPacing;

use crate::xaudio2_actor::{
    XAudio2Command, XAudio2RoutingCommand, XAudio2SourceCommand, XAudio2VoiceCommand,
};

enum ClockSource {
    Monotonic { resumed_at: Instant },
    Demand,
}

struct ClockAnchor {
    rendered_to: Instant,
    source: ClockSource,
}

pub(crate) struct RenderClock {
    quantum: Duration,
    anchor: Option<ClockAnchor>,
}

impl RenderClock {
    #[must_use]
    pub(crate) const fn new(quantum: Duration) -> Self {
        Self {
            quantum,
            anchor: None,
        }
    }

    #[must_use]
    pub(crate) fn resolve(&self, now: Instant) -> Instant {
        match &self.anchor {
            None => now,
            Some(ClockAnchor {
                rendered_to,
                source: ClockSource::Monotonic { resumed_at },
            }) => *rendered_to + now.saturating_duration_since(*resumed_at),
            Some(ClockAnchor {
                rendered_to,
                source: ClockSource::Demand,
            }) => *rendered_to,
        }
    }

    pub(crate) fn set_pacing(&mut self, pacing: AudioPacing, now: Instant) {
        self.anchor = Some(ClockAnchor {
            rendered_to: self.resolve(now),
            source: match pacing {
                AudioPacing::MonotonicFallback => ClockSource::Monotonic { resumed_at: now },
                AudioPacing::DeviceDemand => ClockSource::Demand,
            },
        });
    }

    pub(crate) fn begin_pump(&mut self) {
        if let Some(ClockAnchor {
            rendered_to,
            source: ClockSource::Demand,
        }) = &mut self.anchor
        {
            *rendered_to += self.quantum;
        }
    }
}

impl XAudio2Command {
    pub(crate) const fn render_instant_mut(&mut self) -> Option<&mut Instant> {
        match self {
            Self::SetEngineRunning { now, .. }
            | Self::PumpActiveVoices { now, .. }
            | Self::Voice(
                XAudio2VoiceCommand::SetVolume { now, .. }
                | XAudio2VoiceCommand::SetChannelVolumes { now, .. },
            )
            | Self::Routing(
                XAudio2RoutingCommand::SetOutputMatrix { now, .. }
                | XAudio2RoutingCommand::SetOutputVoices { now, .. }
                | XAudio2RoutingCommand::SetFilter { now, .. },
            )
            | Self::Source(
                XAudio2SourceCommand::SetFrequencyRatio { now, .. }
                | XAudio2SourceCommand::SetStarted { now, .. }
                | XAudio2SourceCommand::Flush { now, .. }
                | XAudio2SourceCommand::ExitLoop { now, .. }
                | XAudio2SourceCommand::GetState { now, .. }
                | XAudio2SourceCommand::SetSampleRate { now, .. }
                | XAudio2SourceCommand::SubmitBuffer { now, .. },
            ) => Some(now),
            _ => None,
        }
    }
}
