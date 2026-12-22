// SPDX-License-Identifier: MIT

use std::io;
use std::time::{Duration, Instant};

use uvr_actor::WeakReactorHandle;
use uvr_runtime_core::{AudioDemandListener, AudioPacing};

use crate::reactor_wake::EventFdWaker;

pub(crate) const MAX_CATCHUP_QUANTA: u32 = 4;

#[must_use]
pub(crate) fn advance_periodic_deadline(
    target: Instant,
    fired_at: Instant,
    period: Duration,
    max_catchup_quanta: u32,
) -> Instant {
    let candidate = target + period;
    let max_lag = period.saturating_mul(max_catchup_quanta);
    if fired_at.saturating_duration_since(candidate) > max_lag {
        fired_at + period
    } else {
        candidate
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DemandSignal {
    QuantumRequested,
    QuantumReissued,
    PacingChanged(AudioPacing),
}

pub(crate) struct DemandRelay<C> {
    reactor: WeakReactorHandle<C>,
}

impl<C> DemandRelay<C>
where
    C: From<DemandSignal> + Send + 'static,
{
    #[must_use]
    pub(crate) const fn new(reactor: WeakReactorHandle<C>) -> Self {
        Self { reactor }
    }

    fn relay(&self, signal: DemandSignal) {
        if let Err(err) = self.reactor.tell(C::from(signal)) {
            eprintln!("uvr-hle-audio: audio demand reached a stopped reactor: {err}");
        }
    }
}

impl<C> AudioDemandListener for DemandRelay<C>
where
    C: From<DemandSignal> + Send + 'static,
{
    fn request_quantum(&self) {
        self.relay(DemandSignal::QuantumRequested);
    }

    fn reissue_quantum(&self) {
        self.relay(DemandSignal::QuantumReissued);
    }

    fn pacing_changed(&self, pacing: AudioPacing) {
        self.relay(DemandSignal::PacingChanged(pacing));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CadenceStep {
    TickDue,
    TickAt(Instant),
    AwaitDemand,
}

pub(crate) struct QuantumCadence {
    period: Duration,
    pacing: AudioPacing,
    quantum_requested: bool,
    next_tick: Option<Instant>,
}

impl QuantumCadence {
    #[must_use]
    pub(crate) const fn new(period: Duration) -> Self {
        Self {
            period,
            pacing: AudioPacing::MonotonicFallback,
            quantum_requested: false,
            next_tick: None,
        }
    }

    #[must_use]
    pub(crate) const fn pacing(&self) -> AudioPacing {
        self.pacing
    }

    pub(crate) const fn reset(&mut self) {
        self.pacing = AudioPacing::MonotonicFallback;
        self.quantum_requested = false;
        self.next_tick = None;
    }

    pub(crate) fn apply(&mut self, signal: DemandSignal) {
        match signal {
            DemandSignal::QuantumRequested => self.quantum_requested = true,
            DemandSignal::QuantumReissued => {}
            DemandSignal::PacingChanged(pacing) => {
                self.reset();
                self.pacing = pacing;
            }
        }
    }

    pub(crate) fn next_step(&mut self, now: Instant) -> CadenceStep {
        match self.pacing {
            AudioPacing::DeviceDemand if self.quantum_requested => CadenceStep::TickDue,
            AudioPacing::DeviceDemand => CadenceStep::AwaitDemand,
            AudioPacing::MonotonicFallback => {
                let deadline = *self.next_tick.get_or_insert(now + self.period);
                if now >= deadline {
                    CadenceStep::TickDue
                } else {
                    CadenceStep::TickAt(deadline)
                }
            }
        }
    }

    pub(crate) fn wait_for_tick(&mut self, waker: &EventFdWaker) -> Result<bool, io::Error> {
        match self.next_step(Instant::now()) {
            CadenceStep::TickDue => Ok(true),
            CadenceStep::AwaitDemand => waker.wait_until(None).map(|_| false),
            CadenceStep::TickAt(deadline) => waker
                .wait_until(Some(deadline))
                .map(|_| Instant::now() >= deadline),
        }
    }

    pub(crate) fn complete_tick(&mut self, fired_at: Instant) {
        self.quantum_requested = false;
        self.next_tick = match self.pacing {
            AudioPacing::DeviceDemand => None,
            AudioPacing::MonotonicFallback => Some(advance_periodic_deadline(
                self.next_tick.unwrap_or(fired_at),
                fired_at,
                self.period,
                MAX_CATCHUP_QUANTA,
            )),
        };
    }
}
