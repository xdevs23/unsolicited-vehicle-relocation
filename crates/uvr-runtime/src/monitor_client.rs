// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use uvr_actor::{DrainQueue, DrainReceiver, WeakReactorHandle};

use crate::guest_clock::GuestClockCounters;
use crate::monitor_actor::MonitorCmd;
use crate::monitor_audio::AudioGauges;
use crate::monitor_metrics::{
    CounterTotals, DxCounters, IoCounters, MetricsSnapshot, MissingApiEntryJson,
    MonitorMetricsInput, RateBaseline, assemble_metrics_snapshot,
};
use crate::reactor_wake::EventFdWaker;

const DX_TRACE_CHANNEL_CAPACITY: NonZeroUsize = NonZeroUsize::MIN.saturating_add(255);

pub(crate) struct DxTraceGuard {
    actor: WeakReactorHandle<MonitorCmd>,
    id: u64,
}

impl Drop for DxTraceGuard {
    fn drop(&mut self) {
        if let Some(actor) = self.actor.upgrade()
            && let Err(err) =
                actor.ask(|reply| MonitorCmd::UnsubscribeDxTrace { id: self.id, reply })
        {
            eprintln!("uvr-runtime: failed unsubscribing dx trace: {err}");
        }
    }
}

#[derive(Clone)]
pub(crate) struct MonitorClientHandle {
    started_at: Instant,
    dx: Arc<DxCounters>,
    io: Arc<IoCounters>,
    audio: Arc<AudioGauges>,
    guest_clock: Arc<GuestClockCounters>,
    next_subscriber_id: Arc<AtomicU64>,
    actor: Option<WeakReactorHandle<MonitorCmd>>,
}

impl MonitorClientHandle {
    #[must_use]
    pub(crate) fn new(
        started_at: Instant,
        dx: Arc<DxCounters>,
        io: Arc<IoCounters>,
        actor: Option<WeakReactorHandle<MonitorCmd>>,
    ) -> Self {
        Self {
            started_at,
            dx,
            io,
            audio: Arc::new(AudioGauges::default()),
            guest_clock: Arc::new(GuestClockCounters::default()),
            next_subscriber_id: Arc::new(AtomicU64::new(1)),
            actor,
        }
    }

    #[must_use]
    pub(crate) fn elapsed_ms(&self) -> u64 {
        self.elapsed_ms_at(Instant::now())
    }

    #[must_use]
    pub(crate) fn elapsed_ms_at(&self, now: Instant) -> u64 {
        u64::try_from(now.saturating_duration_since(self.started_at).as_millis())
            .unwrap_or(u64::MAX)
    }

    pub(crate) fn dx(&self) -> &DxCounters {
        &self.dx
    }

    pub(crate) fn io(&self) -> &IoCounters {
        &self.io
    }

    pub(crate) fn audio(&self) -> &AudioGauges {
        &self.audio
    }

    #[must_use]
    pub(crate) fn guest_clock_counters(&self) -> Arc<GuestClockCounters> {
        Arc::clone(&self.guest_clock)
    }

    #[must_use]
    pub(crate) fn totals_at(&self, now: Instant) -> CounterTotals {
        CounterTotals {
            t_ms: self.elapsed_ms_at(now),
            dx: self.dx.snapshot(),
            io: self.io.snapshot(),
            audio: self.audio.snapshot(),
            guest_clock: self.guest_clock.snapshot(),
            dx_trace_dropped: self.dx.trace_dropped(),
        }
    }

    #[must_use]
    pub(crate) fn phase_counters(&self) -> (Arc<DxCounters>, Arc<IoCounters>) {
        (Arc::clone(&self.dx), Arc::clone(&self.io))
    }

    pub(crate) fn add_socket_client(&self) {
        if let Some(actor) = self.actor.as_ref().and_then(WeakReactorHandle::upgrade)
            && let Err(err) = actor.ask(|reply| MonitorCmd::AddSocketClient { reply })
        {
            eprintln!("uvr-runtime: failed registering monitor socket client: {err}");
        }
    }

    pub(crate) fn remove_socket_client(&self) {
        if let Some(actor) = self.actor.as_ref().and_then(WeakReactorHandle::upgrade)
            && let Err(err) = actor.ask(|reply| MonitorCmd::RemoveSocketClient { reply })
        {
            eprintln!("uvr-runtime: failed unregistering monitor socket client: {err}");
        }
    }

    pub(crate) fn subscribe_dx_trace(
        &self,
        waker: EventFdWaker,
    ) -> Option<(DxTraceGuard, DrainReceiver<Arc<str>>)> {
        let weak = self.actor.as_ref()?;
        let actor = weak.upgrade()?;
        let id = self.next_subscriber_id.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = DrainQueue::channel(DX_TRACE_CHANNEL_CAPACITY);
        if let Err(err) = actor.ask(|reply| MonitorCmd::SubscribeDxTrace {
            id,
            sender,
            waker,
            reply,
        }) {
            eprintln!("uvr-runtime: failed subscribing dx trace: {err}");
            return None;
        }
        Some((
            DxTraceGuard {
                actor: weak.clone(),
                id,
            },
            receiver,
        ))
    }

    #[must_use]
    pub(crate) fn missing_apis_snapshot(&self) -> Option<Vec<MissingApiEntryJson>> {
        let actor = self.actor.as_ref().and_then(WeakReactorHandle::upgrade)?;
        match actor.ask(|reply| MonitorCmd::MissingApisSnapshot { reply }) {
            Ok(entries) => Some(entries),
            Err(err) => {
                eprintln!("uvr-runtime: failed querying missing APIs snapshot: {err}");
                None
            }
        }
    }

    #[must_use]
    pub(crate) fn build_metrics_snapshot(
        &self,
        baseline: &mut Option<RateBaseline>,
    ) -> Option<MetricsSnapshot> {
        let actor = self.actor.as_ref().and_then(WeakReactorHandle::upgrade)?;
        let (recent_files, missing_api_unique, missing_api_total) =
            match actor.ask(|reply| MonitorCmd::SnapshotRecentAndMissing { reply }) {
                Ok(data) => data,
                Err(err) => {
                    eprintln!("uvr-runtime: failed querying metrics snapshot: {err}");
                    return None;
                }
            };
        Some(assemble_metrics_snapshot(
            MonitorMetricsInput {
                totals: self.totals_at(Instant::now()),
                recent_files,
                missing_api_unique,
                missing_api_total,
            },
            baseline,
        ))
    }
}
