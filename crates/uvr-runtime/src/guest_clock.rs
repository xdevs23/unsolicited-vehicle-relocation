// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use rustix::time::{ClockId, clock_gettime};
use serde::Serialize;
use uvr_actor::{ConsistentCell, OnceInit};
use uvr_bridge_abi::{
    GUEST_CLOCK_TICKS_PER_MILLISECOND, GUEST_CLOCK_TICKS_PER_SECOND, GuestClockBlock,
    GuestClockStall,
};
use uvr_registry_core::{LayerStore, RegistryError};
use uvr_runtime_core::{GuestClock, GuestClockConsumerSlot, GuestClockStallReason};

use crate::bridge_guest_clock::stall_clock_enabled_from_env;

const NANOSECONDS_PER_TICK: u64 = 1_000_000_000 / GUEST_CLOCK_TICKS_PER_SECOND;

pub(crate) struct CarrierGuestClock {
    block: OnceInit<ConsistentCell<Option<&'static GuestClockBlock>>>,
}

impl CarrierGuestClock {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            block: OnceInit::new(),
        }
    }

    #[must_use]
    pub(crate) fn get(&self) -> Option<&'static GuestClockBlock> {
        self.block.get().and_then(|cell| *cell.read())
    }

    #[must_use]
    pub(crate) fn is_dilation_available(&self, dilation_enabled: bool) -> bool {
        dilation_enabled && self.get().is_none()
    }

    #[must_use]
    pub(crate) fn register(&self, block: &'static GuestClockBlock, dilation_enabled: bool) -> bool {
        let cell = self.block.get_or_init(|| ConsistentCell::new(None));
        cell.modify(|current| {
            if !dilation_enabled {
                return (None, false);
            }
            match *current {
                Some(existing) => (Some(existing), std::ptr::eq(existing, block)),
                None => (Some(block), true),
            }
        })
    }

    pub(crate) fn clear(&self) {
        if let Some(cell) = self.block.get() {
            cell.modify(|_| (None, ()));
        }
    }
}

pub(crate) static CARRIER_GUEST_CLOCK: CarrierGuestClock = CarrierGuestClock::new();

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct GuestClockTotals {
    pub(crate) compile_stall_ms: u64,
    pub(crate) guest_clock_withheld_ms: u64,
}

#[derive(Clone, Copy)]
struct ActiveStall {
    started_raw: u64,
    dilated: bool,
    sample_raw_ticks: fn() -> u64,
}

#[derive(Clone, Copy, Default)]
struct GuestClockStatsState {
    compile_stall_ticks: u64,
    withheld_ticks: u64,
    active_stall: Option<ActiveStall>,
}

pub(crate) struct GuestClockCounters {
    state: ConsistentCell<GuestClockStatsState>,
}

impl Default for GuestClockCounters {
    fn default() -> Self {
        Self {
            state: ConsistentCell::new(GuestClockStatsState::default()),
        }
    }
}

impl GuestClockCounters {
    #[must_use]
    pub(crate) fn snapshot(&self) -> GuestClockTotals {
        let state = *self.state.read();
        let (compile_stall_ticks, withheld_ticks) = match state.active_stall {
            Some(active) => {
                let now = (active.sample_raw_ticks)();
                let live = GuestClockStall::from_elapsed(now.saturating_sub(active.started_raw));
                let compile = state.compile_stall_ticks.saturating_add(live.elapsed_ticks);
                let withheld = if active.dilated {
                    state.withheld_ticks.saturating_add(live.withheld_ticks)
                } else {
                    state.withheld_ticks
                };
                (compile, withheld)
            }
            None => (state.compile_stall_ticks, state.withheld_ticks),
        };
        GuestClockTotals {
            compile_stall_ms: compile_stall_ticks / GUEST_CLOCK_TICKS_PER_MILLISECOND,
            guest_clock_withheld_ms: withheld_ticks / GUEST_CLOCK_TICKS_PER_MILLISECOND,
        }
    }
}

enum StallTimeline {
    Dilated(&'static GuestClockBlock),
    RealTime(GuestClockBlock),
}

pub(crate) struct RuntimeGuestClock {
    timeline: StallTimeline,
    counters: Arc<GuestClockCounters>,
    sample_raw_ticks: fn() -> u64,
}

impl RuntimeGuestClock {
    #[must_use]
    pub(crate) fn new(
        carrier: &CarrierGuestClock,
        dilation_enabled: bool,
        counters: Arc<GuestClockCounters>,
        sample_raw_ticks: fn() -> u64,
    ) -> Self {
        let timeline = if dilation_enabled {
            match carrier.get() {
                Some(block) => StallTimeline::Dilated(block),
                None => StallTimeline::RealTime(GuestClockBlock::new()),
            }
        } else {
            StallTimeline::RealTime(GuestClockBlock::new())
        };
        Self {
            timeline,
            counters,
            sample_raw_ticks,
        }
    }

    const fn block(&self) -> &GuestClockBlock {
        match &self.timeline {
            StallTimeline::Dilated(block) => block,
            StallTimeline::RealTime(block) => block,
        }
    }

    const fn is_dilated(&self) -> bool {
        matches!(self.timeline, StallTimeline::Dilated(_))
    }
}

impl GuestClock for RuntimeGuestClock {
    fn enter_stall(&self, reason: GuestClockStallReason) {
        match reason {
            GuestClockStallReason::PipelineCompile => {
                self.counters.state.modify(|current| {
                    let mut next = *current;
                    if let Some(started_raw) = self.block().enter_stall(self.sample_raw_ticks) {
                        next.active_stall = Some(ActiveStall {
                            started_raw,
                            dilated: self.is_dilated(),
                            sample_raw_ticks: self.sample_raw_ticks,
                        });
                    }
                    (next, ())
                });
            }
        }
    }

    fn exit_stall(&self, reason: GuestClockStallReason) {
        self.counters.state.modify(|current| {
            let Some(stall) = self.block().exit_stall(self.sample_raw_ticks) else {
                return (*current, ());
            };
            let mut next = *current;
            match reason {
                GuestClockStallReason::PipelineCompile => {
                    next.compile_stall_ticks =
                        next.compile_stall_ticks.saturating_add(stall.elapsed_ticks);
                }
            }
            if self.is_dilated() {
                next.withheld_ticks = next.withheld_ticks.saturating_add(stall.withheld_ticks);
            }
            next.active_stall = None;
            (next, ())
        });
    }
}

#[must_use]
pub(crate) fn boottime_ticks() -> u64 {
    let now = clock_gettime(ClockId::Boottime);
    let seconds = u64::try_from(now.tv_sec).unwrap_or(0);
    let nanoseconds = u64::try_from(now.tv_nsec).unwrap_or(0);
    seconds
        .saturating_mul(GUEST_CLOCK_TICKS_PER_SECOND)
        .saturating_add(nanoseconds / NANOSECONDS_PER_TICK)
}

pub(crate) fn wire_guest_clock(
    hle_store: &mut LayerStore,
    counters: Arc<GuestClockCounters>,
) -> Result<(), RegistryError> {
    let clock: Arc<dyn GuestClock> = Arc::new(RuntimeGuestClock::new(
        &CARRIER_GUEST_CLOCK,
        stall_clock_enabled_from_env(),
        counters,
        boottime_ticks,
    ));
    for consumer in hle_store.take_all::<GuestClockConsumerSlot>()? {
        consumer.attach_guest_clock(Arc::clone(&clock));
    }
    Ok(())
}
