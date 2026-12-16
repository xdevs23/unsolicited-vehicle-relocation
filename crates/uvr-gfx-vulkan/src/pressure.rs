// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use procfs::Current;
use uvr_gfx_core::{
    GfxError, GpuPressureObserver, HeapPressure, HostPressureSample, MemoryBudget, MemoryHeapInfo,
    MemoryPressure, ObserverId, PressureCause, PressureReport,
};

#[derive(Debug, Clone, Copy)]
pub struct PendingPressureEvent {
    pub cause: PressureCause,
    pub pending_request: Option<(u32, u64)>,
    pub allocation_failed: bool,
}

#[must_use]
pub fn read_host_pressure_sample() -> Option<HostPressureSample> {
    let meminfo = procfs::Meminfo::current().ok()?;
    let mem_available_bytes = meminfo.mem_available?;
    let (psi_some_total_us, psi_full_total_us) = match procfs::MemoryPressure::current() {
        Ok(psi) => (Some(psi.some.total), Some(psi.full.total)),
        Err(_) => (None, None),
    };
    Some(HostPressureSample {
        mem_available_bytes,
        psi_some_total_us,
        psi_full_total_us,
    })
}

#[must_use]
pub fn build_heap_pressures(
    heaps: &[MemoryHeapInfo],
    budgets: Option<&[MemoryBudget]>,
    own_allocated_by_heap: &[u64],
) -> Vec<HeapPressure> {
    heaps
        .iter()
        .map(|heap| {
            let own_allocated_bytes = usize::try_from(heap.heap_index)
                .ok()
                .and_then(|idx| own_allocated_by_heap.get(idx).copied())
                .unwrap_or(0);
            let (budget_bytes, usage_bytes) = budgets
                .and_then(|list| list.iter().find(|b| b.heap_index == heap.heap_index))
                .map_or((heap.size_bytes, own_allocated_bytes), |b| {
                    (b.budget_bytes, b.usage_bytes)
                });
            HeapPressure {
                heap_index: heap.heap_index,
                budget_bytes,
                usage_bytes,
                own_allocated_bytes,
            }
        })
        .collect()
}

#[must_use]
pub fn evaluate_heaps_pressure(
    heaps: &[HeapPressure],
    pending_request: Option<(u32, u64)>,
) -> MemoryPressure {
    let mut level = MemoryPressure::Nominal;
    for heap in heaps {
        if heap.usage_bytes > heap.budget_bytes {
            return MemoryPressure::Critical;
        }
        if heap.budget_bytes > 0 && heap.usage_bytes >= heap.budget_bytes {
            level = MemoryPressure::Elevated;
        }
        if let Some((req_heap, req_bytes)) = pending_request
            && req_heap == heap.heap_index
            && heap.usage_bytes.saturating_add(req_bytes) > heap.budget_bytes
        {
            level = MemoryPressure::Elevated;
        }
    }
    level
}

#[must_use]
pub fn derive_memory_pressure(
    heaps: &[MemoryHeapInfo],
    budgets: Option<&[MemoryBudget]>,
) -> Option<MemoryPressure> {
    let budgets = budgets?;
    let heap_pressures = build_heap_pressures(heaps, Some(budgets), &[]);
    Some(evaluate_heaps_pressure(&heap_pressures, None))
}

#[must_use]
pub fn evaluate_memory_pressure(
    heaps: &[HeapPressure],
    host: Option<HostPressureSample>,
    prev_host: Option<HostPressureSample>,
    pending_request: Option<(u32, u64)>,
    allocation_failed: bool,
) -> MemoryPressure {
    if allocation_failed {
        return MemoryPressure::Critical;
    }

    if let (Some(cur), Some(prev)) = (host, prev_host)
        && let (Some(cur_full), Some(prev_full)) = (cur.psi_full_total_us, prev.psi_full_total_us)
        && cur_full > prev_full
    {
        return MemoryPressure::Critical;
    }

    let mut level = evaluate_heaps_pressure(heaps, pending_request);

    if let (Some(cur), Some(prev)) = (host, prev_host)
        && let (Some(cur_some), Some(prev_some)) = (cur.psi_some_total_us, prev.psi_some_total_us)
        && cur_some > prev_some
        && level.rank() < MemoryPressure::Elevated.rank()
    {
        level = MemoryPressure::Elevated;
    }

    level
}

struct ObserverRegistry {
    next_id: Option<NonZeroU64>,
    entries: BTreeMap<ObserverId, Arc<dyn GpuPressureObserver>>,
}

pub struct PressureMonitor {
    observers: Mutex<ObserverRegistry>,
    prev_host: Mutex<Option<HostPressureSample>>,
}

impl PressureMonitor {
    #[must_use]
    pub fn new() -> Self {
        let initial_host = read_host_pressure_sample();
        Self {
            observers: Mutex::new(ObserverRegistry {
                next_id: Some(NonZeroU64::MIN),
                entries: BTreeMap::new(),
            }),
            prev_host: Mutex::new(initial_host),
        }
    }

    pub fn register_observer(
        &self,
        observer: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        let mut guard = self
            .observers
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        let id_nz = guard.next_id.ok_or(GfxError::HandleSpaceExhausted)?;
        let id = ObserverId::new(id_nz);
        if guard.entries.contains_key(&id) {
            return Err(GfxError::HandleSpaceExhausted);
        }
        guard.next_id = id_nz.checked_add(1);
        guard.entries.extend([(id, observer)]);
        Ok(id)
    }

    pub fn unregister_observer(&self, id: ObserverId) -> Result<(), GfxError> {
        let mut guard = self
            .observers
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        if guard.entries.remove(&id).is_none() {
            return Err(GfxError::InvalidObserverId { id });
        }
        Ok(())
    }

    pub fn sample_and_dispatch(
        &self,
        cause: PressureCause,
        heaps: Vec<HeapPressure>,
        pending_request: Option<(u32, u64)>,
        allocation_failed: bool,
    ) -> Result<PressureReport, GfxError> {
        let current_host = read_host_pressure_sample();
        let prev_host = {
            let mut prev_guard = self
                .prev_host
                .lock()
                .map_err(|_| GfxError::SynchronizationPoisoned)?;
            let previous = *prev_guard;
            if current_host.is_some() {
                *prev_guard = current_host;
            }
            previous
        };

        let level = evaluate_memory_pressure(
            &heaps,
            current_host,
            prev_host,
            pending_request,
            allocation_failed,
        );

        let report = PressureReport {
            level,
            cause,
            heaps,
            host: current_host,
        };

        let observers: Vec<Arc<dyn GpuPressureObserver>> = {
            let guard = self
                .observers
                .lock()
                .map_err(|_| GfxError::SynchronizationPoisoned)?;
            guard.entries.values().cloned().collect()
        };
        for observer in observers {
            observer.report_pressure(&report);
        }

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use uvr_gfx_core::{
        GfxError, GpuPressureObserver, HeapPressure, HostPressureSample, MemoryBudget,
        MemoryHeapInfo, MemoryPressure, PressureCause, PressureReport,
    };

    use crate::pressure::{PressureMonitor, derive_memory_pressure, evaluate_memory_pressure};

    struct CountingObserver {
        calls: AtomicU32,
    }

    impl GpuPressureObserver for CountingObserver {
        fn report_pressure(&self, report: &PressureReport) {
            assert_eq!(report.level, MemoryPressure::Nominal);
            let prev = self.calls.fetch_add(1, Ordering::Relaxed);
            assert!(prev < u32::MAX);
        }
    }

    #[test]
    fn evaluates_pressure_strictly_from_observed_facts_without_thresholds() {
        let heaps = [HeapPressure {
            heap_index: 0,
            budget_bytes: 10_000,
            usage_bytes: 6_000,
            own_allocated_bytes: 2_000,
        }];
        let base_host = HostPressureSample {
            mem_available_bytes: 8_000_000,
            psi_some_total_us: Some(100),
            psi_full_total_us: Some(20),
        };
        let missing_psi_host = HostPressureSample {
            mem_available_bytes: 8_000_000,
            psi_some_total_us: None,
            psi_full_total_us: None,
        };

        assert_eq!(
            evaluate_memory_pressure(&heaps, Some(base_host), Some(base_host), None, false),
            MemoryPressure::Nominal
        );
        assert_eq!(
            evaluate_memory_pressure(&heaps, Some(missing_psi_host), Some(base_host), None, false),
            MemoryPressure::Nominal
        );

        let some_advanced = HostPressureSample {
            psi_some_total_us: Some(101),
            ..base_host
        };
        assert_eq!(
            evaluate_memory_pressure(&heaps, Some(some_advanced), Some(base_host), None, false),
            MemoryPressure::Elevated
        );

        let full_advanced = HostPressureSample {
            psi_full_total_us: Some(21),
            ..base_host
        };
        assert_eq!(
            evaluate_memory_pressure(&heaps, Some(full_advanced), Some(base_host), None, false),
            MemoryPressure::Critical
        );

        assert_eq!(
            evaluate_memory_pressure(
                &heaps,
                Some(base_host),
                Some(base_host),
                Some((0, 5_000)),
                false
            ),
            MemoryPressure::Elevated
        );

        assert_eq!(
            evaluate_memory_pressure(&heaps, Some(base_host), Some(base_host), None, true),
            MemoryPressure::Critical
        );

        let over_budget = [HeapPressure {
            heap_index: 0,
            budget_bytes: 10_000,
            usage_bytes: 10_001,
            own_allocated_bytes: 2_000,
        }];
        assert_eq!(
            evaluate_memory_pressure(&over_budget, Some(base_host), Some(base_host), None, false),
            MemoryPressure::Critical
        );

        let heap_info = [MemoryHeapInfo {
            heap_index: 0,
            size_bytes: 12_000,
            device_local: false,
        }];
        let over_budget_raw = [MemoryBudget {
            heap_index: 0,
            budget_bytes: 10_000,
            usage_bytes: 10_001,
        }];
        assert_eq!(
            derive_memory_pressure(&heap_info, Some(&over_budget_raw)),
            Some(MemoryPressure::Critical)
        );
    }

    #[test]
    fn pressure_monitor_registers_dispatches_and_unregisters_observers() {
        let monitor = PressureMonitor::new();
        let observer = Arc::new(CountingObserver {
            calls: AtomicU32::new(0),
        });
        let cloned = Arc::clone(&observer);
        let trait_obs: Arc<dyn GpuPressureObserver> = cloned;
        let Ok(id) = monitor.register_observer(trait_obs) else {
            panic!("observer registration must succeed");
        };

        assert!(
            monitor
                .sample_and_dispatch(PressureCause::Initial, Vec::new(), None, false)
                .is_ok()
        );
        assert_eq!(observer.calls.load(Ordering::Relaxed), 1);

        assert_eq!(monitor.unregister_observer(id), Ok(()));
        assert_eq!(
            monitor.unregister_observer(id),
            Err(GfxError::InvalidObserverId { id })
        );

        assert!(
            monitor
                .sample_and_dispatch(PressureCause::ExternalReclaim, Vec::new(), None, false)
                .is_ok()
        );
        assert_eq!(observer.calls.load(Ordering::Relaxed), 1);
    }
}
