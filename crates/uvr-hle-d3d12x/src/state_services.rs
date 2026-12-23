// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashSet};
use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GraphicsBackend, PipelineResolverFactory,
    PresentSurfaceProvider, ShaderTelemetryConsumer,
};
use uvr_runtime_core::{
    CarrierHost, CompileStallGuard, DxMetricKind, DxTraceEvent, GuestClock, GuestClockStallReason,
    MissingApiEvent, PhysicalPageStore, ShaderCompileActivity, SurfaceLayoutCalculator,
    TelemetrySink,
};

use crate::queue_clock::QueueClock;

#[derive(Clone)]
struct SeenSet<T> {
    entries: ConsistentCell<HashSet<T>>,
}

impl<T: Eq + Hash + Clone> SeenSet<T> {
    fn new() -> Self {
        Self {
            entries: ConsistentCell::new(HashSet::new()),
        }
    }

    fn insert_once(&self, value: T) -> bool {
        if self.entries.read().contains(&value) {
            return false;
        }
        self.entries.modify(|current| {
            if current.contains(&value) {
                (current.clone(), false)
            } else {
                let mut next = current.clone();
                let inserted = next.insert(value);
                (next, inserted)
            }
        })
    }
}

#[derive(Clone, Default)]
struct WriteSeqWatermark {
    contiguous: u64,
    out_of_order: BTreeSet<u64>,
}

#[derive(Clone)]
pub(crate) struct FenceSyncFlags {
    completed_write_seq: Arc<AtomicU64>,
    write_watermark: ConsistentCell<WriteSeqWatermark>,
    shut_down: Arc<AtomicBool>,
}

impl FenceSyncFlags {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            completed_write_seq: Arc::new(AtomicU64::new(0)),
            write_watermark: ConsistentCell::new(WriteSeqWatermark::default()),
            shut_down: Arc::new(AtomicBool::new(false)),
        }
    }

    #[must_use]
    pub(crate) fn is_shut_down(&self) -> bool {
        self.shut_down.load(Ordering::Acquire)
    }

    pub(crate) fn mark_shut_down(&self) -> bool {
        !self.shut_down.swap(true, Ordering::AcqRel)
    }

    #[must_use]
    pub(crate) fn completed_write_seq(&self) -> u64 {
        self.completed_write_seq.load(Ordering::Acquire)
    }

    #[must_use]
    pub(crate) fn has_pending_write_values(&self, required_seq: u64) -> bool {
        self.completed_write_seq() < required_seq
    }

    pub(crate) fn mark_write_values_completed(&self, seq: u64) -> bool {
        if seq == 0 {
            return false;
        }
        self.write_watermark.modify(|current| {
            if seq <= current.contiguous || current.out_of_order.contains(&seq) {
                return (current.clone(), false);
            }
            let mut next = current.clone();
            if seq == next.contiguous.saturating_add(1) {
                next.contiguous = seq;
                while let Some(following) = next.contiguous.checked_add(1)
                    && next.out_of_order.remove(&following)
                {
                    next.contiguous = following;
                }
                self.completed_write_seq
                    .store(next.contiguous, Ordering::Release);
                (next, true)
            } else {
                next.out_of_order.extend([seq]);
                (next, false)
            }
        })
    }
}

#[derive(Clone)]
pub(crate) struct D3D12XServices {
    backend: ConsistentCell<Option<Arc<dyn GraphicsBackend>>>,
    present_surface_provider: ConsistentCell<Option<Arc<dyn PresentSurfaceProvider>>>,
    pipeline_resolver_factory: ConsistentCell<Option<Arc<dyn PipelineResolverFactory>>>,
    failed_resolutions: SeenSet<(ContentDigest, DrawVariantKey)>,
    failed_image_formats: SeenSet<u32>,
    unreadable_root_view_vas: SeenSet<u64>,
    logged_trap_slots: SeenSet<(&'static str, u16)>,
    device_lost_logged: SeenSet<u64>,
    carrier_host: ConsistentCell<Option<Arc<dyn CarrierHost>>>,
    guest_clock: ConsistentCell<Option<Arc<dyn GuestClock>>>,
    surface_layout_calculator: ConsistentCell<Option<Arc<dyn SurfaceLayoutCalculator>>>,
    page_store: ConsistentCell<Option<Arc<dyn PhysicalPageStore>>>,
    runtime_telemetry: ConsistentCell<Option<Arc<dyn TelemetrySink>>>,
    telemetry_consumers: ConsistentCell<Vec<Arc<dyn ShaderTelemetryConsumer>>>,
    next_shader_compile_token: Arc<AtomicU64>,
    queue_clock: QueueClock,
    pub(crate) fence_sync: FenceSyncFlags,
}

impl D3D12XServices {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            backend: ConsistentCell::new(None),
            present_surface_provider: ConsistentCell::new(None),
            pipeline_resolver_factory: ConsistentCell::new(None),
            failed_resolutions: SeenSet::new(),
            failed_image_formats: SeenSet::new(),
            unreadable_root_view_vas: SeenSet::new(),
            logged_trap_slots: SeenSet::new(),
            device_lost_logged: SeenSet::new(),
            carrier_host: ConsistentCell::new(None),
            guest_clock: ConsistentCell::new(None),
            surface_layout_calculator: ConsistentCell::new(None),
            page_store: ConsistentCell::new(None),
            runtime_telemetry: ConsistentCell::new(None),
            telemetry_consumers: ConsistentCell::new(Vec::new()),
            next_shader_compile_token: Arc::new(AtomicU64::new(1)),
            queue_clock: QueueClock::new(),
            fence_sync: FenceSyncFlags::new(),
        }
    }

    pub(crate) fn attach_backend(&self, backend: Arc<dyn GraphicsBackend>) {
        self.backend.modify(|_| (Some(backend), ()));
    }

    #[must_use]
    pub(crate) fn current_backend(&self) -> Option<Arc<dyn GraphicsBackend>> {
        self.backend.read().as_ref().map(Arc::clone)
    }

    pub(crate) fn attach_present_surface_provider(
        &self,
        provider: Arc<dyn PresentSurfaceProvider>,
    ) {
        self.present_surface_provider
            .modify(|_| (Some(provider), ()));
    }

    #[must_use]
    pub(crate) fn current_present_surface_provider(
        &self,
    ) -> Option<Arc<dyn PresentSurfaceProvider>> {
        self.present_surface_provider
            .read()
            .as_ref()
            .map(Arc::clone)
    }

    #[must_use]
    pub(crate) fn should_log_image_format_failure(&self, raw_format: u32) -> bool {
        self.failed_image_formats.insert_once(raw_format)
    }

    #[must_use]
    pub(crate) fn should_log_unreadable_root_view(&self, gpu_va: u64) -> bool {
        self.unreadable_root_view_vas.insert_once(gpu_va)
    }

    #[must_use]
    pub(crate) fn should_log_trap_slot(&self, iface_name: &'static str, slot: u16) -> bool {
        self.logged_trap_slots.insert_once((iface_name, slot))
    }

    #[must_use]
    pub(crate) fn should_log_device_lost(&self, dev_handle: u64) -> bool {
        self.device_lost_logged.insert_once(dev_handle)
    }

    pub(crate) fn attach_pipeline_resolver_factory(
        &self,
        factory: Arc<dyn PipelineResolverFactory>,
    ) {
        self.pipeline_resolver_factory
            .modify(|_| (Some(factory), ()));
    }

    #[must_use]
    pub(crate) fn current_pipeline_resolver_factory(
        &self,
    ) -> Option<Arc<dyn PipelineResolverFactory>> {
        self.pipeline_resolver_factory
            .read()
            .as_ref()
            .map(Arc::clone)
    }

    #[must_use]
    pub(crate) fn should_log_resolution_failure(
        &self,
        digest: ContentDigest,
        variant: DrawVariantKey,
    ) -> bool {
        self.failed_resolutions.insert_once((digest, variant))
    }

    pub(crate) fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        self.carrier_host.modify(|_| (Some(host), ()));
    }

    #[must_use]
    pub(crate) fn current_carrier_host(&self) -> Option<Arc<dyn CarrierHost>> {
        self.carrier_host.read().as_ref().map(Arc::clone)
    }

    pub(crate) fn attach_guest_clock(&self, clock: Arc<dyn GuestClock>) {
        self.guest_clock.modify(|_| (Some(clock), ()));
    }

    pub(crate) fn enter_pipeline_compile_stall(&self) -> Option<CompileStallGuard> {
        let clock = self.guest_clock.read().as_ref().map(Arc::clone)?;
        Some(CompileStallGuard::enter(
            clock,
            GuestClockStallReason::PipelineCompile,
        ))
    }

    pub(crate) fn attach_surface_layout_calculator(&self, calc: Arc<dyn SurfaceLayoutCalculator>) {
        let already_set = self.surface_layout_calculator.modify(|current| {
            if current.is_some() {
                (current.clone(), true)
            } else {
                (Some(calc), false)
            }
        });
        if already_set {
            eprintln!("uvr-hle-d3d12x: surface layout calculator already attached");
        }
    }

    #[must_use]
    pub(crate) fn surface_layout_calculator(&self) -> Option<Arc<dyn SurfaceLayoutCalculator>> {
        self.surface_layout_calculator
            .read()
            .as_ref()
            .map(Arc::clone)
    }

    pub(crate) fn attach_physical_page_store(&self, store: Arc<dyn PhysicalPageStore>) {
        let already_set = self.page_store.modify(|current| {
            if current.is_some() {
                (current.clone(), true)
            } else {
                (Some(store), false)
            }
        });
        if already_set {
            eprintln!("uvr-hle-d3d12x: physical page store already attached");
        }
    }

    #[must_use]
    pub(crate) fn physical_page_store(&self) -> Option<Arc<dyn PhysicalPageStore>> {
        self.page_store.read().as_ref().map(Arc::clone)
    }

    pub(crate) fn attach_runtime_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        let already_set = self.runtime_telemetry.modify(|current| {
            if current.is_some() {
                (current.clone(), true)
            } else {
                (Some(sink), false)
            }
        });
        if already_set {
            eprintln!("uvr-hle-d3d12x: runtime telemetry sink already attached");
        }
    }

    #[must_use]
    pub(crate) fn metrics_enabled(&self) -> bool {
        self.runtime_telemetry
            .read()
            .as_ref()
            .is_some_and(|sink| sink.metrics_enabled())
    }

    pub(crate) fn record_dx_metric(&self, kind: DxMetricKind, count: u64) {
        let guard = self.runtime_telemetry.read();
        if let Some(sink) = guard.as_ref()
            && (matches!(kind, DxMetricKind::ShaderCompileDone) || sink.metrics_enabled())
        {
            sink.record_dx_metric(kind, count);
        }
    }

    #[must_use]
    pub(crate) fn next_shader_compile_token(&self) -> u64 {
        self.next_shader_compile_token
            .fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn set_shader_compile_activity(
        &self,
        token: u64,
        activity: Option<ShaderCompileActivity>,
    ) {
        let guard = self.runtime_telemetry.read();
        if let Some(sink) = guard.as_ref() {
            sink.set_shader_compile_activity(token, activity);
        }
    }

    pub(crate) fn record_dx_trace(&self, op: &str, handle: u64, arg0: u64, arg1: u64, arg2: u64) {
        let guard = self.runtime_telemetry.read();
        if let Some(sink) = guard.as_ref()
            && sink.dx_trace_enabled()
        {
            sink.record_dx_trace(DxTraceEvent {
                op,
                handle,
                arg0,
                arg1,
                arg2,
            });
        }
    }

    pub(crate) fn record_missing_api(&self, event: MissingApiEvent<'_>) {
        let guard = self.runtime_telemetry.read();
        if let Some(sink) = guard.as_ref()
            && sink.metrics_enabled()
        {
            sink.record_missing_api(event);
        }
    }

    pub(crate) fn attach_telemetry_consumer(&self, consumer: Arc<dyn ShaderTelemetryConsumer>) {
        self.telemetry_consumers.modify(|current| {
            let mut next = current.clone();
            next.push(consumer);
            (next, ())
        });
    }

    #[must_use]
    pub(crate) fn snapshot_telemetry_consumers(&self) -> Vec<Arc<dyn ShaderTelemetryConsumer>> {
        (*self.telemetry_consumers.read()).clone()
    }

    #[must_use]
    pub(crate) fn queue_clock_ticks_ns(&self) -> u64 {
        self.queue_clock.ticks_ns()
    }
}
