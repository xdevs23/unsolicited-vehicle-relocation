// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GraphicsBackend, GraphicsDevice, PipelineResolverFactory,
    PresentSurfaceProvider, ShaderTelemetryConsumer, SubmissionTicket,
};
use uvr_runtime_core::{
    CarrierHost, DxMetricKind, DxTraceEvent, MissingApiEvent, PhysicalPageStore,
    ShaderCompileActivity, SurfaceLayoutCalculator, TelemetrySink,
};

use crate::error::D3D12XError;
use crate::fence_worker::GpuFenceCompletionWorker;
use crate::pso_telemetry::ShaderTouchTelemetry;
use crate::queue_write_value::PendingValueWrite;
use crate::state::ObjectTables;

pub struct D3D12XInner {
    backend: Mutex<Option<Arc<dyn GraphicsBackend>>>,
    present_surface_provider: Mutex<Option<Arc<dyn PresentSurfaceProvider>>>,
    pipeline_resolver_factory: Mutex<Option<Arc<dyn PipelineResolverFactory>>>,
    failed_resolutions: Mutex<HashSet<(ContentDigest, DrawVariantKey)>>,
    failed_image_formats: Mutex<HashSet<u32>>,
    unreadable_root_view_vas: Mutex<HashSet<u64>>,
    logged_trap_slots: Mutex<HashSet<(&'static str, u16)>>,
    carrier_host: Mutex<Option<Arc<dyn CarrierHost>>>,
    surface_layout_calculator: OnceLock<Arc<dyn SurfaceLayoutCalculator>>,
    page_store: OnceLock<Arc<dyn PhysicalPageStore>>,
    runtime_telemetry: OnceLock<Arc<dyn TelemetrySink>>,
    next_shader_compile_token: AtomicU64,
    tables: Mutex<ObjectTables>,
    telemetry: Mutex<ShaderTouchTelemetry>,
    telemetry_consumers: Mutex<Vec<Arc<dyn ShaderTelemetryConsumer>>>,
    fence_cv: Condvar,
    fence_worker: GpuFenceCompletionWorker,
}

impl D3D12XInner {
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: Mutex::new(None),
            present_surface_provider: Mutex::new(None),
            pipeline_resolver_factory: Mutex::new(None),
            failed_resolutions: Mutex::new(HashSet::new()),
            failed_image_formats: Mutex::new(HashSet::new()),
            unreadable_root_view_vas: Mutex::new(HashSet::new()),
            logged_trap_slots: Mutex::new(HashSet::new()),
            carrier_host: Mutex::new(None),
            surface_layout_calculator: OnceLock::new(),
            page_store: OnceLock::new(),
            runtime_telemetry: OnceLock::new(),
            next_shader_compile_token: AtomicU64::new(1),
            tables: Mutex::new(ObjectTables::new()),
            telemetry: Mutex::new(ShaderTouchTelemetry::new()),
            telemetry_consumers: Mutex::new(Vec::new()),
            fence_cv: Condvar::new(),
            fence_worker: GpuFenceCompletionWorker::new(),
        }
    }

    pub fn attach_backend(&self, backend: Arc<dyn GraphicsBackend>) {
        match self.backend.lock() {
            Ok(mut guard) => *guard = Some(backend),
            Err(err) => eprintln!("uvr-hle-d3d12x: failed attaching graphics backend: {err}"),
        }
    }

    pub fn attach_present_surface_provider(&self, provider: Arc<dyn PresentSurfaceProvider>) {
        match self.present_surface_provider.lock() {
            Ok(mut guard) => *guard = Some(provider),
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed attaching present surface provider: {err}");
            }
        }
    }

    pub fn current_present_surface_provider(
        &self,
    ) -> Result<Option<Arc<dyn PresentSurfaceProvider>>, D3D12XError> {
        let guard = self
            .present_surface_provider
            .lock()
            .map_err(|_| D3D12XError::StatePoisoned)?;
        Ok(guard.as_ref().map(Arc::clone))
    }

    #[must_use]
    pub fn should_log_image_format_failure(&self, raw_format: u32) -> bool {
        self.failed_image_formats
            .lock()
            .is_ok_and(|mut seen| seen.insert(raw_format))
    }

    #[must_use]
    pub fn should_log_unreadable_root_view(&self, gpu_va: u64) -> bool {
        self.unreadable_root_view_vas
            .lock()
            .is_ok_and(|mut seen| seen.insert(gpu_va))
    }

    #[must_use]
    pub fn should_log_trap_slot(&self, iface_name: &'static str, slot: u16) -> bool {
        self.logged_trap_slots
            .lock()
            .is_ok_and(|mut seen| seen.insert((iface_name, slot)))
    }

    pub fn attach_pipeline_resolver_factory(&self, factory: Arc<dyn PipelineResolverFactory>) {
        match self.pipeline_resolver_factory.lock() {
            Ok(mut guard) => *guard = Some(factory),
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed attaching pipeline resolver factory: {err}");
            }
        }
    }

    pub fn current_pipeline_resolver_factory(
        &self,
    ) -> Result<Option<Arc<dyn PipelineResolverFactory>>, D3D12XError> {
        let guard = self
            .pipeline_resolver_factory
            .lock()
            .map_err(|_| D3D12XError::StatePoisoned)?;
        Ok(guard.as_ref().map(Arc::clone))
    }

    #[must_use]
    pub fn should_log_resolution_failure(
        &self,
        digest: ContentDigest,
        variant: DrawVariantKey,
    ) -> bool {
        self.failed_resolutions
            .lock()
            .is_ok_and(|mut seen| seen.insert((digest, variant)))
    }

    pub fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        match self.carrier_host.lock() {
            Ok(mut guard) => *guard = Some(host),
            Err(err) => eprintln!("uvr-hle-d3d12x: failed attaching carrier host: {err}"),
        }
    }

    pub fn attach_surface_layout_calculator(&self, calc: Arc<dyn SurfaceLayoutCalculator>) {
        if self.surface_layout_calculator.set(calc).is_err() {
            eprintln!("uvr-hle-d3d12x: surface layout calculator already attached");
        }
    }

    #[must_use]
    pub fn surface_layout_calculator(&self) -> Option<&dyn SurfaceLayoutCalculator> {
        self.surface_layout_calculator.get().map(Arc::as_ref)
    }

    pub fn attach_physical_page_store(&self, store: Arc<dyn PhysicalPageStore>) {
        if self.page_store.set(store).is_err() {
            eprintln!("uvr-hle-d3d12x: physical page store already attached");
        }
    }

    #[must_use]
    pub fn physical_page_store(&self) -> Option<&dyn PhysicalPageStore> {
        self.page_store.get().map(Arc::as_ref)
    }

    pub fn attach_runtime_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        if self.runtime_telemetry.set(sink).is_err() {
            eprintln!("uvr-hle-d3d12x: runtime telemetry sink already attached");
        }
    }

    #[must_use]
    pub fn metrics_enabled(&self) -> bool {
        self.runtime_telemetry
            .get()
            .is_some_and(|sink| sink.metrics_enabled())
    }

    pub fn record_dx_metric(&self, kind: DxMetricKind, count: u64) {
        if let Some(sink) = self.runtime_telemetry.get()
            && (matches!(kind, DxMetricKind::ShaderCompileDone) || sink.metrics_enabled())
        {
            sink.record_dx_metric(kind, count);
        }
    }

    #[must_use]
    pub fn next_shader_compile_token(&self) -> u64 {
        self.next_shader_compile_token
            .fetch_add(1, Ordering::Relaxed)
    }

    pub fn set_shader_compile_activity(&self, token: u64, activity: Option<ShaderCompileActivity>) {
        if let Some(sink) = self.runtime_telemetry.get() {
            sink.set_shader_compile_activity(token, activity);
        }
    }

    pub fn record_dx_trace(&self, op: &str, handle: u64, arg0: u64, arg1: u64, arg2: u64) {
        if let Some(sink) = self.runtime_telemetry.get()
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

    pub fn record_missing_api(&self, event: MissingApiEvent<'_>) {
        if let Some(sink) = self.runtime_telemetry.get()
            && sink.metrics_enabled()
        {
            sink.record_missing_api(event);
        }
    }

    #[must_use]
    pub fn current_carrier_host(&self) -> Option<Arc<dyn CarrierHost>> {
        match self.carrier_host.lock() {
            Ok(guard) => guard.as_ref().map(Arc::clone),
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: carrier host lock poisoned: {err}");
                None
            }
        }
    }

    pub fn attach_telemetry_consumer(&self, consumer: Arc<dyn ShaderTelemetryConsumer>) {
        match self.telemetry_consumers.lock() {
            Ok(mut guard) => guard.push(consumer),
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed attaching telemetry consumer: {err}");
            }
        }
    }

    pub(crate) fn lock_telemetry(
        &self,
    ) -> Result<MutexGuard<'_, ShaderTouchTelemetry>, D3D12XError> {
        self.telemetry
            .lock()
            .map_err(|_| D3D12XError::StatePoisoned)
    }

    pub(crate) fn snapshot_telemetry_consumers(
        &self,
    ) -> Result<Vec<Arc<dyn ShaderTelemetryConsumer>>, D3D12XError> {
        self.telemetry_consumers
            .lock()
            .map(|guard| guard.clone())
            .map_err(|_| D3D12XError::StatePoisoned)
    }

    pub fn current_backend(&self) -> Result<Option<Arc<dyn GraphicsBackend>>, D3D12XError> {
        let guard = self
            .backend
            .lock()
            .map_err(|_| D3D12XError::StatePoisoned)?;
        Ok(guard.as_ref().map(Arc::clone))
    }

    pub fn lock_tables(&self) -> Result<MutexGuard<'_, ObjectTables>, D3D12XError> {
        self.tables.lock().map_err(|_| D3D12XError::StatePoisoned)
    }

    pub fn wait_fences<'a>(
        &self,
        guard: MutexGuard<'a, ObjectTables>,
    ) -> Result<MutexGuard<'a, ObjectTables>, D3D12XError> {
        self.fence_cv
            .wait(guard)
            .map_err(|_| D3D12XError::StatePoisoned)
    }

    pub fn notify_fences(&self) {
        self.fence_cv.notify_all();
    }

    pub(crate) fn sync_and_notify_fences(&self) {
        if let Ok(tables) = self.lock_tables() {
            drop(tables);
        }
        self.notify_fences();
    }

    #[must_use]
    pub(crate) fn is_fence_worker_shut_down(&self) -> bool {
        self.fence_worker.is_shut_down()
    }

    #[must_use]
    pub(crate) fn completed_write_seq(&self) -> u64 {
        self.fence_worker.completed_write_seq()
    }

    #[must_use]
    pub(crate) fn has_pending_write_values(&self, required_seq: u64) -> bool {
        self.fence_worker.has_pending_write_values(required_seq)
    }

    pub(crate) fn mark_write_values_completed(&self, seq: u64) -> bool {
        self.fence_worker.mark_write_values_completed(seq)
    }

    pub(crate) fn enqueue_gpu_fence_signal(
        self: &Arc<Self>,
        fence_handle: u64,
        gpu_dev: Option<Arc<dyn GraphicsDevice>>,
        sig_val: u64,
        tickets: Vec<SubmissionTicket>,
    ) {
        self.fence_worker
            .enqueue_fence_signal(self, fence_handle, gpu_dev, sig_val, tickets);
    }

    #[must_use]
    pub(crate) fn enqueue_gpu_value_writes(
        self: &Arc<Self>,
        gpu_dev: Option<Arc<dyn GraphicsDevice>>,
        tickets: Vec<SubmissionTicket>,
        writes: Vec<PendingValueWrite>,
    ) -> Option<u64> {
        self.fence_worker
            .enqueue_value_writes(self, gpu_dev, tickets, writes)
    }

    pub(crate) fn shutdown_fence_worker(&self) {
        let (first_shutdown, handle) = self.fence_worker.begin_shutdown();
        if first_shutdown {
            self.sync_and_notify_fences();
        }
        GpuFenceCompletionWorker::finish_shutdown(handle);
    }
}

impl Drop for D3D12XInner {
    fn drop(&mut self) {
        self.shutdown_fence_worker();
    }
}
