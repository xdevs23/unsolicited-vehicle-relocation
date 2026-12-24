// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::{AskError, ReplyReceiver};
use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GraphicsBackend, GraphicsDevice, PipelineResolverFactory,
    PresentSurfaceProvider, ShaderTelemetryConsumer, SubmissionTicket,
};
use uvr_runtime_core::{
    CarrierHost, DxMetricKind, MissingApiEvent, PhysicalPageStore, ShaderCompileActivity,
    SurfaceLayoutCalculator, TelemetrySink,
};

use crate::error::D3D12XError;
use crate::fence_worker::GpuFenceCompletionWorker;
use crate::pso_telemetry::PsoTelemetryHandle;
use crate::queue_scheduler::QueueWaitScheduler;
use crate::queue_write_value::{ValueWriteBatch, apply_value_writes};
use crate::state_services::D3D12XServices;
use crate::tables_handle::D3D12TablesHandle;

pub struct D3D12XInner {
    pub(crate) services: D3D12XServices,
    pub(crate) tables: D3D12TablesHandle,
    pub(crate) pso_telemetry: PsoTelemetryHandle,
    pub(crate) queue_waits: QueueWaitScheduler,
    fence_worker: GpuFenceCompletionWorker,
}

impl D3D12XInner {
    #[must_use]
    pub fn new() -> Self {
        let services = D3D12XServices::new();
        let fence_worker = GpuFenceCompletionWorker::new(services.fence_sync.clone());
        let tables = D3D12TablesHandle::new(services.clone());
        Self {
            services,
            tables,
            pso_telemetry: PsoTelemetryHandle::new(),
            queue_waits: QueueWaitScheduler::default(),
            fence_worker,
        }
    }

    pub fn attach_backend(&self, backend: Arc<dyn GraphicsBackend>) {
        self.services.attach_backend(backend);
    }

    #[must_use]
    pub fn current_backend(&self) -> Option<Arc<dyn GraphicsBackend>> {
        self.services.current_backend()
    }

    pub fn attach_present_surface_provider(&self, provider: Arc<dyn PresentSurfaceProvider>) {
        self.services.attach_present_surface_provider(provider);
    }

    #[must_use]
    pub fn current_present_surface_provider(&self) -> Option<Arc<dyn PresentSurfaceProvider>> {
        self.services.current_present_surface_provider()
    }

    pub fn attach_pipeline_resolver_factory(&self, factory: Arc<dyn PipelineResolverFactory>) {
        self.services.attach_pipeline_resolver_factory(factory);
    }

    #[must_use]
    pub fn current_pipeline_resolver_factory(&self) -> Option<Arc<dyn PipelineResolverFactory>> {
        self.services.current_pipeline_resolver_factory()
    }

    #[must_use]
    pub fn should_log_resolution_failure(
        &self,
        digest: ContentDigest,
        variant: DrawVariantKey,
    ) -> bool {
        self.services.should_log_resolution_failure(digest, variant)
    }

    pub fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        self.services.attach_carrier_host(host);
    }

    #[must_use]
    pub fn current_carrier_host(&self) -> Option<Arc<dyn CarrierHost>> {
        self.services.current_carrier_host()
    }

    pub fn attach_surface_layout_calculator(&self, calc: Arc<dyn SurfaceLayoutCalculator>) {
        self.services.attach_surface_layout_calculator(calc);
    }

    pub fn attach_physical_page_store(&self, store: Arc<dyn PhysicalPageStore>) {
        self.services.attach_physical_page_store(store);
    }

    #[must_use]
    pub fn physical_page_store(&self) -> Option<Arc<dyn PhysicalPageStore>> {
        self.services.physical_page_store()
    }

    pub fn attach_runtime_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        self.services.attach_runtime_telemetry(sink);
    }

    #[must_use]
    pub fn metrics_enabled(&self) -> bool {
        self.services.metrics_enabled()
    }

    pub fn record_dx_metric(&self, kind: DxMetricKind, count: u64) {
        self.services.record_dx_metric(kind, count);
    }

    #[must_use]
    pub fn next_shader_compile_token(&self) -> u64 {
        self.services.next_shader_compile_token()
    }

    pub fn set_shader_compile_activity(&self, token: u64, activity: Option<ShaderCompileActivity>) {
        self.services.set_shader_compile_activity(token, activity);
    }

    pub fn record_dx_trace(&self, op: &str, handle: u64, arg0: u64, arg1: u64, arg2: u64) {
        self.services.record_dx_trace(op, handle, arg0, arg1, arg2);
    }

    pub fn record_missing_api(&self, event: MissingApiEvent<'_>) {
        self.services.record_missing_api(event);
    }

    pub fn attach_telemetry_consumer(&self, consumer: Arc<dyn ShaderTelemetryConsumer>) {
        self.services.attach_telemetry_consumer(consumer);
    }

    #[must_use]
    pub(crate) fn snapshot_telemetry_consumers(&self) -> Vec<Arc<dyn ShaderTelemetryConsumer>> {
        self.services.snapshot_telemetry_consumers()
    }

    #[must_use]
    pub(crate) fn queue_clock_ticks_ns(&self) -> u64 {
        self.services.queue_clock_ticks_ns()
    }

    pub(crate) fn notify_fences(&self) {
        if let Err(err) = self.tables.notify_all_fence_waiters()
            && !matches!(err, D3D12XError::ActorStopped(AskError::ActorStopped))
        {
            eprintln!("uvr-hle-d3d12x: failed notifying fence waiters: {err}");
        }
    }

    #[must_use]
    pub(crate) fn has_pending_write_values(&self, required_seq: u64) -> bool {
        self.services
            .fence_sync
            .has_pending_write_values(required_seq)
    }

    pub(crate) fn mark_write_values_completed(&self, seq: u64) -> bool {
        let advanced = self.services.fence_sync.mark_write_values_completed(seq);
        if advanced {
            self.fence_worker.notify_write_seq_waiters();
        }
        advanced
    }

    #[must_use]
    pub(crate) fn register_write_seq_wait(&self, target_seq: u64) -> Option<ReplyReceiver<()>> {
        self.fence_worker.register_write_seq_wait(target_seq)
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
        batch: ValueWriteBatch,
    ) -> Option<u64> {
        self.fence_worker
            .enqueue_value_writes(self, gpu_dev, tickets, batch)
    }

    pub(crate) fn land_value_writes(&self, batch: &ValueWriteBatch) {
        self.queue_waits.begin_landing_writes(batch.publication);
        apply_value_writes(self, &batch.writes);
        self.queue_waits.retire_writes(batch.publication);
        if batch.publication.is_none() {
            self.queue_waits.recheck_external_waits();
        }
    }

    pub(crate) fn shutdown_queue_execution(&self) {
        let queue_workers = self.queue_waits.begin_shutdown();
        self.fence_worker.shutdown(|| self.notify_fences());
        queue_workers.wait();
    }
}

impl Drop for D3D12XInner {
    fn drop(&mut self) {
        self.shutdown_queue_execution();
        self.pso_telemetry.stop_and_wait();
        self.tables.stop_and_wait();
    }
}
