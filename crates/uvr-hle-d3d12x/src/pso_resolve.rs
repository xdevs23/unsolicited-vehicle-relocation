// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use uvr_gfx_core::{
    CompileActivityObserver, ContentDigest, DrawVariantKey, GfxError, GraphicsResolveOutcome,
    PipelineKind, PipelineResolver, PipelineStateDescriptor, ResolvedPipeline, ShaderStage,
    StageBytecodeOwned,
};
use uvr_runtime_core::{CompileStallGuard, DxMetricKind, ShaderCompileActivity, ShaderCompileKind};

use crate::error::D3D12XError;
use crate::pso_resolve_batch::{PipelineJobBatch, run_pipeline_jobs};
pub(crate) use crate::pso_resolve_state::{
    PendingAsyncPipelines, ResolvedPipelineEntry, ResolvedPipelineUsage,
    apply_resolved_pipelines_on_tables,
};
use crate::state::{D3D12XInner, ObjectTables, RecordedTouch};

pub fn record_and_dispatch_touches(
    inner: &D3D12XInner,
    per_list_touches: Vec<Vec<RecordedTouch>>,
) -> Result<(), D3D12XError> {
    let emitted = inner.pso_telemetry.record_touches(per_list_touches)?;
    if !emitted.is_empty() {
        let consumers = inner.snapshot_telemetry_consumers();
        for event in &emitted {
            for consumer in &consumers {
                consumer.record_shader_touch(event);
            }
        }
    }
    Ok(())
}

pub struct SubmittedPipelineJob {
    pub descriptor: Arc<PipelineStateDescriptor>,
    pub variant: DrawVariantKey,
    pub stages: Vec<StageBytecodeOwned>,
    pub already_resolved: bool,
}

pub fn collect_submitted_pipeline_jobs(
    tables: &ObjectTables,
    dev_handle: u64,
    per_list_touches: &[Vec<RecordedTouch>],
) -> Vec<SubmittedPipelineJob> {
    let resolved = tables
        .devices
        .get(&dev_handle)
        .map(|dev| &dev.resolved_pipelines);
    let mut seen_in_batch: BTreeSet<(ContentDigest, DrawVariantKey)> = BTreeSet::new();
    let mut jobs = Vec::new();
    for touches in per_list_touches {
        for touch in touches {
            let key = (touch.descriptor.pipeline_digest, touch.variant.clone());
            let already_resolved = resolved.is_some_and(|map| map.contains_key(&key));
            if !seen_in_batch.insert(key) {
                continue;
            }
            let mut stages = Vec::with_capacity(touch.descriptor.stage_digests.len());
            for &(stage, digest) in &touch.descriptor.stage_digests {
                if let Some(stored) = tables.shader_store.entries.get(&digest) {
                    stages.push(StageBytecodeOwned {
                        stage,
                        digest,
                        bytes: Arc::clone(&stored.bytes),
                    });
                }
            }
            jobs.push(SubmittedPipelineJob {
                descriptor: Arc::clone(&touch.descriptor),
                variant: touch.variant.clone(),
                stages,
                already_resolved,
            });
        }
    }
    jobs
}

struct ShaderCompileGuard<'a> {
    inner: &'a D3D12XInner,
    activity: Option<ShaderCompileActivity>,
    token: Option<u64>,
    track_stall: bool,
    wait_active: bool,
    stall_guard: Option<CompileStallGuard>,
}

impl<'a> ShaderCompileGuard<'a> {
    fn new(
        inner: &'a D3D12XInner,
        activity: Option<ShaderCompileActivity>,
        track_stall: bool,
    ) -> Self {
        Self {
            inner,
            activity: activity.filter(|_| inner.metrics_enabled()),
            token: None,
            track_stall,
            wait_active: false,
            stall_guard: None,
        }
    }

    fn enter_stall_if_needed(&mut self) {
        if self.track_stall && self.stall_guard.is_none() {
            self.stall_guard = self.inner.services.enter_pipeline_compile_stall();
        }
    }

    fn exit_stall(&mut self) {
        drop(self.stall_guard.take());
    }
}

impl CompileActivityObserver for ShaderCompileGuard<'_> {
    fn compile_wait_started(&mut self) {
        self.wait_active = true;
        self.enter_stall_if_needed();
    }

    fn compile_wait_finished(&mut self) {
        self.wait_active = false;
        self.exit_stall();
    }

    fn compile_started(&mut self) {
        self.enter_stall_if_needed();
        if self.token.is_some() {
            return;
        }
        let Some(current) = self.activity else {
            return;
        };
        let token = self.inner.next_shader_compile_token();
        self.token = Some(token);
        self.inner
            .record_dx_metric(DxMetricKind::ShaderCompileStart, 1);
        self.inner.set_shader_compile_activity(token, Some(current));
    }

    fn compile_finished(&mut self) {
        if let Some(token) = self.token.take() {
            self.inner
                .record_dx_metric(DxMetricKind::ShaderCompileDone, 1);
            self.inner.set_shader_compile_activity(token, None);
        }
        if !self.wait_active {
            self.exit_stall();
        }
    }
}

impl Drop for ShaderCompileGuard<'_> {
    fn drop(&mut self) {
        self.compile_finished();
        self.compile_wait_finished();
    }
}

const fn shader_compile_kind(kind: PipelineKind) -> ShaderCompileKind {
    match kind {
        PipelineKind::Compute => ShaderCompileKind::Compute,
        PipelineKind::Graphics => ShaderCompileKind::Graphics,
        PipelineKind::Mesh => ShaderCompileKind::Mesh,
    }
}

const fn digest_prefix(digest: ContentDigest) -> [u8; 4] {
    let bytes = digest.as_bytes();
    [bytes[0], bytes[1], bytes[2], bytes[3]]
}

pub(crate) fn is_compilable_unresolved(job: &SubmittedPipelineJob) -> bool {
    if job.already_resolved {
        return false;
    }
    match job.descriptor.kind {
        PipelineKind::Graphics => true,
        PipelineKind::Compute => job
            .stages
            .iter()
            .any(|stage| stage.stage == ShaderStage::Compute),
        PipelineKind::Mesh => job
            .stages
            .iter()
            .any(|stage| stage.stage == ShaderStage::Mesh),
    }
}

pub(crate) enum SingleJobOutcome {
    Ready(ResolvedPipeline),
    PendingAsync(ContentDigest),
}

fn is_non_blocking_async_job(resolver: &dyn PipelineResolver, job: &SubmittedPipelineJob) -> bool {
    resolver.supports_async_graphics()
        && matches!(
            job.descriptor.kind,
            PipelineKind::Graphics | PipelineKind::Mesh
        )
}

fn resolve_single_job(
    inner: &D3D12XInner,
    resolver: &dyn PipelineResolver,
    job: &SubmittedPipelineJob,
    activity: Option<ShaderCompileActivity>,
    track_stall: bool,
) -> Option<Result<SingleJobOutcome, GfxError>> {
    let mut guard = ShaderCompileGuard::new(inner, activity, track_stall);
    match job.descriptor.kind {
        PipelineKind::Compute => {
            let stage = job
                .stages
                .iter()
                .find(|stage| stage.stage == ShaderStage::Compute)?;
            Some(
                resolver
                    .resolve_compute_observed(&job.descriptor, stage.as_ref(), &mut guard)
                    .map(SingleJobOutcome::Ready),
            )
        }
        PipelineKind::Graphics | PipelineKind::Mesh => {
            if job.descriptor.kind == PipelineKind::Mesh
                && !job
                    .stages
                    .iter()
                    .any(|stage| stage.stage == ShaderStage::Mesh)
            {
                return None;
            }
            let result = resolver.resolve_graphics_non_blocking_observed(
                &job.descriptor,
                &job.variant,
                &job.stages,
                &mut guard,
            );
            Some(result.map(|outcome| match outcome {
                GraphicsResolveOutcome::Ready(pipe) => SingleJobOutcome::Ready(pipe),
                GraphicsResolveOutcome::CompilingAsync { job_key } => {
                    SingleJobOutcome::PendingAsync(job_key)
                }
            }))
        }
    }
}

pub(crate) type JobOutcome = (usize, Option<Result<SingleJobOutcome, GfxError>>);

pub(crate) fn execute_pipeline_job(
    inner: &D3D12XInner,
    resolver: &dyn PipelineResolver,
    job: &SubmittedPipelineJob,
    track_activity: bool,
    batch_total: u32,
    next_batch_index: &AtomicU32,
) -> Option<Result<SingleJobOutcome, GfxError>> {
    let track_stall = is_compilable_unresolved(job);
    let activity = if track_activity && track_stall {
        let batch_index = next_batch_index
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        Some(ShaderCompileActivity {
            kind: shader_compile_kind(job.descriptor.kind),
            digest_prefix: digest_prefix(job.descriptor.pipeline_digest),
            batch_index,
            batch_total,
        })
    } else {
        None
    };
    let outcome = resolve_single_job(inner, resolver, job, activity, track_stall);
    if let Some(Ok(SingleJobOutcome::Ready(ref resolved))) = outcome {
        if !job.already_resolved {
            inner.record_dx_metric(DxMetricKind::ShaderCompiled, 1);
            if resolved.cache_hit || resolved.driver_cache_hit {
                inner.record_dx_metric(DxMetricKind::ShaderCacheHit, 1);
            }
        }
        if !resolved.cache_hit
            && !resolved.driver_cache_hit
            && let Err(err) = resolver.schedule_cache_snapshot()
        {
            eprintln!("uvr-hle-d3d12x: incremental pipeline cache snapshot schedule failed: {err}");
        }
    }
    outcome
}

fn apply_resolved_outcomes(
    inner: &D3D12XInner,
    dev_handle: u64,
    resolver: &dyn PipelineResolver,
    jobs: &[SubmittedPipelineJob],
    outcomes: Vec<JobOutcome>,
) -> PendingAsyncPipelines {
    let mut newly_resolved = Vec::new();
    let mut pending_async = PendingAsyncPipelines::new();
    let mut any_newly_compiled = false;
    let mut any_scheduled_in_job = false;
    for (job_idx, maybe_result) in outcomes {
        let Some(result) = maybe_result else {
            continue;
        };
        let job = &jobs[job_idx];
        match result {
            Ok(SingleJobOutcome::Ready(outcome)) => {
                if !outcome.cache_hit {
                    any_newly_compiled = true;
                    if !outcome.driver_cache_hit {
                        any_scheduled_in_job = true;
                    }
                }
                let descriptor_slots = resolver.pipeline_descriptor_slot_count(outcome.handle);
                let sampler_slots = resolver.pipeline_sampler_slot_count(outcome.handle);
                let table_slot_limits = resolver.pipeline_table_slot_limits(outcome.handle);
                let sampler_table_slot_limits =
                    resolver.pipeline_sampler_table_slot_limits(outcome.handle);
                let inline_samplers = resolver.pipeline_inline_samplers(outcome.handle);
                let usage = ResolvedPipelineUsage::from_resolver(resolver, outcome.handle)
                    .with_depth_stencil_writes(&job.descriptor.depth_stencil);
                let workgroup_size = resolver.compute_workgroup_size(outcome.handle);
                newly_resolved.push(ResolvedPipelineEntry {
                    key: (job.descriptor.pipeline_digest, job.variant.clone()),
                    handle: outcome.handle,
                    descriptor_slots,
                    sampler_slots,
                    table_slot_limits,
                    sampler_table_slot_limits,
                    inline_samplers,
                    sampled_image_bindings: resolver
                        .pipeline_fixed_sampled_image_bindings(outcome.handle),
                    storage_image_bindings: resolver
                        .pipeline_fixed_storage_image_bindings(outcome.handle),
                    usage,
                    workgroup_size,
                });
            }
            Ok(SingleJobOutcome::PendingAsync(job_key)) => {
                pending_async.insert(job.descriptor.pipeline_digest, &job.variant, job_key);
            }
            Err(err) => {
                if inner.should_log_resolution_failure(
                    job.descriptor.pipeline_digest,
                    job.variant.clone(),
                ) {
                    if !job.already_resolved {
                        inner.record_dx_metric(DxMetricKind::ShaderCompileFailed, 1);
                    }
                    eprintln!(
                        "uvr-hle-d3d12x: lazy pipeline compilation skipped for {}: {err}",
                        job.descriptor.pipeline_digest
                    );
                }
            }
        }
    }
    if !newly_resolved.is_empty()
        && let Err(err) = inner
            .tables
            .apply_resolved_pipelines(dev_handle, newly_resolved)
    {
        eprintln!("uvr-hle-d3d12x: failed storing resolved pipelines: {err}");
    }
    if any_newly_compiled
        && !any_scheduled_in_job
        && let Err(err) = resolver.schedule_cache_snapshot()
    {
        eprintln!("uvr-hle-d3d12x: incremental pipeline cache snapshot schedule failed: {err}");
    }
    pending_async
}

pub fn resolve_submitted_pipelines(
    inner: &D3D12XInner,
    dev_handle: u64,
    resolver: &dyn PipelineResolver,
    jobs: &[SubmittedPipelineJob],
) -> PendingAsyncPipelines {
    if jobs.is_empty() {
        return PendingAsyncPipelines::new();
    }
    let mut async_indices = Vec::new();
    let mut sync_indices = Vec::new();
    for (job_idx, job) in jobs.iter().enumerate() {
        if is_non_blocking_async_job(resolver, job) {
            async_indices.push(job_idx);
        } else {
            sync_indices.push(job_idx);
        }
    }
    let next_batch_index = AtomicU32::new(0);
    let mut outcomes = Vec::with_capacity(jobs.len());
    for job_idx in async_indices {
        let outcome =
            execute_pipeline_job(inner, resolver, &jobs[job_idx], false, 0, &next_batch_index);
        outcomes.push((job_idx, outcome));
    }
    if !sync_indices.is_empty() {
        let unresolved_sync = sync_indices
            .iter()
            .filter(|&&idx| is_compilable_unresolved(&jobs[idx]))
            .count();
        let track_activity = inner.metrics_enabled();
        let batch_total = if track_activity {
            u32::try_from(unresolved_sync).unwrap_or(u32::MAX)
        } else {
            0
        };
        outcomes.extend(run_pipeline_jobs(
            &PipelineJobBatch {
                inner,
                resolver,
                jobs,
                track_activity,
                batch_total,
                next_batch_index: &next_batch_index,
            },
            sync_indices,
            unresolved_sync,
        ));
    }
    outcomes.sort_unstable_by_key(|&(job_idx, _)| job_idx);
    apply_resolved_outcomes(inner, dev_handle, resolver, jobs, outcomes)
}
