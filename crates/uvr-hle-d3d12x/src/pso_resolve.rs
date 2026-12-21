// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use uvr_gfx_core::{
    ContentDigest, DrawSequence, DrawVariantKey, GfxError, InlineSamplerBinding, PipelineHandle,
    PipelineKind, PipelineResolver, PipelineStateDescriptor, ResolvedPipeline, ShaderStage,
    StageBytecodeRef,
};
use uvr_runtime_core::{DxMetricKind, ShaderCompileActivity, ShaderCompileKind};

use crate::error::D3D12XError;
use crate::state::{D3D12XInner, ObjectTables, RecordedTouch};

pub fn record_and_dispatch_touches(
    inner: &D3D12XInner,
    per_list_touches: &[Vec<RecordedTouch>],
) -> Result<(), D3D12XError> {
    let mut telemetry = inner.lock_telemetry()?;
    let submit_ordinal = telemetry.next_submit_ordinal()?;
    if per_list_touches.iter().all(Vec::is_empty) {
        return Ok(());
    }
    let mut emitted = Vec::new();
    for (list_idx, touches) in per_list_touches.iter().enumerate() {
        let list_index = u32::try_from(list_idx).map_err(|_| D3D12XError::InvalidArgument)?;
        for (draw_idx, touch) in touches.iter().enumerate() {
            let draw_ordinal = u32::try_from(draw_idx).map_err(|_| D3D12XError::InvalidArgument)?;
            let seq = DrawSequence {
                submit_ordinal,
                list_index,
                draw_ordinal,
            };
            if let Some(event) =
                telemetry.record_touch(&touch.descriptor, touch.variant.clone(), seq)
            {
                emitted.push(event);
            }
        }
    }
    if !emitted.is_empty() {
        let consumers = inner.snapshot_telemetry_consumers()?;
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
    pub stages: Vec<(ShaderStage, ContentDigest, Arc<[u8]>)>,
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
                    stages.push((stage, digest, Arc::clone(&stored.bytes)));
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
    token: Option<u64>,
}

impl Drop for ShaderCompileGuard<'_> {
    fn drop(&mut self) {
        if let Some(token) = self.token {
            self.inner
                .record_dx_metric(DxMetricKind::ShaderCompileDone, 1);
            self.inner.set_shader_compile_activity(token, None);
        }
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

fn is_compilable_unresolved(job: &SubmittedPipelineJob) -> bool {
    if job.already_resolved {
        return false;
    }
    match job.descriptor.kind {
        PipelineKind::Graphics => true,
        PipelineKind::Compute => job
            .stages
            .iter()
            .any(|(stage, _, _)| *stage == ShaderStage::Compute),
        PipelineKind::Mesh => job
            .stages
            .iter()
            .any(|(stage, _, _)| *stage == ShaderStage::Mesh),
    }
}

fn with_shader_compile_guard<T>(
    inner: &D3D12XInner,
    activity: Option<ShaderCompileActivity>,
    f: impl FnOnce() -> T,
) -> T {
    let active_activity = activity.filter(|_| inner.metrics_enabled());
    let token = active_activity.map(|_| inner.next_shader_compile_token());
    let guard = ShaderCompileGuard { inner, token };
    if let (Some(token), Some(current)) = (guard.token, active_activity) {
        guard
            .inner
            .record_dx_metric(DxMetricKind::ShaderCompileStart, 1);
        guard
            .inner
            .set_shader_compile_activity(token, Some(current));
    }
    f()
}

fn resolve_single_job(
    inner: &D3D12XInner,
    resolver: &dyn PipelineResolver,
    job: &SubmittedPipelineJob,
    activity: Option<ShaderCompileActivity>,
) -> Option<Result<ResolvedPipeline, GfxError>> {
    match job.descriptor.kind {
        PipelineKind::Compute => {
            let (_, digest, bytes) = job
                .stages
                .iter()
                .find(|(stage, _, _)| *stage == ShaderStage::Compute)?;
            let stage_ref = StageBytecodeRef {
                stage: ShaderStage::Compute,
                digest: *digest,
                bytes: bytes.as_ref(),
            };
            Some(with_shader_compile_guard(inner, activity, || {
                resolver.resolve_compute(&job.descriptor, stage_ref)
            }))
        }
        PipelineKind::Graphics | PipelineKind::Mesh => {
            if job.descriptor.kind == PipelineKind::Mesh
                && !job
                    .stages
                    .iter()
                    .any(|(stage, _, _)| *stage == ShaderStage::Mesh)
            {
                return None;
            }
            let stage_refs: Vec<StageBytecodeRef<'_>> = job
                .stages
                .iter()
                .map(|(stage, digest, bytes)| StageBytecodeRef {
                    stage: *stage,
                    digest: *digest,
                    bytes: bytes.as_ref(),
                })
                .collect();
            Some(with_shader_compile_guard(inner, activity, || {
                resolver.resolve_graphics(&job.descriptor, &job.variant, &stage_refs)
            }))
        }
    }
}

struct ResolvedPipelineEntry {
    key: (ContentDigest, DrawVariantKey),
    handle: PipelineHandle,
    descriptor_slots: Option<u32>,
    sampler_slots: Option<u32>,
    table_slot_limits: Option<Vec<(u32, u32)>>,
    sampler_table_slot_limits: Option<Vec<(u32, u32)>>,
    inline_samplers: Option<Vec<InlineSamplerBinding>>,
    uses_sampler_heap: bool,
    uses_global_va_table: bool,
    uses_buffer_stride_table: bool,
    workgroup_size: Option<[u32; 3]>,
}

type JobOutcome = (usize, Option<Result<ResolvedPipeline, GfxError>>);

fn execute_pipeline_job(
    inner: &D3D12XInner,
    resolver: &dyn PipelineResolver,
    job: &SubmittedPipelineJob,
    track_activity: bool,
    batch_total: u32,
    next_batch_index: &AtomicU32,
) -> Option<Result<ResolvedPipeline, GfxError>> {
    let activity = if track_activity && is_compilable_unresolved(job) {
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
    let outcome = resolve_single_job(inner, resolver, job, activity);
    if let Some(Ok(ref resolved)) = outcome {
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

fn run_pipeline_jobs_parallel(
    inner: &D3D12XInner,
    resolver: &dyn PipelineResolver,
    jobs: &[SubmittedPipelineJob],
    worker_count: usize,
    track_activity: bool,
    batch_total: u32,
    next_batch_index: &AtomicU32,
) -> Vec<JobOutcome> {
    let next_job = AtomicUsize::new(0);
    let mut merged = Vec::with_capacity(jobs.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let next_job_ref = &next_job;
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let job_idx = next_job_ref.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(job_idx) else {
                        break;
                    };
                    let outcome = execute_pipeline_job(
                        inner,
                        resolver,
                        job,
                        track_activity,
                        batch_total,
                        next_batch_index,
                    );
                    local.push((job_idx, outcome));
                }
                local
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(local) => merged.extend(local),
                Err(_) => {
                    eprintln!("uvr-hle-d3d12x: pipeline compile worker thread panicked");
                }
            }
        }
    });
    merged.sort_unstable_by_key(|&(job_idx, _)| job_idx);
    merged
}

fn store_resolved_entries(
    inner: &D3D12XInner,
    dev_handle: u64,
    newly_resolved: Vec<ResolvedPipelineEntry>,
) {
    if newly_resolved.is_empty() {
        return;
    }
    let Ok(mut tables) = inner.lock_tables() else {
        return;
    };
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    for entry in newly_resolved {
        dev.resolved_pipelines.extend([(entry.key, entry.handle)]);
        if let Some(descriptor_slots) = entry.descriptor_slots {
            dev.pipeline_descriptor_slots
                .extend([(entry.handle, descriptor_slots)]);
        }
        if let Some(sampler_slots) = entry.sampler_slots {
            dev.pipeline_sampler_slots
                .extend([(entry.handle, sampler_slots)]);
        }
        if let Some(table_slot_limits) = entry.table_slot_limits {
            dev.pipeline_table_slot_limits
                .extend([(entry.handle, table_slot_limits)]);
        }
        if let Some(sampler_table_slot_limits) = entry.sampler_table_slot_limits {
            dev.pipeline_sampler_table_slot_limits
                .extend([(entry.handle, sampler_table_slot_limits)]);
        }
        if let Some(inline_samplers) = entry.inline_samplers
            && !inline_samplers.is_empty()
        {
            dev.pipeline_inline_samplers
                .extend([(entry.handle, inline_samplers)]);
        }
        dev.pipeline_uses_sampler_heap
            .extend([(entry.handle, entry.uses_sampler_heap)]);
        dev.pipeline_uses_global_va_table
            .extend([(entry.handle, entry.uses_global_va_table)]);
        dev.pipeline_uses_buffer_stride_table
            .extend([(entry.handle, entry.uses_buffer_stride_table)]);
        if let Some(local_size) = entry.workgroup_size {
            dev.pipeline_workgroup_sizes
                .extend([(entry.handle, local_size)]);
        }
    }
}

fn apply_resolved_outcomes(
    inner: &D3D12XInner,
    dev_handle: u64,
    resolver: &dyn PipelineResolver,
    jobs: &[SubmittedPipelineJob],
    outcomes: Vec<JobOutcome>,
) {
    let mut newly_resolved = Vec::new();
    let mut any_newly_compiled = false;
    let mut any_scheduled_in_job = false;
    for (job_idx, maybe_result) in outcomes {
        let Some(result) = maybe_result else {
            continue;
        };
        let job = &jobs[job_idx];
        match result {
            Ok(outcome) => {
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
                let uses_sampler_heap = resolver.pipeline_uses_sampler_heap(outcome.handle);
                let uses_global_va_table = resolver.pipeline_uses_global_va_table(outcome.handle);
                let uses_buffer_stride_table =
                    resolver.pipeline_uses_buffer_stride_table(outcome.handle);
                let workgroup_size = resolver.compute_workgroup_size(outcome.handle);
                newly_resolved.push(ResolvedPipelineEntry {
                    key: (job.descriptor.pipeline_digest, job.variant.clone()),
                    handle: outcome.handle,
                    descriptor_slots,
                    sampler_slots,
                    table_slot_limits,
                    sampler_table_slot_limits,
                    inline_samplers,
                    uses_sampler_heap,
                    uses_global_va_table,
                    uses_buffer_stride_table,
                    workgroup_size,
                });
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
    store_resolved_entries(inner, dev_handle, newly_resolved);
    if any_newly_compiled
        && !any_scheduled_in_job
        && let Err(err) = resolver.schedule_cache_snapshot()
    {
        eprintln!("uvr-hle-d3d12x: incremental pipeline cache snapshot schedule failed: {err}");
    }
}

pub fn resolve_submitted_pipelines(
    inner: &D3D12XInner,
    dev_handle: u64,
    resolver: &dyn PipelineResolver,
    jobs: &[SubmittedPipelineJob],
) {
    if jobs.is_empty() {
        return;
    }
    let unresolved_count = jobs
        .iter()
        .filter(|job| is_compilable_unresolved(job))
        .count();
    let track_activity = inner.metrics_enabled();
    let batch_total = if track_activity {
        u32::try_from(unresolved_count).unwrap_or(u32::MAX)
    } else {
        0
    };
    let max_workers = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let worker_count = max_workers.min(unresolved_count);
    let next_batch_index = AtomicU32::new(0);
    let outcomes: Vec<JobOutcome> = if worker_count <= 1 {
        jobs.iter()
            .enumerate()
            .map(|(job_idx, job)| {
                let outcome = execute_pipeline_job(
                    inner,
                    resolver,
                    job,
                    track_activity,
                    batch_total,
                    &next_batch_index,
                );
                (job_idx, outcome)
            })
            .collect()
    } else {
        run_pipeline_jobs_parallel(
            inner,
            resolver,
            jobs,
            worker_count,
            track_activity,
            batch_total,
            &next_batch_index,
        )
    };
    apply_resolved_outcomes(inner, dev_handle, resolver, jobs, outcomes);
}
