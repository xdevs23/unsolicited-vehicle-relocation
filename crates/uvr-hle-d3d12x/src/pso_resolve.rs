// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, DrawSequence, DrawVariantKey, GfxError, PipelineErrorKind, PipelineKind,
    PipelineResolver, PipelineStateDescriptor, ResolvedPipeline, ShaderStage, StageBytecodeRef,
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
        PipelineKind::Mesh => false,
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
        PipelineKind::Graphics => {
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
        PipelineKind::Mesh => Some(Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Mesh,
            },
        })),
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
    let track_activity = inner.metrics_enabled();
    let batch_total = if track_activity {
        u32::try_from(
            jobs.iter()
                .filter(|job| is_compilable_unresolved(job))
                .count(),
        )
        .unwrap_or(u32::MAX)
    } else {
        0
    };
    let mut batch_index = 0u32;
    let mut newly_resolved = Vec::new();
    for job in jobs {
        let activity = if track_activity && is_compilable_unresolved(job) {
            batch_index = batch_index.saturating_add(1);
            Some(ShaderCompileActivity {
                kind: shader_compile_kind(job.descriptor.kind),
                digest_prefix: digest_prefix(job.descriptor.pipeline_digest),
                batch_index,
                batch_total,
            })
        } else {
            None
        };
        let Some(result) = resolve_single_job(inner, resolver, job, activity) else {
            continue;
        };
        match result {
            Ok(outcome) => {
                if !outcome.cache_hit {
                    inner.record_dx_metric(DxMetricKind::ShaderCompiled, 1);
                }
                let slot_count = resolver.pipeline_descriptor_slot_count(outcome.handle);
                let workgroup_size = resolver.compute_workgroup_size(outcome.handle);
                newly_resolved.push((
                    (job.descriptor.pipeline_digest, job.variant.clone()),
                    outcome.handle,
                    slot_count,
                    workgroup_size,
                ));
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
        && let Ok(mut tables) = inner.lock_tables()
        && let Some(dev) = tables.devices.get_mut(&dev_handle)
    {
        for (key, handle, slot_count, workgroup_size) in newly_resolved {
            dev.resolved_pipelines.extend([(key, handle)]);
            dev.pipeline_descriptor_slots.extend([(handle, slot_count)]);
            if let Some(local_size) = workgroup_size {
                dev.pipeline_workgroup_sizes.extend([(handle, local_size)]);
            }
        }
    }
}
