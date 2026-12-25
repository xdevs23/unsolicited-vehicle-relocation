// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::Instant;

use uvr_gfx_core::{BufferHandle, QueueRole};
use uvr_runtime_core::{DxMetricKind, SubmitStage};

use crate::error::D3D12XError;
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_submit_prepare::PreparedExecution;
use crate::resource_materialize::materialize_recorded_ops_resources;
use crate::state::{D3D12XInner, RecordedCmdOp};
use crate::submit_profile::SubmitProfile;
use crate::tables_msg::SubmitTranslateInput;
use crate::uma_mirror::UmaStagingPrep;
use crate::uma_readability::LiveUmaReadabilityMap;
use crate::uma_staging_pool::{
    create_uma_staging_buffer, destroy_uma_staging_buffer, uma_prep_staging_bytes,
};
use crate::uma_upload_metrics::record_dirty_tracker_state;
use crate::uma_upload_pipeline::prepare_uma_and_flushes;

pub(crate) struct GpuWorkInflightGuard<'a> {
    inner: &'a D3D12XInner,
}

impl<'a> GpuWorkInflightGuard<'a> {
    pub(crate) fn enter(inner: &'a D3D12XInner) -> Self {
        inner.record_dx_metric(DxMetricKind::GpuWorkStart, 1);
        Self { inner }
    }
}

impl Drop for GpuWorkInflightGuard<'_> {
    fn drop(&mut self) {
        self.inner.record_dx_metric(DxMetricKind::GpuWorkDone, 1);
    }
}

pub(crate) struct SubmitRequest {
    pub queue_handle: u64,
    pub dev_handle: u64,
    pub role: QueueRole,
    pub recorded_ops: Arc<[RecordedCmdOp]>,
    pub live_guest_mem: bool,
    pub pending_async: PendingAsyncPipelines,
}

fn allocate_uma_staging(
    inner: &D3D12XInner,
    dev_handle: u64,
    uma_prep: Option<&UmaStagingPrep>,
) -> Result<Option<(BufferHandle, u64)>, D3D12XError> {
    let (Some(prep), Some(required_size)) = (uma_prep, uma_prep_staging_bytes(uma_prep)) else {
        return Ok(None);
    };
    let Some(alloc_size) = inner.tables.select_uma_staging_alloc(
        dev_handle,
        Arc::clone(&prep.gpu_device),
        required_size,
    )?
    else {
        return Ok(None);
    };
    let buffer = create_uma_staging_buffer(prep.gpu_device.as_ref(), alloc_size)?;
    Ok(Some((buffer, alloc_size)))
}

pub(crate) fn prepare_execution_submission(
    inner: &D3D12XInner,
    request: SubmitRequest,
    profile: &SubmitProfile,
) -> Result<PreparedExecution, D3D12XError> {
    let SubmitRequest {
        queue_handle,
        dev_handle,
        role,
        recorded_ops,
        live_guest_mem,
        pending_async,
    } = request;
    let page_store = inner.physical_page_store();
    let readability = LiveUmaReadabilityMap::snapshot(page_store.as_deref(), profile)?;
    let uncovered_heap_staging = profile.time_excluding(
        SubmitStage::Materialize,
        &[SubmitStage::ReadabilitySnapshot, SubmitStage::Probe],
        || {
            materialize_recorded_ops_resources(
                inner,
                dev_handle,
                Arc::clone(&recorded_ops),
                live_guest_mem,
                &readability,
            )
        },
    )?;
    let snapshot_requested_at = Instant::now();
    let mut snapshot = profile.time(SubmitStage::DirtyPlan, || {
        inner.tables.snapshot_submit_prep(
            dev_handle,
            Arc::clone(&recorded_ops),
            live_guest_mem,
            uncovered_heap_staging,
            readability.title_memory(),
        )
    })?;
    profile
        .detail()
        .add_snapshot_timing(snapshot_requested_at, &snapshot.timing);
    if live_guest_mem && !snapshot.pooled_raw_uma.is_empty() {
        snapshot.pooled_raw_uma.retain_readable(&readability)?;
    }
    let (preupload, uma_prep, resolved_flushes) = prepare_uma_and_flushes(
        inner,
        dev_handle,
        role,
        snapshot.uma_snapshot,
        &snapshot.flush_snapshot,
        &readability,
    )?;
    record_dirty_tracker_state(
        inner,
        snapshot.flush_snapshot.dirty_tracker.as_deref(),
        page_store.as_deref(),
    );
    let new_uma_staging = profile.time(SubmitStage::Upload, || {
        allocate_uma_staging(inner, dev_handle, uma_prep.as_ref())
    })?;
    let gpu_dev_for_cleanup = uma_prep.as_ref().map(|p| Arc::clone(&p.gpu_device));
    let translate_input = SubmitTranslateInput {
        queue_handle,
        dev_handle,
        role,
        recorded_ops,
        live_guest_mem,
        pending_async,
        desc_cache: snapshot.desc_cache,
        pooled_raw_uma: snapshot.pooled_raw_uma,
        uma_prep,
        new_uma_staging,
        resolved_flushes,
        preupload,
        page_store: readability.shared_page_store(inner),
    };
    let translated = profile.time(SubmitStage::Translate, || {
        inner.tables.translate_submit_execution(translate_input)
    });
    if translated.is_err()
        && let (Some(gpu_dev), Some((buf, _))) = (gpu_dev_for_cleanup, new_uma_staging)
    {
        destroy_uma_staging_buffer(gpu_dev.as_ref(), buf);
    }
    translated
}
