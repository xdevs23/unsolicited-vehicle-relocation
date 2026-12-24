// SPDX-License-Identifier: MIT

use std::slice;
use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_actor::fork_join;
use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, MemoryBudgetSnapshot, MemoryPressure, QueueRole,
    RecordedGpuOp, SubmissionTicket,
};
use uvr_runtime_core::{SubmitStage, SurfaceLayoutCalculator, UmaUploadSource};

use crate::abi::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
use crate::error::D3D12XError;
use crate::fence_cascade::dedup_tickets_by_role;
use crate::pso_enums::decode_dxgi_format;
use crate::queue_flush::{ResolvedSourceFlushes, SourceFlushSnapshot, resolve_source_flushes};
use crate::state::D3D12XInner;
use crate::uma_image_chunks::preupload_overflow_uma_image_chunks;
use crate::uma_image_layout::PreparedImageLayout;
use crate::uma_image_pack::pack_uma_image_candidates_prepared;
use crate::uma_image_source_read::ImagePackContext;
use crate::uma_image_stream::{BackgroundImageBudget, BackgroundImageReport};
use crate::uma_image_sync::{
    ImageDigestCommit, ImageUnreadableCommit, PendingImageUpload, UmaImageCandidate,
};
use crate::uma_mirror::{UmaStagingPrep, UmaStagingSnapshot, pack_uma_staging};
use crate::uma_readability::LiveUmaReadabilityMap;
use crate::uma_staging_pool::{
    UmaChunkStagingSlot, create_uma_staging_buffer, destroy_uma_staging_buffer,
};
use crate::uma_upload_metrics::record_uma_upload;

#[derive(Default)]
pub(crate) struct UmaImagePreuploadResult {
    pub tickets: Vec<SubmissionTicket>,
    pub digest_commits: Vec<ImageDigestCommit>,
    pub unreadable_commits: Vec<ImageUnreadableCommit>,
    pub background_images: BackgroundImageReport,
}

impl UmaImagePreuploadResult {
    #[must_use]
    pub(crate) fn uploaded_images(&self) -> Vec<ImageHandle> {
        self.digest_commits
            .iter()
            .filter(|commit| commit.uploaded)
            .map(|commit| commit.image)
            .collect()
    }
}

pub(crate) struct PreparedImageChunk {
    pub candidates: Vec<UmaImageCandidate>,
    pub layouts: Vec<PreparedImageLayout>,
}

struct PackedChunk {
    upload_role: QueueRole,
    bytes: Vec<u8>,
    uploads: Vec<PendingImageUpload>,
    digest_commits: Vec<ImageDigestCommit>,
    unreadable_commits: Vec<ImageUnreadableCommit>,
    background_staged_bytes: u64,
}

#[must_use]
pub(crate) fn chunk_upload_role(
    candidates: &[UmaImageCandidate],
    fallback_role: QueueRole,
) -> QueueRole {
    let has_depth_stencil = candidates.iter().any(|cand| {
        cand.is_depth_stencil
            || (cand.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
            || decode_dxgi_format(cand.desc.format).is_depth_stencil()
    });
    if has_depth_stencil {
        match fallback_role {
            QueueRole::Transfer => QueueRole::Graphics,
            QueueRole::Graphics | QueueRole::Compute => fallback_role,
        }
    } else {
        QueueRole::Transfer
    }
}

pub(crate) const fn is_pressure_elevated(snapshot: &MemoryBudgetSnapshot) -> bool {
    matches!(
        snapshot.pressure,
        Some(MemoryPressure::Elevated | MemoryPressure::Critical)
    )
}

pub(crate) fn is_memory_pressure_elevated(gpu_dev: &dyn GraphicsDevice) -> bool {
    match gpu_dev.refresh_memory_budgets() {
        Ok(snapshot) => is_pressure_elevated(&snapshot),
        Err(_) => false,
    }
}

fn pack_chunk(
    req: &ChunkUploadRequest<'_>,
    chunk: &PreparedImageChunk,
) -> Result<PackedChunk, D3D12XError> {
    let upload_role = chunk_upload_role(&chunk.candidates, req.fallback_role);
    let mut bytes = Vec::new();
    let packed = req.readability.profile().time(SubmitStage::ReadHash, || {
        pack_uma_image_candidates_prepared(
            &chunk.candidates,
            &chunk.layouts,
            &ImagePackContext {
                layout_calc: req.layout_calc,
                readability: req.readability,
                background: req.background,
            },
            &mut bytes,
        )
    })?;
    req.readability
        .profile()
        .detail()
        .count_images_hashed_unchanged(packed.hashed_unchanged);
    Ok(PackedChunk {
        upload_role,
        bytes,
        uploads: packed.uploads,
        digest_commits: packed.digest_commits,
        unreadable_commits: packed.unreadable_commits,
        background_staged_bytes: packed.background_staged_bytes,
    })
}

struct ChunkStagingPool<'a> {
    inner: &'a D3D12XInner,
    dev_handle: u64,
    gpu_dev: &'a dyn GraphicsDevice,
    slots: [Option<UmaChunkStagingSlot>; 2],
    default_capacity: u64,
    max_single: u64,
    used_slot: bool,
    returned: bool,
}

impl<'a> ChunkStagingPool<'a> {
    fn acquire(
        inner: &'a D3D12XInner,
        dev_handle: u64,
        gpu_dev: &'a dyn GraphicsDevice,
        budget: u64,
    ) -> Result<Self, D3D12XError> {
        let caps = gpu_dev.capabilities();
        let max_buf = caps
            .limits
            .max_buffer_size
            .unwrap_or(caps.limits.max_memory_allocation_size);
        let max_single = max_buf.min(caps.limits.max_memory_allocation_size);
        let slots = inner.tables.take_uma_chunk_staging_slots(dev_handle)?;
        Ok(Self {
            inner,
            dev_handle,
            gpu_dev,
            slots,
            default_capacity: budget.min(max_single),
            max_single,
            used_slot: false,
            returned: false,
        })
    }

    fn acquire_slot(
        &mut self,
        slot_idx: usize,
        required: u64,
    ) -> Result<BufferHandle, D3D12XError> {
        if let Some(slot) = self.slots[slot_idx].as_mut() {
            if slot.capacity >= required {
                if let Some(ticket) = slot.in_flight.take()
                    && !self
                        .gpu_dev
                        .is_ticket_completed(ticket)
                        .map_err(D3D12XError::from)?
                {
                    self.gpu_dev
                        .wait_ticket(ticket)
                        .map_err(D3D12XError::from)?;
                }
                self.used_slot = true;
                return Ok(slot.buffer);
            }
            let old = slot.buffer;
            self.slots[slot_idx] = None;
            destroy_uma_staging_buffer(self.gpu_dev, old);
        }
        let alloc_size = if required < self.default_capacity / 2 {
            required
                .checked_next_power_of_two()
                .unwrap_or(required)
                .min(self.default_capacity)
                .min(self.max_single)
        } else {
            required.max(self.default_capacity).min(self.max_single)
        };
        let buffer = create_uma_staging_buffer(self.gpu_dev, alloc_size)?;
        self.slots[slot_idx] = Some(UmaChunkStagingSlot {
            buffer,
            capacity: alloc_size,
            in_flight: None,
        });
        self.used_slot = true;
        Ok(buffer)
    }

    fn record_in_flight(&mut self, slot_idx: usize, ticket: SubmissionTicket) {
        if let Some(slot) = self.slots[slot_idx].as_mut() {
            slot.in_flight = Some(ticket);
        }
    }

    fn release_to_device(&mut self) {
        if self.returned {
            return;
        }
        self.returned = true;
        let slots = std::mem::take(&mut self.slots);
        if !slots.iter().any(Option::is_some) {
            return;
        }
        if is_memory_pressure_elevated(self.gpu_dev) {
            for slot in slots.into_iter().flatten() {
                destroy_uma_staging_buffer(self.gpu_dev, slot.buffer);
            }
            return;
        }
        match self.inner.tables.return_uma_chunk_staging_slots(
            self.dev_handle,
            slots,
            self.used_slot,
        ) {
            Ok(displaced) => {
                for buf in displaced {
                    destroy_uma_staging_buffer(self.gpu_dev, buf);
                }
            }
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed returning UMA chunk staging slots: {err}");
                for slot in slots.into_iter().flatten() {
                    destroy_uma_staging_buffer(self.gpu_dev, slot.buffer);
                }
            }
        }
    }
}

impl Drop for ChunkStagingPool<'_> {
    fn drop(&mut self) {
        self.release_to_device();
    }
}

struct ChunkUploader<'a> {
    inner: &'a D3D12XInner,
    gpu_dev: &'a dyn GraphicsDevice,
    background: &'a BackgroundImageBudget,
    staging_pool: ChunkStagingPool<'a>,
    slot_idx: usize,
    tickets: Vec<SubmissionTicket>,
    digest_commits: Vec<ImageDigestCommit>,
    unreadable_commits: Vec<ImageUnreadableCommit>,
}

impl ChunkUploader<'_> {
    fn upload_and_submit(&mut self, packed: PackedChunk) -> Result<(), D3D12XError> {
        if packed.bytes.is_empty() || packed.uploads.is_empty() {
            self.digest_commits.extend(packed.digest_commits);
            self.unreadable_commits.extend(packed.unreadable_commits);
            return Ok(());
        }
        let upload_started = (packed.background_staged_bytes > 0).then(Instant::now);
        let byte_len_u64 =
            u64::try_from(packed.bytes.len()).map_err(|_| D3D12XError::OutOfMemory)?;
        let staging = self
            .staging_pool
            .acquire_slot(self.slot_idx, byte_len_u64)?;
        let upload_info = self
            .gpu_dev
            .upload_buffer_owned(staging, 0, packed.bytes)
            .map_err(D3D12XError::from)?;
        let mut copy_ops = Vec::with_capacity(packed.uploads.len());
        for upload in &packed.uploads {
            copy_ops.push(RecordedGpuOp::CopyBufferToImage(
                upload.into_copy_op(staging),
            ));
        }
        let waits: &[SubmissionTicket] = match &upload_info.ticket {
            Some(ticket) => slice::from_ref(ticket),
            None => &[],
        };
        let ticket = self
            .gpu_dev
            .submit_ops(packed.upload_role, &copy_ops, waits)
            .map_err(D3D12XError::from)?;
        if let Some(started) = upload_started {
            let scaled = started
                .elapsed()
                .as_nanos()
                .saturating_mul(u128::from(packed.background_staged_bytes.min(byte_len_u64)))
                / u128::from(byte_len_u64.max(1));
            self.background.add_elapsed(Duration::from_nanos(
                u64::try_from(scaled).unwrap_or(u64::MAX),
            ));
        }
        self.staging_pool.record_in_flight(self.slot_idx, ticket);
        self.slot_idx ^= 1;
        self.tickets.push(ticket);
        self.digest_commits.extend(packed.digest_commits);
        self.unreadable_commits.extend(packed.unreadable_commits);
        record_uma_upload(
            self.inner,
            UmaUploadSource::Images,
            upload_info.bytes_copied,
        );
        Ok(())
    }

    fn finish(mut self) -> UmaImagePreuploadResult {
        self.staging_pool.release_to_device();
        UmaImagePreuploadResult {
            tickets: dedup_tickets_by_role(self.tickets),
            digest_commits: self.digest_commits,
            unreadable_commits: self.unreadable_commits,
            background_images: BackgroundImageReport::default(),
        }
    }
}

pub(crate) struct ChunkUploadRequest<'a> {
    pub inner: &'a D3D12XInner,
    pub dev_handle: u64,
    pub gpu_dev: &'a dyn GraphicsDevice,
    pub fallback_role: QueueRole,
    pub budget: u64,
    pub layout_calc: Option<&'a dyn SurfaceLayoutCalculator>,
    pub readability: &'a LiveUmaReadabilityMap<'a>,
    pub background: &'a BackgroundImageBudget,
}

pub(crate) fn run_pipelined_chunk_uploads(
    req: &ChunkUploadRequest<'_>,
    chunks: &[PreparedImageChunk],
) -> Result<UmaImagePreuploadResult, D3D12XError> {
    if chunks.is_empty() {
        return Ok(UmaImagePreuploadResult::default());
    }
    let staging_pool =
        ChunkStagingPool::acquire(req.inner, req.dev_handle, req.gpu_dev, req.budget)?;
    let mut uploader = ChunkUploader {
        inner: req.inner,
        gpu_dev: req.gpu_dev,
        background: req.background,
        staging_pool,
        slot_idx: 0,
        tickets: Vec::with_capacity(chunks.len()),
        digest_commits: Vec::new(),
        unreadable_commits: Vec::new(),
    };

    let upload = |uploader: &mut ChunkUploader<'_>, packed| {
        req.readability
            .profile()
            .time(SubmitStage::Upload, || uploader.upload_and_submit(packed))
    };
    let mut pending: Option<PackedChunk> = None;
    for chunk in chunks {
        if let Some(prev) = pending.take() {
            let mut prev_slot = Some(prev);
            let (pack_res, upload_res) = match fork_join(
                || pack_chunk(req, chunk),
                || match prev_slot.take() {
                    Some(prev_chunk) => upload(&mut uploader, prev_chunk),
                    None => Ok(()),
                },
            ) {
                Ok(pair) => pair,
                Err(err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: chunk upload fork_join failed, running serially: {err}"
                    );
                    let upload_res = match prev_slot.take() {
                        Some(prev_chunk) => upload(&mut uploader, prev_chunk),
                        None => Ok(()),
                    };
                    let pack_res = pack_chunk(req, chunk);
                    (pack_res, upload_res)
                }
            };
            upload_res?;
            pending = Some(pack_res?);
        } else {
            pending = Some(pack_chunk(req, chunk)?);
        }
    }
    if let Some(last) = pending {
        upload(&mut uploader, last)?;
    }
    Ok(uploader.finish())
}

fn run_uma_stage(
    inner: &D3D12XInner,
    dev_handle: u64,
    role: QueueRole,
    uma_snapshot: Option<UmaStagingSnapshot>,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<(UmaImagePreuploadResult, Option<UmaStagingPrep>), D3D12XError> {
    let Some(mut snap) = uma_snapshot else {
        return Ok((UmaImagePreuploadResult::default(), None));
    };
    let background = Arc::clone(&snap.background_images);
    let mut preupload =
        preupload_overflow_uma_image_chunks(inner, dev_handle, role, &mut snap, readability)?;
    let uma_prep = pack_uma_staging(&inner.services, snap, readability)?;
    preupload.background_images = background.report();
    Ok((preupload, uma_prep))
}

pub(crate) fn prepare_uma_and_flushes(
    inner: &D3D12XInner,
    dev_handle: u64,
    role: QueueRole,
    uma_snapshot: Option<UmaStagingSnapshot>,
    flush_snapshot: &SourceFlushSnapshot,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<
    (
        UmaImagePreuploadResult,
        Option<UmaStagingPrep>,
        ResolvedSourceFlushes,
    ),
    D3D12XError,
> {
    let overlap = uma_snapshot
        .as_ref()
        .is_some_and(|snap| snap.image_candidates.len() > 1)
        && !flush_snapshot.candidates.is_empty();
    if overlap {
        let mut uma_slot = uma_snapshot;
        let (flushes_res, uma_res) = match fork_join(
            || resolve_source_flushes(flush_snapshot, readability),
            || run_uma_stage(inner, dev_handle, role, uma_slot.take(), readability),
        ) {
            Ok(pair) => pair,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: UMA/flush fork_join failed, running serially: {err}");
                let uma_res = run_uma_stage(inner, dev_handle, role, uma_slot.take(), readability);
                let flushes_res = resolve_source_flushes(flush_snapshot, readability);
                (flushes_res, uma_res)
            }
        };
        let (preupload, uma_prep) = uma_res?;
        Ok((preupload, uma_prep, flushes_res?))
    } else {
        let (preupload, uma_prep) =
            run_uma_stage(inner, dev_handle, role, uma_snapshot, readability)?;
        let resolved_flushes = resolve_source_flushes(flush_snapshot, readability)?;
        Ok((preupload, uma_prep, resolved_flushes))
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "tests_uma_upload_pipeline.rs"]
pub(crate) mod tests;
