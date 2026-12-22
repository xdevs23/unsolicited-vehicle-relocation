// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};

use crate::abi::{format_block_dim, format_bytes_per_element};
pub(crate) use crate::buffer_dirty_track::BufferSyncCommits;
pub(crate) use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun, BufferRunData, PersistentFlushJob,
    ResolvedSourceFlushes, SourceFlushSnapshot, bump_buffer_dirty_generation, coalesce_page_ranges,
    commit_uma_buffer_sync, resolve_source_flushes, subtract_page_ranges,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::recorded_ops_use_global_va_table;
use crate::resource_heap_sync::collect_resource_heap_handles;
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, ObjectTables, RecordedBufferImageCopy,
    RecordedCmdOp, RecordedDrawState, RecordedIndirectTarget, RootBindingView, RootViewSource,
};

const D3D12_MAX_ROOT_CBV_BYTES: u64 = 4096 * 16;

fn buffer_image_copy_bytes(tables: &ObjectTables, copy: &RecordedBufferImageCopy) -> Option<u64> {
    let format = tables.resources.get(&copy.image_resource)?.desc.format;
    if format == 0 {
        return None;
    }
    let bpe = format_bytes_per_element(format).max(1);
    let block = format_block_dim(format).max(1);
    let cols = u64::from(copy.row_length_texels.max(copy.image_extent[0]).max(1)).div_ceil(block);
    let rows = u64::from(copy.image_height_texels.max(copy.image_extent[1]).max(1)).div_ceil(block);
    let depth = u64::from(copy.image_extent[2].max(1));
    cols.checked_mul(bpe)?.checked_mul(rows)?.checked_mul(depth)
}

struct PendingBufferSync {
    res_handle: u64,
    gpu_device: Arc<dyn GraphicsDevice>,
    gpu_buffer: BufferHandle,
    byte_size: u64,
    upload_pages: Vec<(u64, u64)>,
    baseline_pages: Vec<(u64, u64)>,
}

struct FlushCollector<'a> {
    tables: &'a ObjectTables,
    dev_handle: u64,
    live_guest_mem: bool,
    by_buffer: HashMap<BufferHandle, usize>,
    pending: Vec<PendingBufferSync>,
    raw_uma_heap_candidates: Vec<BufferFlushCandidate>,
}

impl FlushCollector<'_> {
    fn push_range(
        &mut self,
        handle: u64,
        offset: u64,
        size: Option<u64>,
        upload: bool,
    ) -> Result<(), D3D12XError> {
        let Some(res) = self.tables.resources.get(&handle) else {
            return Ok(());
        };
        let (Some(gdev), Some(gbuf)) = (res.gpu_device.as_ref(), res.gpu_buffer) else {
            return Ok(());
        };
        let has_mapped_backing = res.map_count > 0 && res.cpu_backing.is_some();
        let has_live_uma = res.is_uma_backed && res.cpu_backing.is_none() && res.gpu_va != 0;
        if !has_mapped_backing && !has_live_uma {
            return Ok(());
        }
        let offset = offset.min(res.byte_size);
        let remaining = res.byte_size.saturating_sub(offset);
        let eff_len = size.map_or(remaining, |s| s.min(remaining));
        if eff_len == 0 {
            return Ok(());
        }
        let end_byte = offset
            .checked_add(eff_len)
            .ok_or(D3D12XError::InvalidArgument)?;
        let start_page = offset / BUFFER_SYNC_PAGE_SIZE;
        let end_page = (end_byte - 1) / BUFFER_SYNC_PAGE_SIZE + 1;
        let idx = if let Some(existing) = self.by_buffer.get(&gbuf).copied() {
            existing
        } else {
            let next = self.pending.len();
            self.pending.push(PendingBufferSync {
                res_handle: handle,
                gpu_device: Arc::clone(gdev),
                gpu_buffer: gbuf,
                byte_size: res.byte_size,
                upload_pages: Vec::new(),
                baseline_pages: Vec::new(),
            });
            self.by_buffer.extend([(gbuf, next)]);
            next
        };
        let entry = &mut self.pending[idx];
        if upload {
            entry.upload_pages.push((start_page, end_page));
        } else {
            entry.baseline_pages.push((start_page, end_page));
        }
        Ok(())
    }

    fn push_draw_state(
        &mut self,
        desc_cache: &mut DescriptorTableCache,
        state: &RecordedDrawState,
    ) -> Result<(), D3D12XError> {
        for vb in state.vertex_buffers.iter().flatten() {
            if let BufferSource::Resource { handle, offset } = vb.source {
                self.push_range(handle, offset, (vb.size > 0).then_some(vb.size), true)?;
            }
        }
        if let Some(BoundIndexBuffer {
            source: BufferSource::Resource { handle, offset },
            size,
            ..
        }) = state.index_buffer
        {
            self.push_range(handle, offset, (size > 0).then_some(size), true)?;
        }
        self.push_root_bindings(desc_cache, state.root_bindings())
    }

    fn push_root_bindings(
        &mut self,
        desc_cache: &mut DescriptorTableCache,
        bindings: RootBindingView<'_>,
    ) -> Result<(), D3D12XError> {
        for view in bindings.root_views {
            if let RootViewSource::Resource { handle, offset } = view.source {
                self.push_range(handle, offset, Some(D3D12_MAX_ROOT_CBV_BYTES), true)?;
            }
        }
        desc_cache.try_visit_resource_tables(self.tables, bindings, self.live_guest_mem, |desc| {
            if let CbvSrvUavDescriptor::Buffer {
                resource_handle,
                offset,
                size,
                ..
            } = desc
            {
                self.push_range(resource_handle, offset, (size > 0).then_some(size), true)?;
            }
            Ok(())
        })
    }

    fn push_resource_heap_buffers(&mut self, heap_handles: &[u64]) -> Result<(), D3D12XError> {
        for &heap_h in heap_handles {
            if let Some(heap) = self.tables.descriptor_heaps.get(&heap_h) {
                for &(resource_handle, offset, size) in heap.buffer_slots.values() {
                    self.push_range(resource_handle, offset, (size > 0).then_some(size), true)?;
                }
            }
        }
        Ok(())
    }

    fn push_raw_uma_heap_spans(&mut self) {
        let Some(dev) = self.tables.devices.get(&self.dev_handle) else {
            return;
        };
        let Some(gpu_device) = dev.gpu_device.as_ref() else {
            return;
        };
        if dev.raw_uma_heap_buffers.is_empty() {
            return;
        }
        for span in dev.raw_uma_heap_buffers.spans() {
            let end_page = span.byte_size.div_ceil(BUFFER_SYNC_PAGE_SIZE);
            if end_page == 0 {
                continue;
            }
            let sync = dev.buffer_sync.get(&span.buffer);
            let dirty_generation = sync.map_or(0, |s| s.dirty_generation);
            let remap_seq = sync.map_or(0, |s| s.remap_seq);
            let prev_digests = sync.map(|s| Arc::clone(&s.page_digests));
            let armed_runs = sync.map(|s| Arc::clone(&s.armed_runs));
            self.raw_uma_heap_candidates.push(BufferFlushCandidate {
                gpu_device: Arc::clone(gpu_device),
                gpu_buffer: span.buffer,
                byte_size: span.byte_size,
                dirty_generation,
                remap_seq,
                prev_digests,
                armed_runs,
                runs: vec![BufferPageRun {
                    start_page: 0,
                    end_page,
                    upload: true,
                    data: BufferRunData::LiveUma {
                        base_addr: span.base_va,
                    },
                }],
            });
        }
    }

    fn push_global_va_buffers(&mut self) -> Result<(), D3D12XError> {
        let Some(dev) = self.tables.devices.get(&self.dev_handle) else {
            return Ok(());
        };
        for (entry, _) in dev.va_map.all_entries() {
            if entry.buffer.is_some() {
                self.push_range(entry.resource_handle, 0, None, true)?;
            }
        }
        Ok(())
    }

    fn build_candidates(self) -> Result<Vec<BufferFlushCandidate>, D3D12XError> {
        let mut candidates =
            Vec::with_capacity(self.pending.len() + self.raw_uma_heap_candidates.len());
        let dev_sync = self
            .tables
            .devices
            .get(&self.dev_handle)
            .map(|dev| &dev.buffer_sync);
        for mut item in self.pending {
            let Some(res) = self.tables.resources.get(&item.res_handle) else {
                continue;
            };
            coalesce_page_ranges(&mut item.upload_pages);
            coalesce_page_ranges(&mut item.baseline_pages);
            let baseline_only = subtract_page_ranges(&item.baseline_pages, &item.upload_pages);
            let sync = dev_sync.and_then(|map| map.get(&item.gpu_buffer));
            let dirty_generation = sync.map_or(0, |s| s.dirty_generation);
            let remap_seq = sync.map_or(0, |s| s.remap_seq);
            let prev_digests = sync.map(|s| Arc::clone(&s.page_digests));
            let armed_runs = sync.map(|s| Arc::clone(&s.armed_runs));
            let mut runs = Vec::with_capacity(item.upload_pages.len() + baseline_only.len());
            let iter = item
                .upload_pages
                .into_iter()
                .map(|r| (r, true))
                .chain(baseline_only.into_iter().map(|r| (r, false)));
            for ((start_page, end_page), upload) in iter {
                let aligned_start = start_page
                    .checked_mul(BUFFER_SYNC_PAGE_SIZE)
                    .ok_or(D3D12XError::InvalidArgument)?;
                let aligned_end = end_page
                    .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
                    .min(item.byte_size);
                if aligned_end <= aligned_start {
                    continue;
                }
                let data = if res.map_count > 0
                    && let Some(backing) = res.cpu_backing.as_ref()
                {
                    let start_usize =
                        usize::try_from(aligned_start).map_err(|_| D3D12XError::InvalidArgument)?;
                    let len_usize = usize::try_from(aligned_end - aligned_start)
                        .map_err(|_| D3D12XError::OutOfMemory)?;
                    let Some(bytes) = backing.read_at(start_usize, len_usize) else {
                        continue;
                    };
                    BufferRunData::PreRead(bytes)
                } else if res.is_uma_backed && res.cpu_backing.is_none() && res.gpu_va != 0 {
                    BufferRunData::LiveUma {
                        base_addr: res.gpu_va,
                    }
                } else {
                    continue;
                };
                runs.push(BufferPageRun {
                    start_page,
                    end_page,
                    upload,
                    data,
                });
            }
            if !runs.is_empty() {
                candidates.push(BufferFlushCandidate {
                    gpu_device: item.gpu_device,
                    gpu_buffer: item.gpu_buffer,
                    byte_size: item.byte_size,
                    dirty_generation,
                    remap_seq,
                    prev_digests,
                    armed_runs,
                    runs,
                });
            }
        }
        candidates.extend(self.raw_uma_heap_candidates);
        Ok(candidates)
    }

    fn push_indirect_op(
        &mut self,
        indirect: &crate::state::RecordedIndirectState,
        desc_cache: &mut DescriptorTableCache,
    ) -> Result<(), D3D12XError> {
        let arg_bytes = self
            .tables
            .command_signatures
            .get(&indirect.command_signature)
            .and_then(|sig| {
                u64::from(indirect.max_command_count).checked_mul(u64::from(sig.byte_stride))
            });
        self.push_range(
            indirect.arg_buffer_resource,
            indirect.arg_buffer_offset,
            arg_bytes,
            true,
        )?;
        if let Some(count_res) = indirect.count_buffer_resource {
            self.push_range(count_res, indirect.count_buffer_offset, Some(4), true)?;
        }
        match &indirect.target {
            RecordedIndirectTarget::Graphics(state) => self.push_draw_state(desc_cache, state),
            RecordedIndirectTarget::Compute(state) => {
                self.push_root_bindings(desc_cache, state.root_bindings())
            }
        }
    }

    fn push_op(
        &mut self,
        op: &RecordedCmdOp,
        desc_cache: &mut DescriptorTableCache,
    ) -> Result<(), D3D12XError> {
        match op {
            RecordedCmdOp::CopyBufferRegion {
                dst_resource,
                dst_offset,
                src_resource,
                src_offset,
                num_bytes,
            } => {
                self.push_range(*src_resource, *src_offset, Some(*num_bytes), true)?;
                if self
                    .tables
                    .resources
                    .get(src_resource)
                    .and_then(|r| r.gpu_buffer)
                    .is_some()
                {
                    self.push_range(*dst_resource, *dst_offset, Some(*num_bytes), false)?;
                }
            }
            RecordedCmdOp::CopyResource {
                dst_resource,
                src_resource,
            } => {
                self.push_range(*src_resource, 0, None, true)?;
                if let (Some(src), Some(dst)) = (
                    self.tables.resources.get(src_resource),
                    self.tables.resources.get(dst_resource),
                ) && src.gpu_image.is_none()
                    && dst.gpu_image.is_none()
                    && src.gpu_buffer.is_some()
                    && dst.gpu_buffer.is_some()
                {
                    let copy_size = src.byte_size.min(dst.byte_size);
                    self.push_range(*dst_resource, 0, Some(copy_size), false)?;
                }
            }
            RecordedCmdOp::CopyBufferToImage(copy) => {
                let size = buffer_image_copy_bytes(self.tables, copy);
                self.push_range(copy.buffer_resource, copy.buffer_offset, size, true)?;
            }
            RecordedCmdOp::CopyImageToBuffer(copy) => {
                if self
                    .tables
                    .resources
                    .get(&copy.image_resource)
                    .and_then(|r| r.gpu_image)
                    .is_some()
                {
                    let size = buffer_image_copy_bytes(self.tables, copy);
                    self.push_range(copy.buffer_resource, copy.buffer_offset, size, false)?;
                }
            }
            RecordedCmdOp::Draw { state, .. }
            | RecordedCmdOp::DrawIndexed { state, .. }
            | RecordedCmdOp::DispatchMesh { state, .. } => {
                self.push_draw_state(desc_cache, state)?;
            }
            RecordedCmdOp::Dispatch(state) => {
                self.push_root_bindings(desc_cache, state.root_bindings())?;
            }
            RecordedCmdOp::FillBuffer {
                resource,
                offset,
                size,
                ..
            } => {
                self.push_range(*resource, *offset, Some(*size), false)?;
            }
            RecordedCmdOp::ExecuteIndirect(indirect) => {
                self.push_indirect_op(indirect, desc_cache)?;
            }
            RecordedCmdOp::CopyImage { .. }
            | RecordedCmdOp::ResolveSubresource { .. }
            | RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. }
            | RecordedCmdOp::WriteValue { .. } => {}
        }
        Ok(())
    }
}

pub(crate) fn snapshot_source_flushes(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> Result<SourceFlushSnapshot, D3D12XError> {
    let mut collector = FlushCollector {
        tables,
        dev_handle,
        live_guest_mem,
        by_buffer: HashMap::new(),
        pending: Vec::new(),
        raw_uma_heap_candidates: Vec::new(),
    };
    for op in recorded_ops {
        collector.push_op(op, desc_cache)?;
    }
    if recorded_ops_use_global_va_table(tables, dev_handle, recorded_ops) {
        collector.push_global_va_buffers()?;
    }
    let heap_handles = collect_resource_heap_handles(tables, dev_handle, recorded_ops);
    if !heap_handles.is_empty() {
        collector.push_resource_heap_buffers(&heap_handles)?;
        collector.push_raw_uma_heap_spans();
    }
    let dirty_tracker = tables
        .devices
        .get(&dev_handle)
        .map(|dev| Arc::clone(&dev.uma_dirty_tracker));
    Ok(SourceFlushSnapshot {
        candidates: collector.build_candidates()?,
        dirty_tracker,
    })
}
