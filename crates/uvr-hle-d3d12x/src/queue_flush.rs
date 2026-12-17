// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};
use uvr_runtime_core::PhysicalPageStore;

use crate::abi::{format_block_dim, format_bytes_per_element};
use crate::error::D3D12XError;
use crate::queue_ops_descriptors::collect_table_descriptors;
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, ObjectTables, RecordedBufferImageCopy,
    RecordedCmdOp, RootBindingView, RootViewSource, TableScanLimit,
};
use crate::uma_read::read_live_uma_bytes;

const D3D12_MAX_ROOT_CBV_BYTES: u64 = 4096 * 16;

pub type PersistentFlushJob = (Arc<dyn GraphicsDevice>, BufferHandle, u64, Vec<u8>);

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

struct FlushCollector<'a> {
    tables: &'a ObjectTables,
    dev_handle: u64,
    live_guest_mem: bool,
    page_store: Option<&'a dyn PhysicalPageStore>,
    seen: BTreeSet<(u64, u64, u64)>,
    flushes: Vec<PersistentFlushJob>,
}

impl FlushCollector<'_> {
    fn push(&mut self, handle: u64, offset: u64, size: Option<u64>) -> Result<(), D3D12XError> {
        let Some(res) = self.tables.resources.get(&handle) else {
            return Ok(());
        };
        let (Some(gdev), Some(gbuf)) = (res.gpu_device.as_ref(), res.gpu_buffer) else {
            return Ok(());
        };
        let offset = offset.min(res.byte_size);
        let remaining = res.byte_size.saturating_sub(offset);
        let eff_len = size.map_or(remaining, |s| s.min(remaining));
        if eff_len == 0 || !self.seen.insert((handle, offset, eff_len)) {
            return Ok(());
        }
        let offset_usize = usize::try_from(offset).map_err(|_| D3D12XError::InvalidArgument)?;
        let eff_len_usize = usize::try_from(eff_len).map_err(|_| D3D12XError::OutOfMemory)?;
        if res.map_count > 0
            && let Some(backing) = res.cpu_backing.as_ref()
            && let Some(bytes) = backing.read_at(offset_usize, eff_len_usize)
            && !bytes.is_empty()
        {
            self.flushes.push((Arc::clone(gdev), gbuf, offset, bytes));
        } else if res.is_uma_backed && res.cpu_backing.is_none() && res.gpu_va != 0 {
            let src_addr = res
                .gpu_va
                .checked_add(offset)
                .ok_or(D3D12XError::InvalidArgument)?;
            if let Some(bytes) = read_live_uma_bytes(src_addr, eff_len_usize, self.page_store)? {
                self.flushes.push((Arc::clone(gdev), gbuf, offset, bytes));
            }
        }
        Ok(())
    }

    fn push_root_bindings(&mut self, bindings: RootBindingView<'_>) -> Result<(), D3D12XError> {
        for view in bindings.root_views {
            if let RootViewSource::Resource { handle, offset } = view.source {
                self.push(handle, offset, Some(D3D12_MAX_ROOT_CBV_BYTES))?;
            }
        }
        for &(param_idx, base_gpu_handle) in bindings.root_tables {
            let slot_limit = match self.tables.effective_table_slot_limit(
                self.dev_handle,
                bindings.pipeline_digest,
                bindings.variant,
                bindings.root_signature,
                param_idx,
            ) {
                TableScanLimit::Skip => continue,
                TableScanLimit::Bounded(n) => Some(n),
                TableScanLimit::Unbounded => None,
            };
            for (_, desc) in collect_table_descriptors(
                self.tables,
                self.dev_handle,
                base_gpu_handle,
                self.live_guest_mem,
                slot_limit,
            ) {
                if let CbvSrvUavDescriptor::Buffer {
                    resource_handle,
                    offset,
                    size,
                } = desc
                {
                    self.push(resource_handle, offset, (size > 0).then_some(size))?;
                }
            }
        }
        Ok(())
    }
}

pub fn collect_mapped_source_flushes(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Vec<PersistentFlushJob>, D3D12XError> {
    let mut collector = FlushCollector {
        tables,
        dev_handle,
        live_guest_mem,
        page_store,
        seen: BTreeSet::new(),
        flushes: Vec::new(),
    };
    for op in recorded_ops {
        match op {
            RecordedCmdOp::CopyBufferRegion {
                src_resource,
                src_offset,
                num_bytes,
                ..
            } => collector.push(*src_resource, *src_offset, Some(*num_bytes))?,
            RecordedCmdOp::CopyResource { src_resource, .. } => {
                collector.push(*src_resource, 0, None)?;
            }
            RecordedCmdOp::CopyBufferToImage(copy) => {
                let size = buffer_image_copy_bytes(tables, copy);
                collector.push(copy.buffer_resource, copy.buffer_offset, size)?;
            }
            RecordedCmdOp::Draw { state, .. } | RecordedCmdOp::DrawIndexed { state, .. } => {
                for vb in state.vertex_buffers.iter().flatten() {
                    if let BufferSource::Resource { handle, offset } = vb.source {
                        collector.push(handle, offset, (vb.size > 0).then_some(vb.size))?;
                    }
                }
                if let Some(BoundIndexBuffer {
                    source: BufferSource::Resource { handle, offset },
                    size,
                    ..
                }) = state.index_buffer
                {
                    collector.push(handle, offset, (size > 0).then_some(size))?;
                }
                collector.push_root_bindings(state.root_bindings())?;
            }
            RecordedCmdOp::Dispatch(state) => {
                collector.push_root_bindings(state.root_bindings())?;
            }
            RecordedCmdOp::CopyImageToBuffer(_)
            | RecordedCmdOp::CopyImage { .. }
            | RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. } => {}
        }
    }
    Ok(collector.flushes)
}
