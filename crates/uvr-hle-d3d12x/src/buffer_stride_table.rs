// SPDX-License-Identifier: MIT

#[path = "buffer_stride_table_pool.rs"]
mod pool;

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BufferHandle,
    BufferStrideTableEntry, DescriptorBindingWrite, DescriptorResourceRef, GraphicsDevice,
    RecordedGpuOp, pack_buffer_stride_table,
};
use uvr_runtime_core::UmaUploadSource;

pub(crate) use self::pool::{
    BufferStrideTableReleaseToken, BufferStrideTableReservation, BufferStrideTableReservationGuard,
    BufferStrideTableState, destroy_buffer_stride_table_buffer,
};
use crate::error::D3D12XError;
use crate::queue_flush::PersistentFlushJob;
use crate::state::ObjectTables;
use crate::uma_upload_metrics::FlushAttribution;

pub(crate) struct BufferStrideBatch {
    alignment: usize,
    bytes: Vec<u8>,
    dedup: HashMap<Vec<BufferStrideTableEntry>, (u64, u64)>,
    pending_binds: Vec<(usize, u64, u64)>,
    failed: bool,
}

impl BufferStrideBatch {
    #[must_use]
    pub(crate) fn new(min_storage_offset_alignment: u64) -> Self {
        Self {
            alignment: usize::try_from(min_storage_offset_alignment.max(4)).unwrap_or(4),
            bytes: Vec::new(),
            dedup: HashMap::new(),
            pending_binds: Vec::new(),
            failed: false,
        }
    }

    fn append_entries(&mut self, entries: &[BufferStrideTableEntry]) -> Option<(u64, u64)> {
        let rem = self.bytes.len() % self.alignment;
        if rem != 0 {
            let pad = self.alignment - rem;
            let aligned_len = self.bytes.len().checked_add(pad)?;
            self.bytes.try_reserve(pad).ok()?;
            self.bytes.resize(aligned_len, 0);
        }
        let offset = u64::try_from(self.bytes.len()).ok()?;
        let packed = pack_buffer_stride_table(entries)?;
        let range = u64::try_from(packed.len()).ok()?;
        self.bytes.try_reserve(packed.len()).ok()?;
        self.bytes.extend_from_slice(&packed);
        Some((offset, range))
    }

    pub(crate) fn record_bind(&mut self, bind_op_idx: usize, entries: &[BufferStrideTableEntry]) {
        if self.failed {
            return;
        }
        if let Some(&(offset, range)) = self.dedup.get(entries) {
            self.pending_binds.push((bind_op_idx, offset, range));
            return;
        }
        let Some((offset, range)) = self.append_entries(entries) else {
            self.failed = true;
            return;
        };
        self.dedup.extend([(entries.to_vec(), (offset, range))]);
        self.pending_binds.push((bind_op_idx, offset, range));
    }
}

pub(crate) struct BufferStrideTableSync {
    pub reservation: Option<BufferStrideTableReservation>,
    pub retired_buffer: Option<(Arc<dyn GraphicsDevice>, BufferHandle)>,
}

pub(crate) fn sync_buffer_stride_table(
    tables: &mut ObjectTables,
    dev_handle: u64,
    batch: BufferStrideBatch,
    gpu_ops: &mut [RecordedGpuOp],
    flushes: &mut Vec<PersistentFlushJob>,
) -> Result<BufferStrideTableSync, D3D12XError> {
    if batch.failed {
        return Err(D3D12XError::OutOfMemory);
    }
    let empty = BufferStrideTableSync {
        reservation: None,
        retired_buffer: None,
    };
    let (Some(gpu_dev), Some(dev)) = (
        (!batch.pending_binds.is_empty())
            .then(|| tables.gpu_device_for(dev_handle))
            .flatten(),
        tables.devices.get_mut(&dev_handle),
    ) else {
        return Ok(empty);
    };
    for &(op_idx, _, _) in &batch.pending_binds {
        if !matches!(gpu_ops.get(op_idx), Some(RecordedGpuOp::BindDescriptors(_))) {
            return Err(D3D12XError::RuntimeFault);
        }
    }
    let (reservation, replaced_buf) = dev
        .buffer_stride_table
        .reserve_slot(gpu_dev.as_ref(), batch.bytes)?;
    if let Some(ref uploaded) = reservation.uploaded_bytes {
        flushes.push((
            Arc::clone(&gpu_dev),
            reservation.buffer,
            0,
            uploaded.clone(),
            FlushAttribution::Source(UmaUploadSource::LookupTables),
        ));
    }
    for (op_idx, offset, range) in batch.pending_binds {
        let Some(RecordedGpuOp::BindDescriptors(bind)) = gpu_ops.get_mut(op_idx) else {
            dev.buffer_stride_table
                .release_reservation(reservation.release_token());
            if let Some(old_buf) = replaced_buf {
                destroy_buffer_stride_table_buffer(gpu_dev.as_ref(), old_buf);
            }
            return Err(D3D12XError::RuntimeFault);
        };
        bind.writes.push(DescriptorBindingWrite {
            set: BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
            binding: BUFFER_STRIDE_TABLE_BINDING,
            resource: DescriptorResourceRef::Buffer {
                buffer: reservation.buffer,
                offset,
                range,
            },
        });
    }
    Ok(BufferStrideTableSync {
        reservation: Some(reservation),
        retired_buffer: replaced_buf.map(|buf| (gpu_dev, buf)),
    })
}

#[cfg(test)]
#[path = "tests_buffer_stride_table.rs"]
mod tests;
