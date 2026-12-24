// SPDX-License-Identifier: MIT

use uvr_guest_mem::try_write_bytes;

use crate::in_flight_writes::WritePublicationId;
use crate::memory_value::RecordedWriteValue;
use crate::queue_ops_query::QueryType;
use crate::state::{D3D12XInner, RecordedCmdOp};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PendingGuestWriteKind {
    WriteValue(RecordedWriteValue),
    QueryBytes(Vec<u8>),
    CopyBytes(Vec<u8>),
    QueryTimestamps { num_queries: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PendingValueWrite {
    pub(crate) address: u64,
    pub(crate) kind: PendingGuestWriteKind,
}

#[derive(Debug)]
pub(crate) struct ValueWriteBatch {
    pub(crate) publication: Option<WritePublicationId>,
    pub(crate) writes: Vec<PendingValueWrite>,
}

impl ValueWriteBatch {
    pub(crate) fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }
}

pub(crate) fn collect_recorded_value_writes(
    recorded_ops: &[RecordedCmdOp],
    query_writes: Vec<(usize, PendingValueWrite)>,
    live_guest_mem: bool,
    publication: Option<WritePublicationId>,
) -> ValueWriteBatch {
    if !live_guest_mem {
        return ValueWriteBatch {
            publication,
            writes: Vec::new(),
        };
    }
    let mut ordered: Vec<(usize, PendingValueWrite)> = recorded_ops
        .iter()
        .enumerate()
        .filter_map(|(op_index, op)| match *op {
            RecordedCmdOp::WriteValue { address, kind } => Some((
                op_index,
                PendingValueWrite {
                    address,
                    kind: PendingGuestWriteKind::WriteValue(kind),
                },
            )),
            _ => None,
        })
        .collect();
    if !query_writes.is_empty() {
        ordered.extend(query_writes);
        ordered.sort_by_key(|(op_index, _)| *op_index);
    }
    ValueWriteBatch {
        publication,
        writes: ordered.into_iter().map(|(_, write)| write).collect(),
    }
}

pub(crate) fn apply_value_writes(inner: &D3D12XInner, writes: &[PendingValueWrite]) {
    for write in writes {
        let result = match &write.kind {
            PendingGuestWriteKind::WriteValue(RecordedWriteValue::Value32(value)) => {
                let bytes = value.to_le_bytes();
                // SAFETY: Unavoidable to write a 32-bit guest marker value at a raw UMA address; `address` is verified 4-byte aligned so it never crosses a page boundary, targets live guest memory in the current process for a GPU-completed command list, and `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                unsafe { try_write_bytes(write.address, &bytes) }
            }
            PendingGuestWriteKind::WriteValue(RecordedWriteValue::Value64(value)) => {
                let bytes = value.to_le_bytes();
                // SAFETY: Unavoidable to write a 64-bit guest marker value at a raw UMA address; `address` is verified 8-byte aligned so it never crosses a page boundary, targets live guest memory in the current process for a GPU-completed command list, and `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                unsafe { try_write_bytes(write.address, &bytes) }
            }
            PendingGuestWriteKind::WriteValue(
                RecordedWriteValue::GpuTimestamp | RecordedWriteValue::SystemTimestamp,
            ) => {
                let bytes = inner.queue_clock_ticks_ns().to_le_bytes();
                // SAFETY: Unavoidable to write a 64-bit guest timestamp at a raw UMA address; `address` is verified 8-byte aligned so it never crosses a page boundary, targets live guest memory in the current process for a GPU-completed command list, and `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                unsafe { try_write_bytes(write.address, &bytes) }
            }
            PendingGuestWriteKind::QueryBytes(bytes) => {
                // SAFETY: Unavoidable to write resolved D3D12 query bytes into a guest UMA destination buffer; `address` is verified 8-byte aligned within the destination resource for a GPU-completed command list, and `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                unsafe { try_write_bytes(write.address, bytes) }
            }
            PendingGuestWriteKind::CopyBytes(bytes) => {
                // SAFETY: Unavoidable to mirror CPU-sourced live UMA CopyMemory bytes into a guest UMA destination buffer after GPU ticket completion; `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                unsafe { try_write_bytes(write.address, bytes) }
            }
            PendingGuestWriteKind::QueryTimestamps { num_queries } => {
                match QueryType::Timestamp
                    .encode_results(*num_queries, || inner.queue_clock_ticks_ns())
                {
                    Ok(bytes) => {
                        // SAFETY: Unavoidable to write resolved D3D12 timestamp query bytes into a guest UMA destination buffer; `address` is verified 8-byte aligned within the destination resource for a GPU-completed command list, and `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                        unsafe { try_write_bytes(write.address, &bytes) }
                    }
                    Err(err) => {
                        eprintln!(
                            "uvr-hle-d3d12x: query timestamp encode failed at 0x{:x}: {err}",
                            write.address
                        );
                        continue;
                    }
                }
            }
        };
        if let Err(err) = result {
            eprintln!(
                "uvr-hle-d3d12x: WriteValue failed at 0x{:x}: {err}",
                write.address
            );
        }
    }
}
