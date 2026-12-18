// SPDX-License-Identifier: MIT

use uvr_guest_mem::try_write_bytes;

use crate::queue_clock::queue_clock_ticks_ns;
use crate::state::RecordedCmdOp;
use crate::state_ops::RecordedWriteValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PendingValueWrite {
    pub(crate) address: u64,
    pub(crate) kind: RecordedWriteValue,
}

pub(crate) fn collect_recorded_value_writes(
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> Vec<PendingValueWrite> {
    if !live_guest_mem {
        return Vec::new();
    }
    recorded_ops
        .iter()
        .filter_map(|op| match *op {
            RecordedCmdOp::WriteValue { address, kind } => {
                Some(PendingValueWrite { address, kind })
            }
            _ => None,
        })
        .collect()
}

pub(crate) fn apply_value_writes(writes: &[PendingValueWrite]) {
    for write in writes {
        let result = match write.kind {
            RecordedWriteValue::Value32(value) => {
                let bytes = value.to_le_bytes();
                // SAFETY: Unavoidable to write a 32-bit guest marker value at a raw UMA address; `address` is verified 4-byte aligned so it never crosses a page boundary, targets live guest memory in the current process for a GPU-completed command list, and `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                unsafe { try_write_bytes(write.address, &bytes) }
            }
            RecordedWriteValue::Value64(value) => {
                let bytes = value.to_le_bytes();
                // SAFETY: Unavoidable to write a 64-bit guest marker value at a raw UMA address; `address` is verified 8-byte aligned so it never crosses a page boundary, targets live guest memory in the current process for a GPU-completed command list, and `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                unsafe { try_write_bytes(write.address, &bytes) }
            }
            RecordedWriteValue::GpuTimestamp | RecordedWriteValue::SystemTimestamp => {
                let bytes = queue_clock_ticks_ns().to_le_bytes();
                // SAFETY: Unavoidable to write a 64-bit guest timestamp at a raw UMA address; `address` is verified 8-byte aligned so it never crosses a page boundary, targets live guest memory in the current process for a GPU-completed command list, and `try_write_bytes` validates page writability via `process_vm_writev` without faulting on unmapped or read-only pages.
                unsafe { try_write_bytes(write.address, &bytes) }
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
