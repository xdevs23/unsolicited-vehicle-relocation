// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use ash::vk;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum HeapSetKind {
    StorageBuffer,
    SampledImage,
    StorageImage,
}

#[derive(Clone, Copy)]
pub(crate) enum PendingHeapWrite {
    Buffer(vk::DescriptorBufferInfo),
    Image(vk::DescriptorImageInfo),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorWritePayload {
    Buffer { start: usize, len: usize },
    Image { start: usize, len: usize },
}

impl DescriptorWritePayload {
    #[must_use]
    pub(crate) const fn len(self) -> usize {
        match self {
            Self::Buffer { len, .. } | Self::Image { len, .. } => len,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DescriptorWriteRun {
    pub kind: HeapSetKind,
    pub start_index: u32,
    pub payload: DescriptorWritePayload,
}

pub(crate) struct CoalescedDescriptorWrites {
    pub buffer_infos: Vec<vk::DescriptorBufferInfo>,
    pub image_infos: Vec<vk::DescriptorImageInfo>,
    pub runs: Vec<DescriptorWriteRun>,
}

#[must_use]
pub(crate) fn coalesce_descriptor_write_runs(
    pending_writes: BTreeMap<(HeapSetKind, u32), PendingHeapWrite>,
) -> CoalescedDescriptorWrites {
    let mut buffer_infos = Vec::new();
    let mut image_infos = Vec::new();
    let mut runs: Vec<DescriptorWriteRun> = Vec::new();

    for ((kind, index), write) in pending_writes {
        let (is_buffer, info_pos) = match write {
            PendingHeapWrite::Buffer(info) => {
                let pos = buffer_infos.len();
                buffer_infos.push(info);
                (true, pos)
            }
            PendingHeapWrite::Image(info) => {
                let pos = image_infos.len();
                image_infos.push(info);
                (false, pos)
            }
        };

        let merged = runs.last_mut().is_some_and(|last| {
            let expected_index = u32::try_from(last.payload.len())
                .ok()
                .and_then(|len| last.start_index.checked_add(len));
            if last.kind != kind || expected_index != Some(index) {
                return false;
            }
            match (&mut last.payload, is_buffer) {
                (DescriptorWritePayload::Buffer { start, len }, true)
                    if *start + *len == info_pos =>
                {
                    *len += 1;
                    true
                }
                (DescriptorWritePayload::Image { start, len }, false)
                    if *start + *len == info_pos =>
                {
                    *len += 1;
                    true
                }
                _ => false,
            }
        });

        if !merged {
            let payload = if is_buffer {
                DescriptorWritePayload::Buffer {
                    start: info_pos,
                    len: 1,
                }
            } else {
                DescriptorWritePayload::Image {
                    start: info_pos,
                    len: 1,
                }
            };
            runs.push(DescriptorWriteRun {
                kind,
                start_index: index,
                payload,
            });
        }
    }

    CoalescedDescriptorWrites {
        buffer_infos,
        image_infos,
        runs,
    }
}

pub(crate) fn for_each_contiguous_meta_run<E>(
    meta_writes: &BTreeMap<u32, [u32; 2]>,
    mut emit: impl FnMut(u32, &[u8]) -> Result<(), E>,
) -> Result<(), E> {
    let mut run_start: Option<u32> = None;
    let mut expected_next: Option<u32> = None;
    let mut run_bytes = Vec::new();

    for (&index, &[stride, offset_shift]) in meta_writes {
        if expected_next != Some(index) {
            if let Some(start) = run_start {
                emit(start, &run_bytes)?;
                run_bytes.clear();
            }
            run_start = Some(index);
        }
        run_bytes.extend_from_slice(&stride.to_le_bytes());
        run_bytes.extend_from_slice(&offset_shift.to_le_bytes());
        expected_next = index.checked_add(1);
    }

    if let Some(start) = run_start {
        emit(start, &run_bytes)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "resource_heap_batch_tests.rs"]
mod tests;
