// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk::{self, Handle};

use crate::resource_heap_batch::{
    DescriptorWritePayload, DescriptorWriteRun, HeapSetKind, PendingHeapWrite,
    coalesce_descriptor_write_runs, for_each_contiguous_meta_run,
};

fn buf_write(raw_handle: u64, offset: u64) -> PendingHeapWrite {
    PendingHeapWrite::Buffer(
        vk::DescriptorBufferInfo::default()
            .buffer(vk::Buffer::from_raw(raw_handle))
            .offset(offset)
            .range(64),
    )
}

fn img_write(raw_handle: u64, layout: vk::ImageLayout) -> PendingHeapWrite {
    PendingHeapWrite::Image(
        vk::DescriptorImageInfo::default()
            .image_view(vk::ImageView::from_raw(raw_handle))
            .image_layout(layout),
    )
}

#[test]
fn coalesces_contiguous_descriptor_writes_and_splits_gaps_and_kinds() {
    let mut pending = BTreeMap::new();
    pending.extend([
        ((HeapSetKind::StorageBuffer, 4), buf_write(104, 16)),
        ((HeapSetKind::StorageBuffer, 5), buf_write(105, 32)),
        ((HeapSetKind::StorageBuffer, 6), buf_write(106, 48)),
        ((HeapSetKind::StorageBuffer, 10), buf_write(110, 64)),
        (
            (HeapSetKind::SampledImage, 6),
            img_write(206, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        ),
        (
            (HeapSetKind::SampledImage, 7),
            img_write(207, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        ),
        (
            (HeapSetKind::SampledImage, 11),
            img_write(211, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        ),
        (
            (HeapSetKind::StorageImage, 7),
            img_write(307, vk::ImageLayout::GENERAL),
        ),
        (
            (HeapSetKind::StorageImage, 8),
            img_write(308, vk::ImageLayout::GENERAL),
        ),
        (
            (HeapSetKind::StorageImage, 12),
            img_write(312, vk::ImageLayout::GENERAL),
        ),
    ]);

    let coalesced = coalesce_descriptor_write_runs(pending);
    assert_eq!(
        coalesced.runs,
        vec![
            DescriptorWriteRun {
                kind: HeapSetKind::StorageBuffer,
                start_index: 4,
                payload: DescriptorWritePayload::Buffer { start: 0, len: 3 },
            },
            DescriptorWriteRun {
                kind: HeapSetKind::StorageBuffer,
                start_index: 10,
                payload: DescriptorWritePayload::Buffer { start: 3, len: 1 },
            },
            DescriptorWriteRun {
                kind: HeapSetKind::SampledImage,
                start_index: 6,
                payload: DescriptorWritePayload::Image { start: 0, len: 2 },
            },
            DescriptorWriteRun {
                kind: HeapSetKind::SampledImage,
                start_index: 11,
                payload: DescriptorWritePayload::Image { start: 2, len: 1 },
            },
            DescriptorWriteRun {
                kind: HeapSetKind::StorageImage,
                start_index: 7,
                payload: DescriptorWritePayload::Image { start: 3, len: 2 },
            },
            DescriptorWriteRun {
                kind: HeapSetKind::StorageImage,
                start_index: 12,
                payload: DescriptorWritePayload::Image { start: 5, len: 1 },
            },
        ]
    );

    let buf_handles: Vec<u64> = coalesced
        .buffer_infos
        .iter()
        .map(|info| info.buffer.as_raw())
        .collect();
    assert_eq!(buf_handles, vec![104, 105, 106, 110]);

    let img_handles: Vec<u64> = coalesced
        .image_infos
        .iter()
        .map(|info| info.image_view.as_raw())
        .collect();
    assert_eq!(img_handles, vec![206, 207, 211, 307, 308, 312]);
}

#[test]
fn never_merges_adjacent_indices_across_different_heap_set_kinds() {
    let mut pending = BTreeMap::new();
    pending.extend([
        ((HeapSetKind::StorageBuffer, 0), buf_write(1, 0)),
        (
            (HeapSetKind::SampledImage, 1),
            img_write(2, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        ),
        (
            (HeapSetKind::StorageImage, 2),
            img_write(3, vk::ImageLayout::GENERAL),
        ),
    ]);

    let coalesced = coalesce_descriptor_write_runs(pending);
    assert_eq!(
        coalesced.runs,
        vec![
            DescriptorWriteRun {
                kind: HeapSetKind::StorageBuffer,
                start_index: 0,
                payload: DescriptorWritePayload::Buffer { start: 0, len: 1 },
            },
            DescriptorWriteRun {
                kind: HeapSetKind::SampledImage,
                start_index: 1,
                payload: DescriptorWritePayload::Image { start: 0, len: 1 },
            },
            DescriptorWriteRun {
                kind: HeapSetKind::StorageImage,
                start_index: 2,
                payload: DescriptorWritePayload::Image { start: 1, len: 1 },
            },
        ]
    );
}

#[test]
fn handles_empty_and_u32_max_boundary_in_descriptor_and_meta_runs() {
    let empty = coalesce_descriptor_write_runs(BTreeMap::new());
    assert_eq!(empty.runs, Vec::new());
    assert!(empty.buffer_infos.is_empty());
    assert!(empty.image_infos.is_empty());

    let mut boundary_desc = BTreeMap::new();
    boundary_desc.extend([
        ((HeapSetKind::StorageBuffer, u32::MAX - 1), buf_write(9, 0)),
        ((HeapSetKind::StorageBuffer, u32::MAX), buf_write(10, 0)),
        (
            (HeapSetKind::SampledImage, 0),
            img_write(11, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        ),
    ]);
    let coalesced = coalesce_descriptor_write_runs(boundary_desc);
    assert_eq!(
        coalesced.runs,
        vec![
            DescriptorWriteRun {
                kind: HeapSetKind::StorageBuffer,
                start_index: u32::MAX - 1,
                payload: DescriptorWritePayload::Buffer { start: 0, len: 2 },
            },
            DescriptorWriteRun {
                kind: HeapSetKind::SampledImage,
                start_index: 0,
                payload: DescriptorWritePayload::Image { start: 0, len: 1 },
            },
        ]
    );

    let mut meta = BTreeMap::new();
    meta.extend([
        (2, [16, 0]),
        (3, [32, 4]),
        (8, [64, 8]),
        (u32::MAX, [128, 12]),
    ]);
    let mut emitted = Vec::new();
    let res: Result<(), ()> = for_each_contiguous_meta_run(&meta, |start, bytes| {
        emitted.push((start, bytes.to_vec()));
        Ok(())
    });
    assert_eq!(res, Ok(()));
    assert_eq!(emitted.len(), 3);
    assert_eq!(emitted[0].0, 2);
    assert_eq!(
        emitted[0].1,
        [
            16u32.to_le_bytes(),
            0u32.to_le_bytes(),
            32u32.to_le_bytes(),
            4u32.to_le_bytes(),
        ]
        .concat()
    );
    assert_eq!(emitted[1].0, 8);
    assert_eq!(
        emitted[1].1,
        [64u32.to_le_bytes(), 8u32.to_le_bytes()].concat()
    );
    assert_eq!(emitted[2].0, u32::MAX);
    assert_eq!(
        emitted[2].1,
        [128u32.to_le_bytes(), 12u32.to_le_bytes()].concat()
    );
}
