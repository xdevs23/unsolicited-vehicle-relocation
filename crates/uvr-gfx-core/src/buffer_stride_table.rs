// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use crate::global_va_table::GLOBAL_VA_TABLE_DESCRIPTOR_SET;
use crate::root_layout::DESCRIPTOR_BINDING_PARAM_STRIDE;

pub const BUFFER_STRIDE_TABLE_DESCRIPTOR_SET: u32 = GLOBAL_VA_TABLE_DESCRIPTOR_SET;
pub const BUFFER_STRIDE_TABLE_BINDING: u32 = 1;

pub const BUFFER_STRIDE_TABLE_ZERO_DWORD: u32 = 0;
pub const BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD: u32 = 1;
pub const BUFFER_STRIDE_TABLE_HEADER_DWORDS: u32 = 2;
pub const BUFFER_STRIDE_TABLE_HEADER_BYTES: usize =
    (BUFFER_STRIDE_TABLE_HEADER_DWORDS as usize) * 4;

pub const BUFFER_STRIDE_TABLE_LANE_BASE_DWORD: u32 = 0;
pub const BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD: u32 = 1;
pub const BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD: u32 = 2;
pub const BUFFER_STRIDE_TABLE_LANE_DWORDS: u32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BufferStrideTableEntry {
    pub binding: u32,
    pub stride_bytes: u32,
}

impl BufferStrideTableEntry {
    #[must_use]
    pub const fn new(binding: u32, stride_bytes: u32) -> Self {
        Self {
            binding,
            stride_bytes,
        }
    }
}

#[must_use]
pub fn pack_buffer_stride_table(entries: &[BufferStrideTableEntry]) -> Option<Vec<u8>> {
    let stride_mod = DESCRIPTOR_BINDING_PARAM_STRIDE;
    let lane_slots = usize::try_from(stride_mod).ok()?;
    let mut lane_bounds: Vec<Option<(u32, u32)>> = vec![None; lane_slots];
    let mut max_lane: Option<usize> = None;

    for entry in entries {
        let lane = usize::try_from(entry.binding % stride_mod).ok()?;
        let group = entry.binding / stride_mod;
        max_lane = Some(max_lane.map_or(lane, |cur| cur.max(lane)));
        lane_bounds[lane] = Some(match lane_bounds[lane] {
            None => (group, group),
            Some((lo, hi)) => (lo.min(group), hi.max(group)),
        });
    }

    let lane_count_usize = max_lane.map_or(0, |m| m + 1);
    let lane_count = u32::try_from(lane_count_usize).ok()?;
    let dir_dwords =
        lane_count_usize.checked_mul(usize::try_from(BUFFER_STRIDE_TABLE_LANE_DWORDS).ok()?)?;
    let mut total_dwords = usize::try_from(BUFFER_STRIDE_TABLE_HEADER_DWORDS)
        .ok()?
        .checked_add(dir_dwords)?;

    let mut lane_bases: Vec<(u32, u32, u32)> = Vec::new();
    lane_bases.try_reserve(lane_count_usize).ok()?;
    for bounds in lane_bounds.iter().take(lane_count_usize) {
        if let Some((min_group, max_group)) = *bounds {
            let span = max_group.checked_sub(min_group)?.checked_add(1)?;
            let base = u32::try_from(total_dwords).ok()?;
            total_dwords = total_dwords.checked_add(usize::try_from(span).ok()?)?;
            lane_bases.push((base, min_group, span));
        } else {
            lane_bases.push((0, 0, 0));
        }
    }

    let mut words = Vec::new();
    words.try_reserve(total_dwords).ok()?;
    words.resize(total_dwords, 0u32);
    words[usize::try_from(BUFFER_STRIDE_TABLE_ZERO_DWORD).ok()?] = 0;
    words[usize::try_from(BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD).ok()?] = lane_count;

    let hdr_dwords = usize::try_from(BUFFER_STRIDE_TABLE_HEADER_DWORDS).ok()?;
    let lane_dwords = usize::try_from(BUFFER_STRIDE_TABLE_LANE_DWORDS).ok()?;
    for (lane, &(base, min_group, span)) in lane_bases.iter().enumerate() {
        let dir_off = hdr_dwords.checked_add(lane.checked_mul(lane_dwords)?)?;
        words[dir_off + usize::try_from(BUFFER_STRIDE_TABLE_LANE_BASE_DWORD).ok()?] = base;
        words[dir_off + usize::try_from(BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD).ok()?] =
            min_group;
        words[dir_off + usize::try_from(BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD).ok()?] = span;
    }

    for entry in entries {
        let lane = usize::try_from(entry.binding % stride_mod).ok()?;
        let group = entry.binding / stride_mod;
        let (base, min_group, _span) = lane_bases[lane];
        let rel = group.checked_sub(min_group)?;
        let word_idx = usize::try_from(base.checked_add(rel)?).ok()?;
        words[word_idx] = entry.stride_bytes;
    }

    let total_bytes = total_dwords.checked_mul(4)?;
    let mut bytes = Vec::new();
    bytes.try_reserve(total_bytes).ok()?;
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    Some(bytes)
}

#[must_use]
pub fn lookup_packed_buffer_stride(words: &[u32], binding: u32) -> u32 {
    let Some(&lane_count) = words.get(BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD as usize) else {
        return 0;
    };
    let lane = binding % DESCRIPTOR_BINDING_PARAM_STRIDE;
    let group = binding / DESCRIPTOR_BINDING_PARAM_STRIDE;
    if lane >= lane_count {
        return 0;
    }
    let dir_off = BUFFER_STRIDE_TABLE_HEADER_DWORDS + lane * BUFFER_STRIDE_TABLE_LANE_DWORDS;
    let base = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_BASE_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let min_group = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let group_len = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let rel_group = group.wrapping_sub(min_group);
    if group < min_group || rel_group >= group_len {
        return 0;
    }
    words
        .get(base.wrapping_add(rel_group) as usize)
        .copied()
        .unwrap_or(0)
}

const _: () = {
    assert!(size_of::<BufferStrideTableEntry>() == 8);
    assert!(offset_of!(BufferStrideTableEntry, binding) == 0);
    assert!(offset_of!(BufferStrideTableEntry, stride_bytes) == 4);
    assert!(BUFFER_STRIDE_TABLE_ZERO_DWORD == 0);
    assert!(BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD == 1);
    assert!(BUFFER_STRIDE_TABLE_HEADER_DWORDS == 2);
    assert!(BUFFER_STRIDE_TABLE_HEADER_BYTES == 8);
    assert!(BUFFER_STRIDE_TABLE_LANE_DWORDS == 3);
    assert!(DESCRIPTOR_BINDING_PARAM_STRIDE > 0);
};

#[cfg(test)]
mod tests {
    use super::{
        BUFFER_STRIDE_TABLE_HEADER_BYTES, BufferStrideTableEntry, DESCRIPTOR_BINDING_PARAM_STRIDE,
        lookup_packed_buffer_stride, pack_buffer_stride_table,
    };

    fn words_from_bytes(bytes: &[u8]) -> Vec<u32> {
        let (chunks, rem) = bytes.as_chunks::<4>();
        assert_eq!(rem, []);
        chunks.iter().copied().map(u32::from_le_bytes).collect()
    }

    #[test]
    fn pack_and_lookup_empty_table() {
        let Some(bytes) = pack_buffer_stride_table(&[]) else {
            panic!("empty table must pack");
        };
        assert_eq!(bytes.len(), BUFFER_STRIDE_TABLE_HEADER_BYTES);
        let words = words_from_bytes(&bytes);
        assert_eq!(words, vec![0, 0]);
        assert_eq!(lookup_packed_buffer_stride(&words, 0), 0);
        assert_eq!(lookup_packed_buffer_stride(&words, 1234), 0);
    }

    #[test]
    fn pack_and_lookup_root_and_sparse_table_bindings() {
        let stride = DESCRIPTOR_BINDING_PARAM_STRIDE;
        let entries = [
            BufferStrideTableEntry::new(0, 8),
            BufferStrideTableEntry::new(2, 16),
            BufferStrideTableEntry::new(stride, 32),
            BufferStrideTableEntry::new(3 * stride, 64),
            BufferStrideTableEntry::new(86 * stride + 5, 128),
        ];
        let Some(bytes) = pack_buffer_stride_table(&entries) else {
            panic!("table must pack");
        };
        let words = words_from_bytes(&bytes);
        assert_eq!(lookup_packed_buffer_stride(&words, 0), 8);
        assert_eq!(lookup_packed_buffer_stride(&words, 1), 0);
        assert_eq!(lookup_packed_buffer_stride(&words, 2), 16);
        assert_eq!(lookup_packed_buffer_stride(&words, stride), 32);
        assert_eq!(lookup_packed_buffer_stride(&words, 2 * stride), 0);
        assert_eq!(lookup_packed_buffer_stride(&words, 3 * stride), 64);
        assert_eq!(lookup_packed_buffer_stride(&words, 4 * stride), 0);
        assert_eq!(lookup_packed_buffer_stride(&words, 5), 0);
        assert_eq!(lookup_packed_buffer_stride(&words, 85 * stride + 5), 0);
        assert_eq!(lookup_packed_buffer_stride(&words, 86 * stride + 5), 128);
        assert_eq!(lookup_packed_buffer_stride(&words, 87 * stride + 5), 0);
        assert_eq!(lookup_packed_buffer_stride(&words, 6), 0);
    }
}
