// SPDX-License-Identifier: MIT

use crate::buffer_format::BufferElement;
use crate::global_va_table::GLOBAL_VA_TABLE_DESCRIPTOR_SET;
use crate::root_layout::DESCRIPTOR_BINDING_PARAM_STRIDE;

pub const BUFFER_STRIDE_TABLE_DESCRIPTOR_SET: u32 = GLOBAL_VA_TABLE_DESCRIPTOR_SET;
pub const BUFFER_STRIDE_TABLE_BINDING: u32 = 1;

pub const BUFFER_STRIDE_TABLE_ZERO_DWORD: u32 = 0;
pub const BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD: u32 = 1;
pub const BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD: u32 = 2;
pub const BUFFER_STRIDE_TABLE_HEADER_DWORDS: u32 = 3;
pub const BUFFER_STRIDE_TABLE_HEADER_BYTES: usize =
    (BUFFER_STRIDE_TABLE_HEADER_DWORDS as usize) * 4;

pub const BUFFER_STRIDE_TABLE_LANE_BASE_DWORD: u32 = 0;
pub const BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD: u32 = 1;
pub const BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD: u32 = 2;
pub const BUFFER_STRIDE_TABLE_LANE_DWORDS: u32 = 3;

pub const BUFFER_STRIDE_TABLE_GUEST_ADDRESS_DWORDS: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BufferStrideTableEntry {
    pub binding: u32,
    pub element: BufferElement,
    pub guest_address: u64,
}

impl BufferStrideTableEntry {
    #[must_use]
    pub const fn new(binding: u32, element: BufferElement) -> Self {
        Self {
            binding,
            element,
            guest_address: 0,
        }
    }

    #[must_use]
    pub const fn with_guest_address(self, guest_address: u64) -> Self {
        Self {
            guest_address,
            ..self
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

    let payload_start = total_dwords;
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

    let address_dwords = usize::try_from(BUFFER_STRIDE_TABLE_GUEST_ADDRESS_DWORDS).ok()?;
    let address_base = entries
        .iter()
        .any(|entry| entry.guest_address != 0)
        .then_some(total_dwords);
    if address_base.is_some() {
        total_dwords = (total_dwords - payload_start)
            .checked_mul(address_dwords)
            .and_then(|dwords| total_dwords.checked_add(dwords))?;
    }

    let mut words = Vec::new();
    words.try_reserve(total_dwords).ok()?;
    words.resize(total_dwords, 0u32);
    words[usize::try_from(BUFFER_STRIDE_TABLE_ZERO_DWORD).ok()?] = 0;
    words[usize::try_from(BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD).ok()?] = lane_count;
    words[usize::try_from(BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD).ok()?] =
        u32::try_from(address_base.unwrap_or(0)).ok()?;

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
        words[word_idx] = entry.element.pack();
        if let Some(address_base) = address_base {
            let address_idx = address_base + (word_idx - payload_start) * address_dwords;
            let [b0, b1, b2, b3, b4, b5, b6, b7] = entry.guest_address.to_le_bytes();
            words[address_idx] = u32::from_le_bytes([b0, b1, b2, b3]);
            words[address_idx + 1] = u32::from_le_bytes([b4, b5, b6, b7]);
        }
    }

    let total_bytes = total_dwords.checked_mul(4)?;
    let mut bytes = Vec::new();
    bytes.try_reserve(total_bytes).ok()?;
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    Some(bytes)
}

const _: () = {
    assert!(BUFFER_STRIDE_TABLE_ZERO_DWORD == 0);
    assert!(BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD == 1);
    assert!(BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD == 2);
    assert!(BUFFER_STRIDE_TABLE_HEADER_DWORDS == 3);
    assert!(BUFFER_STRIDE_TABLE_HEADER_BYTES == 12);
    assert!(BUFFER_STRIDE_TABLE_LANE_DWORDS == 3);
    assert!(DESCRIPTOR_BINDING_PARAM_STRIDE > 0);
};

#[cfg(test)]
#[path = "tests_buffer_stride_table.rs"]
mod tests;
