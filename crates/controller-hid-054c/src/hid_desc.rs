// SPDX-License-Identifier: MIT
use std::collections::BTreeMap;

use crate::uapi::UHID_DATA_MAX;

pub(crate) const DEFAULT_FEATURE_REPORT_BYTES: usize = 64;

#[derive(Clone, Copy, Default)]
struct GlobalState {
    size: u32,
    count: u32,
    id: u8,
}

#[must_use]
pub(crate) fn parse_feature_report_sizes(descriptor: &[u8]) -> BTreeMap<u8, usize> {
    let mut feature_bits: BTreeMap<u8, u32> = BTreeMap::new();
    let mut state = GlobalState::default();
    let mut stack: Vec<GlobalState> = Vec::new();
    let mut idx = 0usize;

    while idx < descriptor.len() {
        let prefix = descriptor[idx];
        idx += 1;

        if prefix == 0xFE {
            if idx + 2 > descriptor.len() {
                break;
            }
            let data_size = usize::from(descriptor[idx]);
            idx = idx.saturating_add(2).saturating_add(data_size);
            continue;
        }

        let size = match prefix & 0x03 {
            0 => 0usize,
            1 => 1usize,
            2 => 2usize,
            _ => 4usize,
        };
        let item_type = (prefix >> 2) & 0x03;
        let item_tag = (prefix >> 4) & 0x0F;

        if idx + size > descriptor.len() {
            break;
        }
        let value = match size {
            1 => u32::from(descriptor[idx]),
            2 => u32::from(u16::from_le_bytes([descriptor[idx], descriptor[idx + 1]])),
            4 => u32::from_le_bytes([
                descriptor[idx],
                descriptor[idx + 1],
                descriptor[idx + 2],
                descriptor[idx + 3],
            ]),
            _ => 0u32,
        };
        idx += size;

        match (item_type, item_tag) {
            (1, 0x07) => {
                state.size = value;
            }
            (1, 0x08) => {
                if let Ok(id) = u8::try_from(value) {
                    state.id = id;
                }
            }
            (1, 0x09) => {
                state.count = value;
            }
            (1, 0x0A) => {
                stack.push(state);
            }
            (1, 0x0B) => {
                if let Some(saved) = stack.pop() {
                    state = saved;
                }
            }
            (0, 0x0B) => {
                let bits = state.size.saturating_mul(state.count);
                let entry = feature_bits.entry(state.id).or_insert(0);
                *entry = entry.saturating_add(bits);
            }
            _ => {}
        }
    }

    let mut sizes = BTreeMap::new();
    for (report_id, total_bits) in feature_bits {
        if total_bits == 0 {
            continue;
        }
        let payload_bytes = usize::try_from(total_bits.div_ceil(8)).unwrap_or(UHID_DATA_MAX);
        let id_overhead = usize::from(report_id != 0);
        let total_bytes = payload_bytes
            .saturating_add(id_overhead)
            .clamp(1, UHID_DATA_MAX);
        sizes.extend(std::iter::once((report_id, total_bytes)));
    }
    sizes
}

#[must_use]
pub(crate) fn feature_report_len(sizes: &BTreeMap<u8, usize>, rnum: u8) -> usize {
    sizes
        .get(&rnum)
        .copied()
        .unwrap_or(DEFAULT_FEATURE_REPORT_BYTES)
}
