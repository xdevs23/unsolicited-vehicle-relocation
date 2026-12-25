// SPDX-License-Identifier: MIT

use crate::state::{BufferSource, RecordedDrawState};

fn is_fetched_slot(state: &RecordedDrawState, slot: usize) -> bool {
    let elements = &state.pso_descriptor.input_elements;
    elements.is_empty()
        || elements
            .iter()
            .any(|element| usize::try_from(element.input_slot) == Ok(slot))
}

pub(crate) fn raw_draw_streams(state: &RecordedDrawState) -> impl Iterator<Item = (u64, u64)> {
    state
        .vertex_buffers
        .iter()
        .enumerate()
        .filter(|&(slot, _)| is_fetched_slot(state, slot))
        .filter_map(|(_, bound)| bound.map(|bound| bound.source))
        .chain(state.index_buffer.map(|bound| bound.source))
        .filter_map(|source| match source {
            BufferSource::RawUma { gpu_va, size } if gpu_va != 0 && size > 0 => {
                Some((gpu_va, size))
            }
            BufferSource::RawUma { .. } | BufferSource::Resource { .. } => None,
        })
}
