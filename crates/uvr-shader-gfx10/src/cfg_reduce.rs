// SPDX-License-Identifier: MIT

use uvr_shader_core::ShaderError;

use crate::cfg_graph::{
    CfgBlock, UNVISITED, block_id_from_usize, induced_subgraph_succs, strongly_connected_components,
};
use crate::cfg_route::{allocate_route_slot, emit_route_dispatch_and_trampolines};

fn find_multi_entry_cycle(preds: &[Vec<usize>], succs: &[Vec<usize>]) -> Option<Vec<usize>> {
    let mut position = vec![UNVISITED; succs.len()];
    let mut component_of = vec![0usize; succs.len()];
    let mut next_component = 0usize;
    let mut regions = vec![(0..succs.len()).collect::<Vec<_>>()];

    while let Some(region) = regions.pop() {
        if region.len() < 2 {
            continue;
        }
        let local_succs = induced_subgraph_succs(&region, succs, &mut position);
        for component in strongly_connected_components(&local_succs) {
            if component.len() < 2 {
                continue;
            }
            next_component += 1;
            for &local in &component {
                component_of[region[local]] = next_component;
            }
            let mut entries: Vec<usize> = component
                .iter()
                .map(|&local| region[local])
                .filter(|&node| {
                    preds[node]
                        .iter()
                        .any(|&pred| component_of[pred] != next_component)
                })
                .collect();
            entries.sort_unstable();
            match entries.as_slice() {
                [] => {}
                [header] => {
                    let header = *header;
                    regions.push(
                        component
                            .iter()
                            .map(|&local| region[local])
                            .filter(|&node| node != header)
                            .collect(),
                    );
                }
                _ => return Some(entries),
            }
        }
    }
    None
}

pub(crate) fn dispatch_cycle_entries(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &[Vec<usize>],
    succs_idx: &[Vec<usize>],
    next_route_slot: &mut u32,
) -> Result<bool, ShaderError> {
    let Some(entries) = find_multi_entry_cycle(preds_idx, succs_idx) else {
        return Ok(false);
    };
    let mut sources: Vec<usize> = entries
        .iter()
        .flat_map(|&entry| preds_idx[entry].iter().copied())
        .collect();
    sources.sort_unstable();
    sources.dedup();
    let slot = allocate_route_slot(next_route_slot, block_id_from_usize(blocks.len())?)?;
    emit_route_dispatch_and_trampolines(blocks, &sources, &entries, slot)?;
    Ok(true)
}
