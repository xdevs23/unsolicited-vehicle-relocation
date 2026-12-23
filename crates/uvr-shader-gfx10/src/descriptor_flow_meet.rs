// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::sync::Arc;

use uvr_shader_core::UserSgprContent;

use crate::descriptor_flow::DescriptorHeapKind;
use crate::descriptor_flow_lattice::{ConflictSources, SgprFlowState, SgprOrigin};

const MAX_TABLE_CANDIDATES: usize = 16;

pub(crate) fn meet_flow_states(
    a: &Arc<SgprFlowState>,
    b: &Arc<SgprFlowState>,
) -> Arc<SgprFlowState> {
    let mut merged = Arc::clone(a);
    if Arc::ptr_eq(a, b) {
        return merged;
    }
    for (reg, (from_a, from_b)) in a.iter().zip(b.iter()).enumerate() {
        if from_a != from_b {
            let origin = meet_origin(from_a, from_b);
            if origin != *from_a {
                Arc::make_mut(&mut merged)[reg] = origin;
            }
        }
    }
    merged
}

const fn origin_source_flag(origin: &SgprOrigin) -> ConflictSources {
    match origin {
        SgprOrigin::Const(_) => ConflictSources::CONST,
        SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase) => {
            ConflictSources::SAMPLER_HEAP_BASE
        }
        SgprOrigin::UserBase(UserSgprContent::ResourceHeapBase) => {
            ConflictSources::RESOURCE_HEAP_BASE
        }
        SgprOrigin::UserBase(UserSgprContent::RootDescriptor { .. })
        | SgprOrigin::RootDescriptorLo { .. }
        | SgprOrigin::RootDescriptorHi { .. } => ConflictSources::ROOT_DESCRIPTOR,
        SgprOrigin::SpillTablePtrLo | SgprOrigin::SpillTablePtrHi => {
            ConflictSources::SPILL_TABLE_PTR
        }
        SgprOrigin::UserBase(_) => ConflictSources::USER_OTHER,
        SgprOrigin::TableFetch { .. } => ConflictSources::TABLE_FETCH,
        SgprOrigin::TableSet { has_unknown, .. } => {
            if *has_unknown {
                ConflictSources::TABLE_FETCH.union(ConflictSources::UNKNOWN)
            } else {
                ConflictSources::TABLE_FETCH
            }
        }
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Sampler,
            ..
        } => ConflictSources::SAMPLER_HEAP_FETCH,
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Resource,
            ..
        } => ConflictSources::RESOURCE_HEAP_FETCH,
        SgprOrigin::Unknown => ConflictSources::UNKNOWN,
        SgprOrigin::Conflict(flags) => *flags,
    }
}

fn push_table_candidates(
    origin: &SgprOrigin,
    out: &mut BTreeSet<(u32, u32)>,
    has_unknown: &mut bool,
) -> bool {
    match origin {
        SgprOrigin::TableFetch { parameter, slot } => {
            out.extend([(*parameter, *slot)]);
            true
        }
        SgprOrigin::TableSet {
            entries,
            has_unknown: u,
        } => {
            out.extend(entries.iter().copied());
            *has_unknown |= *u;
            true
        }
        SgprOrigin::Unknown => {
            *has_unknown = true;
            true
        }
        _ => false,
    }
}

pub(crate) fn meet_origin(a: &SgprOrigin, b: &SgprOrigin) -> SgprOrigin {
    if a == b {
        return a.clone();
    }
    let mut merged = BTreeSet::new();
    let mut has_unknown = false;
    if push_table_candidates(a, &mut merged, &mut has_unknown)
        && push_table_candidates(b, &mut merged, &mut has_unknown)
        && !merged.is_empty()
    {
        if merged.len() > MAX_TABLE_CANDIDATES {
            let flags = if has_unknown {
                ConflictSources::TABLE_FETCH.union(ConflictSources::UNKNOWN)
            } else {
                ConflictSources::TABLE_FETCH
            };
            return SgprOrigin::Conflict(flags);
        }
        if !has_unknown
            && merged.len() == 1
            && let Some(&(parameter, slot)) = merged.iter().next()
        {
            return SgprOrigin::TableFetch { parameter, slot };
        }
        return SgprOrigin::TableSet {
            entries: merged,
            has_unknown,
        };
    }
    SgprOrigin::Conflict(origin_source_flag(a).union(origin_source_flag(b)))
}
