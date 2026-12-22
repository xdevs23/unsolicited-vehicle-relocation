// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_actor::{Latest, LatestReader};
use uvr_gfx_core::PipelineHandle;

use crate::pipeline_layout::PipelineBundle;

const PAGE_BITS: u32 = 6;
const PAGE_LEN: usize = 1usize << PAGE_BITS;
const PAGE_MASK: usize = PAGE_LEN - 1;

fn empty_page<T>() -> [Option<T>; PAGE_LEN] {
    std::array::from_fn(|_| None)
}

fn split_handle_index(handle: PipelineHandle) -> Option<(usize, usize, usize)> {
    let linear = handle.get() - 1;
    let idx = usize::try_from(linear).ok()?;
    let leaf_idx = idx & PAGE_MASK;
    let mid_idx = (idx >> PAGE_BITS) & PAGE_MASK;
    let root_idx = idx >> (PAGE_BITS * 2);
    Some((root_idx, mid_idx, leaf_idx))
}

struct LeafPage {
    slots: Latest<[Option<Arc<PipelineBundle>>; PAGE_LEN]>,
}

impl LeafPage {
    fn new() -> Self {
        Self {
            slots: Latest::new(empty_page()),
        }
    }
}

struct MidPage {
    leaves: Latest<[Option<Arc<LeafPage>>; PAGE_LEN]>,
}

impl MidPage {
    fn new() -> Self {
        Self {
            leaves: Latest::new(empty_page()),
        }
    }
}

pub(super) struct PipelineBundleTable {
    root: Latest<Vec<Option<Arc<MidPage>>>>,
}

impl PipelineBundleTable {
    pub(super) fn new() -> Self {
        Self {
            root: Latest::new(Vec::new()),
        }
    }

    pub(super) fn reader(&self) -> PipelineBundleReader {
        PipelineBundleReader {
            root: self.root.reader(),
        }
    }

    pub(super) fn insert(
        &self,
        handle: PipelineHandle,
        bundle: PipelineBundle,
    ) -> Option<Arc<PipelineBundle>> {
        let (root_idx, mid_idx, leaf_idx) = split_handle_index(handle)?;
        let root_arc = self.root.load();
        let mid_page = if let Some(existing) = root_arc.get(root_idx).and_then(Option::as_ref) {
            Arc::clone(existing)
        } else {
            let mut next_root = (*root_arc).clone();
            if next_root.len() <= root_idx {
                next_root.resize(root_idx + 1, None);
            }
            let fresh_mid = Arc::new(MidPage::new());
            next_root[root_idx] = Some(Arc::clone(&fresh_mid));
            let ver = self.root.publish(next_root);
            debug_assert!(ver > 0);
            fresh_mid
        };

        let mid_arc = mid_page.leaves.load();
        let leaf_page = if let Some(existing) = mid_arc[mid_idx].as_ref() {
            Arc::clone(existing)
        } else {
            let mut next_mid = (*mid_arc).clone();
            let fresh_leaf = Arc::new(LeafPage::new());
            next_mid[mid_idx] = Some(Arc::clone(&fresh_leaf));
            let ver = mid_page.leaves.publish(next_mid);
            debug_assert!(ver > 0);
            fresh_leaf
        };

        let leaf_arc = leaf_page.slots.load();
        let mut next_leaf = (*leaf_arc).clone();
        let previous = next_leaf[leaf_idx].replace(Arc::new(bundle));
        let ver = leaf_page.slots.publish(next_leaf);
        debug_assert!(ver > 0);
        previous
    }

    pub(super) fn remove(&self, handle: PipelineHandle) -> Option<Arc<PipelineBundle>> {
        let (root_idx, mid_idx, leaf_idx) = split_handle_index(handle)?;
        let root_arc = self.root.load();
        let mid_page = root_arc.get(root_idx)?.as_ref()?;
        let mid_arc = mid_page.leaves.load();
        let leaf_page = mid_arc[mid_idx].as_ref()?;
        let leaf_arc = leaf_page.slots.load();
        let removed = Arc::clone(leaf_arc[leaf_idx].as_ref()?);

        let mut next_leaf = (*leaf_arc).clone();
        next_leaf[leaf_idx] = None;
        let leaf_empty = next_leaf.iter().all(Option::is_none);
        let ver = leaf_page.slots.publish(next_leaf);
        debug_assert!(ver > 0);

        if leaf_empty {
            let mut next_mid = (*mid_arc).clone();
            next_mid[mid_idx] = None;
            let mid_empty = next_mid.iter().all(Option::is_none);
            let mid_ver = mid_page.leaves.publish(next_mid);
            debug_assert!(mid_ver > 0);

            if mid_empty {
                let mut next_root = (*root_arc).clone();
                next_root[root_idx] = None;
                while matches!(next_root.last(), Some(None)) {
                    let popped = next_root.pop();
                    debug_assert!(popped.is_some());
                }
                let root_ver = self.root.publish(next_root);
                debug_assert!(root_ver > 0);
            }
        }

        Some(removed)
    }

    pub(super) fn clear(&self) {
        let ver = self.root.publish(Vec::new());
        debug_assert!(ver > 0);
    }
}

#[derive(Clone)]
pub(super) struct PipelineBundleReader {
    root: LatestReader<Vec<Option<Arc<MidPage>>>>,
}

impl PipelineBundleReader {
    pub(super) fn get(&self, handle: PipelineHandle) -> Option<Arc<PipelineBundle>> {
        let (root_idx, mid_idx, leaf_idx) = split_handle_index(handle)?;
        let root_arc = self.root.load();
        let mid_page = root_arc.get(root_idx)?.as_ref()?;
        let mid_arc = mid_page.leaves.load();
        let leaf_page = mid_arc[mid_idx].as_ref()?;
        let leaf_arc = leaf_page.slots.load();
        leaf_arc[leaf_idx].as_ref().map(Arc::clone)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use ash::vk::{self, Handle};
    use uvr_gfx_core::PipelineHandle;

    use super::PipelineBundleTable;
    use crate::pipeline_layout::PipelineBundle;

    fn handle(id: u64) -> PipelineHandle {
        let Some(nz) = NonZeroU64::new(id) else {
            panic!("handle id must be non-zero");
        };
        PipelineHandle::new(nz)
    }

    fn bundle(raw: u64) -> PipelineBundle {
        PipelineBundle {
            pipeline: vk::Pipeline::from_raw(raw),
            layout: vk::PipelineLayout::from_raw(raw + 1000),
            set_layouts: Vec::new(),
            bindings: Vec::new(),
            push_constant_bytes: 0,
            writes_depth_stencil: false,
        }
    }

    #[test]
    fn radix_bundle_table_inserts_looks_up_removes_and_prunes_empty_pages() {
        let table = PipelineBundleTable::new();
        let reader = table.reader();

        for id in 1..=5_000u64 {
            assert!(table.insert(handle(id), bundle(id)).is_none());
        }
        assert!(table.root.load().len() >= 2);

        for id in 1..=5_000u64 {
            let Some(found) = reader.get(handle(id)) else {
                panic!("expected bundle for handle {id}");
            };
            assert_eq!(found.pipeline.as_raw(), id);
            assert_eq!(found.layout.as_raw(), id + 1000);
        }
        assert!(reader.get(handle(u64::MAX)).is_none());

        for id in 1..=5_000u64 {
            let Some(removed) = table.remove(handle(id)) else {
                panic!("expected removal of handle {id}");
            };
            assert_eq!(removed.pipeline.as_raw(), id);
            assert!(reader.get(handle(id)).is_none());
        }
        assert!(table.root.load().is_empty());

        assert!(table.insert(handle(42), bundle(42)).is_none());
        table.clear();
        assert!(reader.get(handle(42)).is_none());
    }
}
