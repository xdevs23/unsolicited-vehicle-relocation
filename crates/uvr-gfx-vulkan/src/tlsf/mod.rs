// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

#[cfg(test)]
mod tests;

use std::error::Error;
use std::fmt;

use crate::memory_select::align_up;

const SL_LOG2: u32 = u32::BITS.trailing_zeros();
const SL_COUNT: usize = 1 << SL_LOG2;
const FL_COUNT: usize = u64::BITS as usize;
const SMALL_THRESHOLD: u64 = 1u64 << SL_LOG2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsfError {
    InvalidAllocation,
    DoubleFree,
}

impl fmt::Display for TlsfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAllocation => f.write_str("allocation does not belong to this TLSF slab"),
            Self::DoubleFree => f.write_str("TLSF allocation was already freed"),
        }
    }
}

impl Error for TlsfError {}

#[derive(Debug, PartialEq, Eq)]
pub struct TlsfAllocation {
    node_index: usize,
    offset: u64,
    size: u64,
    released: bool,
}

impl Drop for TlsfAllocation {
    fn drop(&mut self) {
        debug_assert!(
            self.released,
            "TlsfAllocation dropped without being returned to TlsfRegion::free"
        );
    }
}

impl TlsfAllocation {
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    pub fn abandon(mut self) {
        self.released = true;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockState {
    Used,
    Free {
        prev_free: Option<usize>,
        next_free: Option<usize>,
    },
    Vacant {
        next_vacant: Option<usize>,
    },
}

#[derive(Debug, Clone, Copy)]
struct BlockNode {
    offset: u64,
    size: u64,
    phys_prev: Option<usize>,
    phys_next: Option<usize>,
    state: BlockState,
}

pub struct TlsfRegion {
    capacity: u64,
    allocated_bytes: u64,
    live_allocations: u64,
    fl_bitmap: u64,
    sl_bitmap: [u32; FL_COUNT],
    free_heads: Box<[[Option<usize>; SL_COUNT]]>,
    nodes: Vec<BlockNode>,
    vacant_head: Option<usize>,
    phys_head: Option<usize>,
}

fn insert_mapping(size: u64) -> Option<(usize, usize)> {
    if size < SMALL_THRESHOLD {
        return Some((0, usize::try_from(size).ok()?));
    }
    let fl_bits = u64::BITS - 1 - size.leading_zeros();
    let shift = fl_bits.checked_sub(SL_LOG2)?;
    let sl_raw = (size >> shift) ^ SMALL_THRESHOLD;
    let fl = usize::try_from(fl_bits).ok()?;
    let sl = usize::try_from(sl_raw).ok()?;
    (fl < FL_COUNT && sl < SL_COUNT).then_some((fl, sl))
}

fn search_mapping(size: u64) -> Option<(usize, usize)> {
    if size == 0 {
        return None;
    }
    if size < SMALL_THRESHOLD {
        return Some((0, usize::try_from(size).ok()?));
    }
    let fl_bits = u64::BITS - 1 - size.leading_zeros();
    let shift = fl_bits.checked_sub(SL_LOG2)?;
    let round = (1u64 << shift) - 1;
    let rounded = size.checked_add(round)?;
    insert_mapping(rounded)
}

impl TlsfRegion {
    #[must_use]
    pub fn new(capacity: u64) -> Self {
        let mut region = Self {
            capacity,
            allocated_bytes: 0,
            live_allocations: 0,
            fl_bitmap: 0,
            sl_bitmap: [0u32; FL_COUNT],
            free_heads: vec![[None; SL_COUNT]; FL_COUNT].into_boxed_slice(),
            nodes: Vec::new(),
            vacant_head: None,
            phys_head: None,
        };
        if capacity > 0 {
            let root = region.alloc_node(BlockNode {
                offset: 0,
                size: capacity,
                phys_prev: None,
                phys_next: None,
                state: BlockState::Used,
            });
            region.phys_head = Some(root);
            region.insert_free(root);
        }
        region
    }

    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live_allocations == 0 && self.allocated_bytes == 0
    }

    pub fn allocate(&mut self, size: u64, align: u64) -> Option<TlsfAllocation> {
        if size == 0 || align == 0 || !align.is_power_of_two() || size > self.capacity {
            return None;
        }
        let (block_idx, aligned_offset) = self.pick_block(size, align)?;
        let block_offset = self.nodes[block_idx].offset;
        let block_size = self.nodes[block_idx].size;
        let block_end = block_offset.checked_add(block_size)?;
        let alloc_end = aligned_offset.checked_add(size)?;
        let lead = aligned_offset.checked_sub(block_offset)?;
        let after_lead = block_end.checked_sub(aligned_offset)?;
        let tail = block_end.checked_sub(alloc_end)?;

        self.remove_free(block_idx);

        let chosen_idx = if lead > 0 {
            let alloc_idx = self.alloc_node(BlockNode {
                offset: aligned_offset,
                size: after_lead,
                phys_prev: Some(block_idx),
                phys_next: self.nodes[block_idx].phys_next,
                state: BlockState::Used,
            });
            if let Some(old_next) = self.nodes[block_idx].phys_next {
                self.nodes[old_next].phys_prev = Some(alloc_idx);
            }
            self.nodes[block_idx].size = lead;
            self.nodes[block_idx].phys_next = Some(alloc_idx);
            self.insert_free(block_idx);
            alloc_idx
        } else {
            self.nodes[block_idx].state = BlockState::Used;
            block_idx
        };

        if tail > 0 {
            let tail_idx = self.alloc_node(BlockNode {
                offset: alloc_end,
                size: tail,
                phys_prev: Some(chosen_idx),
                phys_next: self.nodes[chosen_idx].phys_next,
                state: BlockState::Used,
            });
            if let Some(old_next) = self.nodes[chosen_idx].phys_next {
                self.nodes[old_next].phys_prev = Some(tail_idx);
            }
            self.nodes[chosen_idx].size = size;
            self.nodes[chosen_idx].phys_next = Some(tail_idx);
            self.insert_free(tail_idx);
        }

        self.allocated_bytes = self.allocated_bytes.saturating_add(size);
        self.live_allocations = self.live_allocations.saturating_add(1);

        Some(TlsfAllocation {
            node_index: chosen_idx,
            offset: aligned_offset,
            size,
            released: false,
        })
    }

    pub fn free(&mut self, mut alloc: TlsfAllocation) -> Result<(), TlsfError> {
        let idx = alloc.node_index;
        let Some(node) = self.nodes.get(idx).copied() else {
            alloc.released = true;
            return Err(TlsfError::InvalidAllocation);
        };
        if node.offset != alloc.offset || node.size != alloc.size {
            alloc.released = true;
            return Err(TlsfError::InvalidAllocation);
        }
        if node.state != BlockState::Used {
            alloc.released = true;
            return Err(TlsfError::DoubleFree);
        }
        alloc.released = true;

        self.allocated_bytes = self.allocated_bytes.saturating_sub(node.size);
        self.live_allocations = self.live_allocations.saturating_sub(1);

        let mut merged_idx = idx;

        if let Some(prev_idx) = self.nodes[merged_idx].phys_prev
            && matches!(self.nodes[prev_idx].state, BlockState::Free { .. })
        {
            self.remove_free(prev_idx);
            let next_after = self.nodes[merged_idx].phys_next;
            self.nodes[prev_idx].size = self.nodes[prev_idx]
                .size
                .saturating_add(self.nodes[merged_idx].size);
            self.nodes[prev_idx].phys_next = next_after;
            if let Some(next_idx) = next_after {
                self.nodes[next_idx].phys_prev = Some(prev_idx);
            }
            self.recycle_node(merged_idx);
            merged_idx = prev_idx;
        }

        if let Some(next_idx) = self.nodes[merged_idx].phys_next
            && matches!(self.nodes[next_idx].state, BlockState::Free { .. })
        {
            self.remove_free(next_idx);
            let next_after = self.nodes[next_idx].phys_next;
            self.nodes[merged_idx].size = self.nodes[merged_idx]
                .size
                .saturating_add(self.nodes[next_idx].size);
            self.nodes[merged_idx].phys_next = next_after;
            if let Some(after_idx) = next_after {
                self.nodes[after_idx].phys_prev = Some(merged_idx);
            }
            self.recycle_node(next_idx);
        }

        self.insert_free(merged_idx);
        Ok(())
    }

    fn fits_aligned(&self, idx: usize, size: u64, align: u64) -> Option<u64> {
        let node = self.nodes.get(idx)?;
        let aligned = align_up(node.offset, align)?;
        let end = aligned.checked_add(size)?;
        let block_end = node.offset.checked_add(node.size)?;
        (end <= block_end).then_some(aligned)
    }

    fn scan_bucket(&self, fl: usize, sl: usize, size: u64, align: u64) -> Option<(usize, u64)> {
        let mut cur = self.free_heads[fl][sl];
        while let Some(idx) = cur {
            if let Some(aligned) = self.fits_aligned(idx, size, align) {
                return Some((idx, aligned));
            }
            cur = match self.nodes[idx].state {
                BlockState::Free { next_free, .. } => next_free,
                BlockState::Used | BlockState::Vacant { .. } => None,
            };
        }
        None
    }

    fn find_suitable_bucket(&self, fl: usize, sl: usize) -> Option<(usize, usize)> {
        let sl_map = self.sl_bitmap[fl] & (u32::MAX << sl);
        if sl_map != 0 {
            let found_sl = usize::try_from(sl_map.trailing_zeros()).ok()?;
            return Some((fl, found_sl));
        }
        let next_fl = fl + 1;
        if next_fl >= FL_COUNT {
            return None;
        }
        let fl_map = self.fl_bitmap & (u64::MAX << next_fl);
        if fl_map == 0 {
            return None;
        }
        let first_idx = usize::try_from(fl_map.trailing_zeros()).ok()?;
        let second_idx = usize::try_from(self.sl_bitmap[first_idx].trailing_zeros()).ok()?;
        Some((first_idx, second_idx))
    }

    fn pick_block(&self, size: u64, align: u64) -> Option<(usize, u64)> {
        if let Some((fl, sl)) = search_mapping(size)
            && let Some((found_fl, found_sl)) = self.find_suitable_bucket(fl, sl)
            && let Some(hit) = self.scan_bucket(found_fl, found_sl, size, align)
        {
            return Some(hit);
        }

        let padded = size.checked_add(align - 1);
        if align > 1
            && let Some(padded_size) = padded
            && let Some((fl, sl)) = search_mapping(padded_size)
            && let Some((found_fl, found_sl)) = self.find_suitable_bucket(fl, sl)
            && let Some(hit) = self.scan_bucket(found_fl, found_sl, size, align)
        {
            return Some(hit);
        }

        if let Some((exact_first, exact_second)) = insert_mapping(size)
            && let Some(hit) = self.scan_bucket(exact_first, exact_second, size, align)
        {
            return Some(hit);
        }

        if let Some(padded_size) = padded
            && let Some((pad_first, pad_second)) = insert_mapping(padded_size)
            && let Some(hit) = self.scan_bucket(pad_first, pad_second, size, align)
        {
            return Some(hit);
        }

        None
    }

    fn alloc_node(&mut self, node: BlockNode) -> usize {
        if let Some(idx) = self.vacant_head {
            if let BlockState::Vacant { next_vacant } = self.nodes[idx].state {
                self.vacant_head = next_vacant;
            }
            self.nodes[idx] = node;
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(node);
            idx
        }
    }

    fn recycle_node(&mut self, idx: usize) {
        self.nodes[idx] = BlockNode {
            offset: 0,
            size: 0,
            phys_prev: None,
            phys_next: None,
            state: BlockState::Vacant {
                next_vacant: self.vacant_head,
            },
        };
        self.vacant_head = Some(idx);
    }

    fn insert_free(&mut self, idx: usize) {
        let size = self.nodes[idx].size;
        let Some((fl, sl)) = insert_mapping(size) else {
            return;
        };
        let old_head = self.free_heads[fl][sl];
        if let Some(head_idx) = old_head
            && let BlockState::Free { next_free, .. } = self.nodes[head_idx].state
        {
            self.nodes[head_idx].state = BlockState::Free {
                prev_free: Some(idx),
                next_free,
            };
        }
        self.nodes[idx].state = BlockState::Free {
            prev_free: None,
            next_free: old_head,
        };
        self.free_heads[fl][sl] = Some(idx);
        self.sl_bitmap[fl] |= 1u32 << sl;
        self.fl_bitmap |= 1u64 << fl;
    }

    fn remove_free(&mut self, idx: usize) {
        let size = self.nodes[idx].size;
        let BlockState::Free {
            prev_free,
            next_free,
        } = self.nodes[idx].state
        else {
            return;
        };
        let Some((fl, sl)) = insert_mapping(size) else {
            return;
        };

        if let Some(prev_idx) = prev_free {
            if let BlockState::Free {
                prev_free: p_prev, ..
            } = self.nodes[prev_idx].state
            {
                self.nodes[prev_idx].state = BlockState::Free {
                    prev_free: p_prev,
                    next_free,
                };
            }
        } else {
            self.free_heads[fl][sl] = next_free;
            if next_free.is_none() {
                self.sl_bitmap[fl] &= !(1u32 << sl);
                if self.sl_bitmap[fl] == 0 {
                    self.fl_bitmap &= !(1u64 << fl);
                }
            }
        }

        if let Some(next_idx) = next_free
            && let BlockState::Free {
                next_free: n_next, ..
            } = self.nodes[next_idx].state
        {
            self.nodes[next_idx].state = BlockState::Free {
                prev_free,
                next_free: n_next,
            };
        }

        self.nodes[idx].state = BlockState::Used;
    }
}
