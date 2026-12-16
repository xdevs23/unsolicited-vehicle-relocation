// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashSet;

use super::{
    BlockState, FL_COUNT, SL_COUNT, TlsfAllocation, TlsfError, TlsfRegion, insert_mapping,
};

fn assert_invariants(region: &TlsfRegion) {
    let mut cur = region.phys_head;
    let mut expected_offset = 0u64;
    let mut prev_idx: Option<usize> = None;
    let mut prev_was_free = false;
    let mut used_sum = 0u64;
    let mut block_count = 0usize;
    let mut free_in_phys = HashSet::new();

    while let Some(idx) = cur {
        let node = region.nodes[idx];
        assert_eq!(node.phys_prev, prev_idx);
        assert_eq!(node.offset, expected_offset);
        assert!(node.size > 0);
        expected_offset += node.size;
        block_count += 1;

        match node.state {
            BlockState::Used => {
                used_sum += node.size;
                prev_was_free = false;
            }
            BlockState::Free { .. } => {
                assert!(!prev_was_free, "adjacent free blocks found");
                assert!(free_in_phys.insert(idx));
                prev_was_free = true;
            }
            BlockState::Vacant { .. } => panic!("vacant node reached via physical chain"),
        }

        prev_idx = Some(idx);
        cur = node.phys_next;
    }

    assert_eq!(expected_offset, region.capacity);
    assert_eq!(used_sum, region.allocated_bytes);
    if region.capacity > 0 {
        assert_eq!(region.is_empty(), block_count == 1 && prev_was_free);
    }

    let mut free_in_lists = HashSet::new();
    for fl in 0..FL_COUNT {
        let fl_bit = (region.fl_bitmap & (1u64 << fl)) != 0;
        assert_eq!(fl_bit, region.sl_bitmap[fl] != 0);
        for sl in 0..SL_COUNT {
            let sl_bit = (region.sl_bitmap[fl] & (1u32 << sl)) != 0;
            assert_eq!(sl_bit, region.free_heads[fl][sl].is_some());

            let mut list_cur = region.free_heads[fl][sl];
            let mut list_prev = None;
            while let Some(idx) = list_cur {
                let node = region.nodes[idx];
                assert_eq!(insert_mapping(node.size), Some((fl, sl)));
                assert!(free_in_lists.insert(idx));
                let BlockState::Free {
                    prev_free,
                    next_free,
                } = node.state
                else {
                    panic!("non-free node in free list");
                };
                assert_eq!(prev_free, list_prev);
                list_prev = Some(idx);
                list_cur = next_free;
            }
        }
    }

    assert_eq!(free_in_phys, free_in_lists);
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn handles_exact_full_aligned_and_odd_capacity_allocations() {
    let mut full = TlsfRegion::new(4096);
    let Some(alloc) = full.allocate(4096, 4096) else {
        panic!("exact full-slab aligned allocation must succeed");
    };
    assert_eq!(alloc.offset(), 0);
    assert_eq!(alloc.size(), 4096);
    assert!(!full.is_empty());
    assert_invariants(&full);
    assert_eq!(full.free(alloc), Ok(()));
    assert!(full.is_empty());
    assert_invariants(&full);

    let mut odd = TlsfRegion::new(101);
    let Some(a) = odd.allocate(101, 1) else {
        panic!("exact odd capacity allocation must succeed");
    };
    assert_eq!(a.offset(), 0);
    assert_invariants(&odd);
    assert_eq!(odd.free(a), Ok(()));
    assert!(odd.is_empty());
    assert_invariants(&odd);
}

#[test]
fn rejects_double_and_foreign_frees_without_corrupting_region() {
    let mut region_a = TlsfRegion::new(1024);
    let mut region_b = TlsfRegion::new(2048);

    let Some(a1) = region_a.allocate(256, 16) else {
        panic!("region_a allocation must succeed");
    };
    let Some(a2) = region_a.allocate(256, 16) else {
        panic!("second region_a allocation must succeed");
    };
    let dup_a1 = TlsfAllocation {
        node_index: a1.node_index,
        offset: a1.offset,
        size: a1.size,
        released: false,
    };

    assert_eq!(region_a.free(a1), Ok(()));
    assert_invariants(&region_a);
    assert_eq!(region_a.free(dup_a1), Err(TlsfError::DoubleFree));
    assert_invariants(&region_a);

    let Some(b1) = region_b.allocate(512, 16) else {
        panic!("region_b allocation must succeed");
    };
    let foreign = TlsfAllocation {
        node_index: b1.node_index,
        offset: b1.offset,
        size: b1.size,
        released: false,
    };
    assert_eq!(region_a.free(foreign), Err(TlsfError::InvalidAllocation));
    assert_invariants(&region_a);

    assert_eq!(region_a.free(a2), Ok(()));
    assert_eq!(region_b.free(b1), Ok(()));
    assert!(region_a.is_empty());
    assert!(region_b.is_empty());
}

#[test]
fn scans_bucket_free_list_for_aligned_block_behind_misaligned_head() {
    let mut region = TlsfRegion::new(256);

    let Some(lead_pad) = region.allocate(16, 1) else {
        panic!("lead pad allocation must succeed");
    };
    let Some(misaligned_slot) = region.allocate(64, 1) else {
        panic!("misaligned slot allocation must succeed");
    };
    let Some(mid_pin) = region.allocate(48, 1) else {
        panic!("mid pin allocation must succeed");
    };
    let Some(aligned_slot) = region.allocate(64, 64) else {
        panic!("aligned slot allocation must succeed");
    };
    let Some(tail_pin) = region.allocate(64, 1) else {
        panic!("tail pin allocation must succeed");
    };
    assert_eq!(misaligned_slot.offset(), 16);
    assert_eq!(aligned_slot.offset(), 128);

    assert_eq!(region.free(aligned_slot), Ok(()));
    assert_eq!(region.free(misaligned_slot), Ok(()));
    assert_invariants(&region);

    let Some(picked) = region.allocate(64, 64) else {
        panic!("allocator must scan bucket list past misaligned head to find aligned slot");
    };
    assert_eq!(picked.offset(), 128);
    assert_eq!(picked.size(), 64);
    assert_invariants(&region);

    assert_eq!(region.free(picked), Ok(()));
    assert_eq!(region.free(lead_pad), Ok(()));
    assert_eq!(region.free(mid_pin), Ok(()));
    assert_eq!(region.free(tail_pin), Ok(()));
    assert!(region.is_empty());
    assert_invariants(&region);
}

#[test]
fn maintains_invariants_across_randomized_alloc_align_and_free_sequences() {
    let mut region = TlsfRegion::new(1 << 20);
    assert_invariants(&region);

    let mut live = Vec::new();
    let mut rng = 0x5eed_cafe_1234_5678u64;

    for _ in 0..800 {
        let roll = xorshift64(&mut rng);
        let do_alloc = live.is_empty() || (roll & 3) != 0;
        if do_alloc {
            let align_shift = u32::try_from(xorshift64(&mut rng) % 13).unwrap_or(0);
            let align = 1u64 << align_shift;
            let size = (xorshift64(&mut rng) % 8192) + 1;
            if let Some(alloc) = region.allocate(size, align) {
                assert_eq!(alloc.offset() % align, 0);
                assert_eq!(alloc.size(), size);
                live.push(alloc);
            }
        } else {
            let pick = usize::try_from(xorshift64(&mut rng)).unwrap_or(0) % live.len();
            let removed = live.swap_remove(pick);
            assert_eq!(region.free(removed), Ok(()));
        }
        assert_invariants(&region);
    }

    while let Some(alloc) = live.pop() {
        assert_eq!(region.free(alloc), Ok(()));
        assert_invariants(&region);
    }
    assert!(region.is_empty());
}
