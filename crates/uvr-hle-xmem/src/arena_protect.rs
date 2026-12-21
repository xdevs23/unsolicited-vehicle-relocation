// SPDX-License-Identifier: MIT

use uvr_runtime_core::MemoryProtect;

use crate::arena::{PageState, VirtualRegion};
use crate::error::XmemError;
use crate::slab::{PhysicalSlabPool, SlabPageBacking};
use crate::sys::{PROT_NONE, map_anonymous_fixed, map_shared_fixed, protect_va};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PageProtectKind {
    NoOp,
    MapShared(u64),
    MapAnonNone,
    Mprotect,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AppliedRunKind {
    MapShared,
    MapAnonNone,
    Mprotect,
}

#[derive(Clone, Copy)]
struct AppliedRun {
    start_idx: usize,
    end_idx: usize,
    kind: AppliedRunKind,
}

const fn classify_page_protect(page: PageState, new_linux_prot: i32) -> PageProtectKind {
    match page {
        PageState::MappedPhysical { pfn, .. } => {
            let old_none = page.linux_prot() == PROT_NONE;
            let new_none = new_linux_prot == PROT_NONE;
            match (old_none, new_none) {
                (true, true) => PageProtectKind::NoOp,
                (true, false) => PageProtectKind::MapShared(pfn),
                (false, true) => PageProtectKind::MapAnonNone,
                (false, false) => PageProtectKind::Mprotect,
            }
        }
        PageState::Committed { .. } | PageState::Reserved => PageProtectKind::Mprotect,
    }
}

fn next_shared_run(
    slabs: &PhysicalSlabPool,
    region: &VirtualRegion,
    start_idx: usize,
    end_idx: usize,
    first_pfn: u64,
    can_merge: impl Fn(PageState) -> Option<u64>,
) -> Result<(usize, SlabPageBacking), XmemError> {
    let page_va = region.page_va(start_idx).ok_or(XmemError::InvalidAddress {
        address: region.base(),
    })?;
    let first_backing = slabs
        .backing_for_mapped(first_pfn)
        .ok_or(XmemError::InvalidAddress { address: page_va })?;
    let mut run_end = start_idx + 1;
    while run_end < end_idx {
        let Some(next_pfn) = can_merge(region.pages[run_end]) else {
            break;
        };
        let Some(next_backing) = slabs.backing_for_mapped(next_pfn) else {
            break;
        };
        let expected_offset = u64::try_from(run_end - start_idx)
            .ok()
            .and_then(|count| count.checked_mul(region.step_bytes))
            .and_then(|delta| first_backing.offset.checked_add(delta));
        if next_backing.fd != first_backing.fd || expected_offset != Some(next_backing.offset) {
            break;
        }
        run_end += 1;
    }
    Ok((run_end, first_backing))
}

fn rollback_shared_restore(
    slabs: &PhysicalSlabPool,
    region: &VirtualRegion,
    start_idx: usize,
    end_idx: usize,
) {
    let mut idx = start_idx;
    while idx < end_idx {
        let page = region.pages[idx];
        let old_prot = page.linux_prot();
        let PageState::MappedPhysical { pfn, .. } = page else {
            idx += 1;
            continue;
        };
        let (run_end, backing) =
            match next_shared_run(slabs, region, idx, end_idx, pfn, |next| match next {
                PageState::MappedPhysical { pfn: next_pfn, .. }
                    if next.linux_prot() == old_prot =>
                {
                    Some(next_pfn)
                }
                _ => None,
            }) {
                Ok(run) => run,
                Err(err) => {
                    eprintln!(
                        "uvr-hle-xmem: protect rollback backing lookup failed at idx {idx}: {err}"
                    );
                    idx += 1;
                    continue;
                }
            };
        match region
            .run_bounds(idx, run_end)
            .and_then(|(va, len)| map_shared_fixed(va, len, old_prot, backing.fd, backing.offset))
        {
            Ok(()) => {}
            Err(err) => {
                eprintln!(
                    "uvr-hle-xmem: protect rollback shared restore failed at idx {idx}: {err}"
                );
            }
        }
        idx = run_end;
    }
}

fn rollback_mprotect_restore(region: &VirtualRegion, start_idx: usize, end_idx: usize) {
    let mut idx = start_idx;
    while idx < end_idx {
        let old_prot = region.pages[idx].linux_prot();
        let mut run_end = idx + 1;
        while run_end < end_idx && region.pages[run_end].linux_prot() == old_prot {
            run_end += 1;
        }
        match region
            .run_bounds(idx, run_end)
            .and_then(|(va, len)| protect_va(va, len, old_prot))
        {
            Ok(()) => {}
            Err(err) => {
                eprintln!("uvr-hle-xmem: protect rollback mprotect failed at idx {idx}: {err}");
            }
        }
        idx = run_end;
    }
}

fn rollback_protect_runs(slabs: &PhysicalSlabPool, region: &VirtualRegion, applied: &[AppliedRun]) {
    for run in applied.iter().rev() {
        match run.kind {
            AppliedRunKind::MapShared => {
                match region
                    .run_bounds(run.start_idx, run.end_idx)
                    .and_then(|(va, len)| map_anonymous_fixed(va, len, PROT_NONE))
                {
                    Ok(()) => {}
                    Err(err) => {
                        eprintln!(
                            "uvr-hle-xmem: protect rollback anon restore failed at idx {}: {err}",
                            run.start_idx
                        );
                    }
                }
            }
            AppliedRunKind::MapAnonNone => {
                rollback_shared_restore(slabs, region, run.start_idx, run.end_idx);
            }
            AppliedRunKind::Mprotect => {
                rollback_mprotect_restore(region, run.start_idx, run.end_idx);
            }
        }
    }
}

fn apply_protect_runs(
    slabs: &PhysicalSlabPool,
    region: &VirtualRegion,
    start_idx: usize,
    end_idx: usize,
    linux_prot: i32,
    applied: &mut Vec<AppliedRun>,
) -> Result<(), XmemError> {
    let mut idx = start_idx;
    while idx < end_idx {
        match classify_page_protect(region.pages[idx], linux_prot) {
            PageProtectKind::NoOp => {
                idx += 1;
            }
            PageProtectKind::MapShared(pfn) => {
                let (run_end, backing) =
                    next_shared_run(slabs, region, idx, end_idx, pfn, |page| {
                        match classify_page_protect(page, linux_prot) {
                            PageProtectKind::MapShared(next_pfn) => Some(next_pfn),
                            _ => None,
                        }
                    })?;
                let (run_va, run_len) = region.run_bounds(idx, run_end)?;
                applied
                    .try_reserve(1)
                    .map_err(XmemError::AllocationCapacity)?;
                map_shared_fixed(run_va, run_len, linux_prot, backing.fd, backing.offset)?;
                applied.push(AppliedRun {
                    start_idx: idx,
                    end_idx: run_end,
                    kind: AppliedRunKind::MapShared,
                });
                idx = run_end;
            }
            PageProtectKind::MapAnonNone => {
                let mut run_end = idx + 1;
                while run_end < end_idx
                    && classify_page_protect(region.pages[run_end], linux_prot)
                        == PageProtectKind::MapAnonNone
                {
                    run_end += 1;
                }
                let (run_va, run_len) = region.run_bounds(idx, run_end)?;
                applied
                    .try_reserve(1)
                    .map_err(XmemError::AllocationCapacity)?;
                map_anonymous_fixed(run_va, run_len, PROT_NONE)?;
                applied.push(AppliedRun {
                    start_idx: idx,
                    end_idx: run_end,
                    kind: AppliedRunKind::MapAnonNone,
                });
                idx = run_end;
            }
            PageProtectKind::Mprotect => {
                let mut run_end = idx + 1;
                while run_end < end_idx
                    && classify_page_protect(region.pages[run_end], linux_prot)
                        == PageProtectKind::Mprotect
                {
                    run_end += 1;
                }
                let (run_va, run_len) = region.run_bounds(idx, run_end)?;
                applied
                    .try_reserve(1)
                    .map_err(XmemError::AllocationCapacity)?;
                protect_va(run_va, run_len, linux_prot)?;
                applied.push(AppliedRun {
                    start_idx: idx,
                    end_idx: run_end,
                    kind: AppliedRunKind::Mprotect,
                });
                idx = run_end;
            }
        }
    }
    Ok(())
}

pub(crate) fn protect_non_reserved_range(
    slabs: &PhysicalSlabPool,
    region: &mut VirtualRegion,
    start_idx: usize,
    end_idx: usize,
    protect: MemoryProtect,
    raw_protect: u32,
    linux_prot: i32,
) -> Result<(), XmemError> {
    let mut applied = Vec::new();
    if let Err(err) =
        apply_protect_runs(slabs, region, start_idx, end_idx, linux_prot, &mut applied)
    {
        rollback_protect_runs(slabs, region, &applied);
        return Err(err);
    }
    for page in &mut region.pages[start_idx..end_idx] {
        page.set_protection(protect, raw_protect);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsFd;

    use uvr_runtime_core::MemoryProtect;

    use super::*;
    use crate::abi::{PAGE_NOACCESS, PAGE_READWRITE, PageGranule};
    use crate::arena::{VirtualAllocParams, XMemArena};
    use crate::phys_io::pwrite_all;
    use crate::slab::PageIoTarget;
    use crate::sys::{PROT_READ, PROT_WRITE, host_page_size, reserve_va_aligned};
    use crate::sys_read::safe_read_va_into;

    const PAGE0_TAG: [u8; 4] = 0x1122_3344u32.to_le_bytes();
    const PAGE1_TAG: [u8; 4] = 0x5566_7788u32.to_le_bytes();

    fn write_pfn_tag(arena: &XMemArena, pfn: u64, tag: [u8; 4]) {
        let targets = match arena.resolve_page_io_targets(&[pfn]) {
            Ok(targets) => targets,
            Err(err) => panic!("resolve_page_io_targets failed: {err}"),
        };
        let Some(PageIoTarget::Backed(backed)) = targets.first() else {
            panic!("expected backed page target");
        };
        assert!(pwrite_all(backed.fd.as_fd(), backed.offset, &tag).is_ok());
    }

    fn setup_three_page_noaccess_region() -> (XMemArena, u64, u64) {
        let page_size = match host_page_size() {
            Ok(sz) => sz,
            Err(err) => panic!("host_page_size failed: {err}"),
        };
        let mut arena = XMemArena::new();
        let pfns = match arena.allocate_physical_pages(PageGranule::Size64KiB, 3, None) {
            Ok(p) => p,
            Err(err) => panic!("allocate_physical_pages failed: {err}"),
        };
        let step_bytes = PageGranule::Size64KiB.bytes().max(page_size);
        let size = step_bytes * 3;
        let pages = match XMemArena::allocate_reserved_pages(size, step_bytes) {
            Ok(pages) => pages,
            Err(err) => panic!("allocate_reserved_pages failed: {err}"),
        };
        let reservation = match reserve_va_aligned(None, None, size, step_bytes) {
            Ok(reservation) => reservation,
            Err(err) => panic!("reserve_va_aligned failed: {err}"),
        };
        let va = match arena.insert_region(
            reservation,
            step_bytes,
            VirtualAllocParams {
                granule: PageGranule::Size64KiB,
                protect: MemoryProtect::NoAccess,
                raw_protect: PAGE_NOACCESS,
                is_physical: true,
            },
            pages,
        ) {
            Ok(v) => v,
            Err(err) => panic!("insert_region failed: {err}"),
        };
        assert!(arena.map_physical_pages(va, 3, Some(&pfns)).is_ok());
        write_pfn_tag(&arena, pfns[0], PAGE0_TAG);
        write_pfn_tag(&arena, pfns[1], PAGE1_TAG);
        (arena, va, page_size)
    }

    #[test]
    fn coalesces_contiguous_shared_runs_and_restores_on_rollback() {
        let (mut arena, va, page_size) = setup_three_page_noaccess_region();
        let rw = PROT_READ | PROT_WRITE;
        let page0_va = va;
        let page1_va = va + PageGranule::Size64KiB.bytes();
        let Some(region) = arena.regions.get_mut(&va) else {
            panic!("region missing");
        };

        let mut applied = Vec::new();
        assert!(apply_protect_runs(&arena.slabs, region, 0, 3, rw, &mut applied).is_ok());
        assert_eq!(applied.len(), 1);
        assert_eq!(applied[0].start_idx, 0);
        assert_eq!(applied[0].end_idx, 3);
        rollback_protect_runs(&arena.slabs, region, &applied);

        let mut probe = [0u8; 4];
        assert!(matches!(
            safe_read_va_into(page0_va, &mut probe, page_size),
            Ok(false)
        ));

        assert!(
            protect_non_reserved_range(
                &arena.slabs,
                region,
                0,
                3,
                MemoryProtect::ReadWrite,
                PAGE_READWRITE,
                rw,
            )
            .is_ok()
        );
        let mut anon_applied = Vec::new();
        assert!(
            apply_protect_runs(&arena.slabs, region, 0, 3, PROT_NONE, &mut anon_applied).is_ok()
        );
        assert_eq!(anon_applied.len(), 1);
        assert!(matches!(
            safe_read_va_into(page0_va, &mut probe, page_size),
            Ok(false)
        ));
        rollback_protect_runs(&arena.slabs, region, &anon_applied);
        assert!(matches!(
            safe_read_va_into(page0_va, &mut probe, page_size),
            Ok(true)
        ));
        assert_eq!(probe, PAGE0_TAG);
        assert!(matches!(
            safe_read_va_into(page1_va, &mut probe, page_size),
            Ok(true)
        ));
        assert_eq!(probe, PAGE1_TAG);
    }

    #[test]
    fn rolls_back_mid_range_shared_protect_failure() {
        let (mut arena, va, page_size) = setup_three_page_noaccess_region();
        let rw = PROT_READ | PROT_WRITE;
        let page0_va = va;
        let page1_va = va + PageGranule::Size64KiB.bytes();
        let Some(region) = arena.regions.get_mut(&va) else {
            panic!("region missing");
        };

        let saved_page2 = region.pages[2];
        region.pages[2] = PageState::MappedPhysical {
            pfn: u64::MAX,
            protect: MemoryProtect::NoAccess,
            raw_protect: PAGE_NOACCESS,
        };
        assert!(
            protect_non_reserved_range(
                &arena.slabs,
                region,
                0,
                3,
                MemoryProtect::ReadWrite,
                PAGE_READWRITE,
                rw,
            )
            .is_err()
        );
        assert_eq!(region.pages[0].linux_prot(), PROT_NONE);
        assert_eq!(region.pages[1].linux_prot(), PROT_NONE);

        let mut probe = [0u8; 4];
        assert!(matches!(
            safe_read_va_into(page0_va, &mut probe, page_size),
            Ok(false)
        ));
        assert!(matches!(
            safe_read_va_into(page1_va, &mut probe, page_size),
            Ok(false)
        ));

        region.pages[2] = saved_page2;
        assert!(
            protect_non_reserved_range(
                &arena.slabs,
                region,
                0,
                3,
                MemoryProtect::ReadWrite,
                PAGE_READWRITE,
                rw,
            )
            .is_ok()
        );
        assert!(matches!(
            safe_read_va_into(page0_va, &mut probe, page_size),
            Ok(true)
        ));
        assert_eq!(probe, PAGE0_TAG);
        assert!(matches!(
            safe_read_va_into(page1_va, &mut probe, page_size),
            Ok(true)
        ));
        assert_eq!(probe, PAGE1_TAG);
    }
}
