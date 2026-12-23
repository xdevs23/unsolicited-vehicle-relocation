// SPDX-License-Identifier: MIT

use uvr_runtime_core::{ApiModule, ApiStatus, PhysicalPageStore};

use super::page_store::{allocate_64k_pfns, reserve_physical_va};
use super::{ptr_u64, slice_from_va, sym};
use crate::actor::{XMemCommand, XMemPhysicalCommand};
use crate::phys_io::write_page_targets;
use crate::slab::PageIoTarget;
use crate::{XMemAddressSpace, XMemModule};

const PAGE_64K: usize = 64 * 1024;

fn free_pfn(module: &XMemModule, pfn: u64) {
    let freed = module.invoke(&sym("XMemFreePhysicalPages"), &[1, ptr_u64(&raw const pfn)]);
    assert_eq!(freed.status, ApiStatus::Ok);
}

fn pin(space: &XMemAddressSpace, pfns: &[u64]) -> Vec<PageIoTarget> {
    space
        .ask_arena(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::PinPageIoTargets {
                pfns: pfns.to_vec(),
                reply,
            })
        })
        .unwrap_or_else(|err| panic!("pin failed: {err}"))
}

fn finish_write(space: &XMemAddressSpace, pfns: &[u64], byte_len: usize) {
    let finished = space.inner.ask(|reply| {
        XMemCommand::Physical(XMemPhysicalCommand::FinishPinnedPageWrite {
            pfns: pfns.to_vec(),
            first_page_offset: 0,
            byte_len,
            reply,
        })
    });
    assert!(finished.is_ok());
}

fn read_page(space: &XMemAddressSpace, pfn: u64) -> Vec<u8> {
    let mut bytes = vec![0xEE; PAGE_64K];
    assert!(space.read_pages(&[pfn], 0, &mut bytes).is_ok());
    bytes
}

#[test]
fn page_freed_during_a_write_is_reused_only_after_the_write_finishes() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let victim = allocate_64k_pfns(&module, 1)[0];

    let targets = pin(&space, &[victim, victim]);
    free_pfn(&module, victim);
    let mut held = Vec::new();
    for _ in 0..64 {
        let next = allocate_64k_pfns(&module, 1)[0];
        assert_ne!(next, victim);
        held.push(next);
    }
    let payload = vec![0xA5; 2 * PAGE_64K];
    let written = write_page_targets(&targets, 0, &payload);
    assert!(matches!(written, Ok((len, None)) if len == payload.len()));
    for &pfn in &held {
        assert_eq!(read_page(&space, pfn), vec![0; PAGE_64K]);
    }

    finish_write(&space, &[victim, victim], payload.len());
    assert!(space.write_pages(&[victim], 0, &[1]).is_err());
    let reused = (0..1024)
        .map(|_| allocate_64k_pfns(&module, 1)[0])
        .find(|&pfn| pfn == victim);
    assert_eq!(reused, Some(victim));
    assert_eq!(read_page(&space, victim), vec![0; PAGE_64K]);
}

#[test]
fn completed_and_rejected_writes_leave_no_pin_behind() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);
    let bogus = u64::MAX / 2;

    assert!(space.write_pages(&pfns, 0, &[7; 64]).is_ok());
    assert!(space.write_pages(&pfns, PAGE_64K, &[7; 64]).is_err());
    assert!(space.write_pages(&[pfns[0], bogus], 0, &[7; 64]).is_err());
    assert_eq!(read_page(&space, pfns[0])[..64], [7; 64]);

    for &pfn in &pfns {
        free_pfn(&module, pfn);
        assert!(space.read_pages(&[pfn], 0, &mut [0; 8]).is_err());
    }
}

#[test]
fn pinning_a_mapped_page_keeps_its_mapping_and_write_tracking() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 1);
    let va = reserve_physical_va(&module, 1);
    let mapped = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[va, 1, ptr_u64(pfns.as_ptr())],
    );
    assert_eq!(mapped.status, ApiStatus::Ok);
    let Ok((cursor, _)) = space.written_virtual_ranges_since(0) else {
        panic!("write log query failed");
    };

    assert!(space.write_pages(&pfns, 16, &[9; 32]).is_ok());
    assert_eq!(slice_from_va(va, 48)[16..], [9; 32]);
    let Ok((_, Some(written))) = space.written_virtual_ranges_since(cursor) else {
        panic!("write log query failed");
    };
    assert_eq!(written, [(va + 16, va + 48)]);
}
