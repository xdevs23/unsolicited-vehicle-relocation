// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
mod linux_streaming_tests {
    use crate::tests::linux_pages::{MappedPages, PROT_NONE, PROT_READ, PROT_WRITE};
    use crate::{GuestMemError, try_read_prefix, try_read_slice, write_slice};

    fn pattern(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| u8::try_from((i * 29 + (i >> 8) * 7 + 3) & 0xFF).unwrap_or(0))
            .collect()
    }

    #[test]
    fn try_read_slice_reads_multi_page_range_across_geometric_chunks() {
        let pages = MappedPages::new(9, PROT_READ | PROT_WRITE);
        let page_size = pages.page_size();
        let offset = 77usize;
        let len = page_size * 8 + 131;
        let expected = pattern(len);
        let start_va = pages.addr() + u64::try_from(offset).unwrap_or(0);

        // SAFETY: All 9 pages are mapped `PROT_READ | PROT_WRITE` and `offset + len <= 9 * page_size`.
        unsafe {
            assert_eq!(write_slice(start_va, &expected), Ok(()));
            assert_eq!(try_read_slice(start_va, len), Ok(expected.clone()));
            assert_eq!(try_read_prefix(start_va, len), Ok(expected));
        }
    }

    #[test]
    fn try_read_slice_rejects_huge_claimed_length_hitting_prot_none_without_huge_allocation() {
        let pages = MappedPages::new(2, PROT_READ | PROT_WRITE);
        let page_size = pages.page_size();
        let expected_page0 = pattern(page_size);
        let base_va = pages.addr();

        // SAFETY: Page 0 is mapped `PROT_READ | PROT_WRITE` with size `page_size`.
        unsafe {
            assert_eq!(write_slice(base_va, &expected_page0), Ok(()));
        }
        pages.protect_page(1, PROT_NONE);

        let huge_len = 512 * 1024 * 1024usize;
        // SAFETY: `try_read_slice` uses `process_vm_readv` and stops at page 1 (`PROT_NONE`) without faulting.
        let result = unsafe { try_read_slice(base_va, huge_len) };
        assert_eq!(result, Err(GuestMemError::UnreadableMemory));
    }

    #[test]
    fn try_read_prefix_stops_at_prot_none_boundary_and_errors_when_first_page_unreadable() {
        let pages = MappedPages::new(4, PROT_READ | PROT_WRITE);
        let page_size = pages.page_size();
        let base_va = pages.addr();
        let readable_len = page_size * 2;
        let full_pattern = pattern(readable_len);

        // SAFETY: Pages 0..2 are mapped `PROT_READ | PROT_WRITE`.
        unsafe {
            assert_eq!(write_slice(base_va, &full_pattern), Ok(()));
        }
        pages.protect_page(2, PROT_NONE);

        let huge_len = 512 * 1024 * 1024usize;
        // SAFETY: `try_read_prefix` probes via `process_vm_readv` without faulting on `PROT_NONE`.
        let aligned_prefix = unsafe { try_read_prefix(base_va, huge_len) };
        assert_eq!(aligned_prefix, Ok(full_pattern.clone()));

        let offset = 123usize;
        let offset_va = base_va + u64::try_from(offset).unwrap_or(0);
        // SAFETY: `try_read_prefix` probes via `process_vm_readv` without faulting on `PROT_NONE`.
        let unaligned_prefix = unsafe { try_read_prefix(offset_va, huge_len) };
        assert_eq!(unaligned_prefix, Ok(full_pattern[offset..].to_vec()));

        let page2_va = base_va + u64::try_from(page_size * 2).unwrap_or(0);
        // SAFETY: `try_read_prefix` probes `PROT_NONE` page safely without faulting.
        let unreadable = unsafe { try_read_prefix(page2_va, huge_len) };
        assert_eq!(unreadable, Err(GuestMemError::UnreadableMemory));

        // SAFETY: Zero-length prefix read never dereferences `addr`.
        let empty = unsafe { try_read_prefix(0, 0) };
        assert_eq!(empty, Ok(Vec::new()));

        // SAFETY: Null address with non-zero length is rejected before syscall.
        let null_err = unsafe { try_read_prefix(0, 64) };
        assert_eq!(null_err, Err(GuestMemError::NullPointer));
    }
}
