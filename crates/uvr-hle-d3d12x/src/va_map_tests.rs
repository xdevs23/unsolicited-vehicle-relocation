// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::BufferHandle;
use uvr_runtime_core::{GPU_VA_40BIT_LIMIT, UMA_VA_LIMIT};

use crate::error::D3D12XError;
use crate::va_map::{GpuVaEntry, GpuVaMap};

#[test]
fn gpu_va_map_allocates_reclaims_aliases_placed_and_rejects_invalid() {
    let mut map = GpuVaMap::new();
    assert!(matches!(
        map.allocate_va(0, 65_536),
        Err(D3D12XError::InvalidArgument)
    ));
    assert!(matches!(
        map.allocate_va(4096, 0),
        Err(D3D12XError::InvalidArgument)
    ));
    assert!(matches!(
        map.allocate_va(4096, 300),
        Err(D3D12XError::InvalidArgument)
    ));

    let va1 = match map.allocate_va(4096, 256) {
        Ok(va) => va,
        Err(err) => panic!("va1 allocation failed: {err}"),
    };
    let va2 = match map.allocate_va(8192, 65_536) {
        Ok(va) => va,
        Err(err) => panic!("va2 allocation failed: {err}"),
    };
    assert!(va2 >= va1 + 4096);

    let buf1 = BufferHandle::new(NonZeroU64::MIN);
    assert!(
        map.insert(GpuVaEntry {
            resource_handle: 10,
            buffer: Some(buf1),
            base_va: va1,
            size: 4096,
        })
        .is_ok()
    );
    assert!(
        map.insert(GpuVaEntry {
            resource_handle: 20,
            buffer: None,
            base_va: va2,
            size: 8192,
        })
        .is_ok()
    );
    assert!(matches!(
        map.insert(GpuVaEntry {
            resource_handle: 30,
            buffer: None,
            base_va: va1,
            size: 4096,
        }),
        Err(D3D12XError::VaRangeOverlap { base_va, size })
            if base_va == va1 && size == 4096
    ));
    assert_eq!(
        map.resolve(va1).map(|(e, off)| (e.resource_handle, off)),
        Some((10, 0))
    );

    assert!(map.remove(va1).is_some());
    assert_eq!(map.resolve(va1), None);
    let va_reclaimed = match map.allocate_va(4096, 256) {
        Ok(va) => va,
        Err(err) => panic!("reclaimed allocation failed: {err}"),
    };
    assert_eq!(va_reclaimed, va1);

    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 40,
            buffer: None,
            base_va: va_reclaimed,
            size: 4096,
        })
        .is_ok()
    );
    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 41,
            buffer: None,
            base_va: va_reclaimed + 512,
            size: 4096,
        })
        .is_ok()
    );
    assert!(map.resolve(va_reclaimed + 1024).is_some());
    assert!(map.remove_placed(va_reclaimed, 40).is_some());
    assert_eq!(
        map.resolve(va_reclaimed + 1024)
            .map(|(e, off)| (e.resource_handle, off)),
        Some((41, 512))
    );
    assert!(map.remove_placed(va_reclaimed + 512, 41).is_some());
    assert!(map.release_va(va_reclaimed).is_some());
}

#[test]
fn gpu_va_map_stays_within_40_bit_partition_and_exhausts_at_limit() {
    let mut map = GpuVaMap::new();
    let va = match map.allocate_va(4096, 65_536) {
        Ok(va) => va,
        Err(err) => panic!("initial allocation failed: {err}"),
    };
    assert_eq!(va, UMA_VA_LIMIT);
    assert!((UMA_VA_LIMIT..GPU_VA_40BIT_LIMIT).contains(&va));
    assert_eq!(va >> 40, 0);
    assert!(map.release_va(va).is_some());

    let total_span = GPU_VA_40BIT_LIMIT - UMA_VA_LIMIT;
    assert!(matches!(
        map.allocate_va(total_span + 65_536, 65_536),
        Err(D3D12XError::VaSpaceExhausted)
    ));
    let full = match map.allocate_va(total_span, 65_536) {
        Ok(va) => va,
        Err(err) => panic!("full 40-bit partition allocation failed: {err}"),
    };
    assert_eq!(full, UMA_VA_LIMIT);
    assert!(matches!(
        map.allocate_va(65_536, 65_536),
        Err(D3D12XError::VaSpaceExhausted)
    ));
    assert!(
        map.insert(GpuVaEntry {
            resource_handle: 99,
            buffer: None,
            base_va: 0x0000_7000_0000_0000,
            size: 65_536,
        })
        .is_ok()
    );
    assert!(matches!(
        map.allocate_va(65_536, 65_536),
        Err(D3D12XError::VaSpaceExhausted)
    ));
    assert!(map.release_va(full).is_some());
    let after_release = match map.allocate_va(65_536, 65_536) {
        Ok(va) => va,
        Err(err) => panic!("allocation with high inserted entry failed: {err}"),
    };
    assert_eq!(after_release, UMA_VA_LIMIT);
    assert!(after_release + 65_536 <= GPU_VA_40BIT_LIMIT);
}

#[test]
fn gpu_va_map_allocate_skips_ranges_occupied_by_placed_entries() {
    let mut map = GpuVaMap::new();
    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 70,
            buffer: None,
            base_va: UMA_VA_LIMIT,
            size: 0x2_0000,
        })
        .is_ok()
    );
    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 71,
            buffer: None,
            base_va: UMA_VA_LIMIT + 0x1_0000,
            size: 0x1_0000,
        })
        .is_ok()
    );
    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 72,
            buffer: None,
            base_va: UMA_VA_LIMIT + 0x3_0000,
            size: 4096,
        })
        .is_ok()
    );

    let first = match map.allocate_va(65_536, 65_536) {
        Ok(va) => va,
        Err(err) => panic!("allocation after initial placed span failed: {err}"),
    };
    assert_eq!(first, UMA_VA_LIMIT + 0x2_0000);

    let second = match map.allocate_va(65_536, 65_536) {
        Ok(va) => va,
        Err(err) => panic!("allocation skipping second placed span failed: {err}"),
    };
    assert_eq!(second, UMA_VA_LIMIT + 0x4_0000);
    assert!(second + 65_536 <= GPU_VA_40BIT_LIMIT);
}

#[test]
fn gpu_va_map_bucketed_placed_resolve_matches_linear_order_for_nested_aliased_and_missing() {
    let mut map = GpuVaMap::new();
    let specs = [
        (1u64, 0x1000_0000u64, 0x100_0000u64),
        (2, 0x1000_0000, 0x1000),
        (3, 0x1000_0000, 0x4000),
        (4, 0x1000_2000, 0x1000),
        (5, 0x1000_8000, 0x8000),
        (6, 0x1000_8000, 0x1),
        (7, 0x1005_0000, 0x2_0000),
        (8, 0x1006_0000, 0x100),
        (9, 0x2000_0000, 0x1000),
    ];
    for &(handle, base, size) in &specs {
        assert!(
            map.insert_placed(GpuVaEntry {
                resource_handle: handle,
                buffer: None,
                base_va: base,
                size,
            })
            .is_ok()
        );
    }

    let linear_resolve = |entries: &[(u64, u64, u64)], va: u64| -> Option<(u64, u64)> {
        entries
            .iter()
            .filter(|&&(_, base, size)| va >= base && va - base < size)
            .max_by_key(|&&(handle, base, _)| (base, handle))
            .map(|&(handle, base, _)| (handle, va - base))
    };

    let probes = [
        0x0fff_ffffu64,
        0x1000_0000,
        0x1000_0fff,
        0x1000_1000,
        0x1000_2000,
        0x1000_2fff,
        0x1000_3000,
        0x1000_4000,
        0x1000_7fff,
        0x1000_8000,
        0x1000_8001,
        0x1000_ffff,
        0x1001_0000,
        0x1005_ffff,
        0x1006_0000,
        0x1006_00ff,
        0x1006_0100,
        0x10ff_ffff,
        0x1100_0000,
        0x1fff_ffff,
        0x2000_0000,
        0x2000_1000,
        0x9000_0000,
    ];
    for probe in probes {
        assert_eq!(
            map.resolve(probe).map(|(e, off)| (e.resource_handle, off)),
            linear_resolve(&specs, probe),
            "mismatch at probe 0x{probe:x}"
        );
    }

    assert!(map.remove_placed(0x1000_0000, 1).is_some());
    let remaining: Vec<_> = specs.iter().copied().filter(|&(h, _, _)| h != 1).collect();
    for probe in probes {
        assert_eq!(
            map.resolve(probe).map(|(e, off)| (e.resource_handle, off)),
            linear_resolve(&remaining, probe),
            "post-remove mismatch at probe 0x{probe:x}"
        );
    }
}
