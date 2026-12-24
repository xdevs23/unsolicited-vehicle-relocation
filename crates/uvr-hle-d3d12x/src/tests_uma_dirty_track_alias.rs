// SPDX-License-Identifier: MIT

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux_x86_64 {
    use std::collections::HashSet;
    use std::ptr;
    use std::sync::Arc;

    use uvr_actor::ConsistentCell;
    use uvr_gfx_core::{ContentDigest, DrawVariantKey};
    use uvr_hle_xmem::{XMemAddressSpace, XMemModule};
    use uvr_runtime_core::{
        AliasedVirtualRangesVersioned, ApiModule, ApiStatus, MappedVirtualRanges, PageMappingBatch,
        PhysicalPageStore, RuntimeError, SymbolKey, WrittenVirtualRanges,
    };

    use crate::abi::XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS;
    use crate::buffer_dirty_track::UmaDirtyTracker;
    use crate::descriptor_mem::encode_tagged_descriptor_bytes;
    use crate::fast_views::FastTableViews;
    use crate::raw_uma_heap_buffers::{
        RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
    };
    use crate::resource_heap_sync::refresh_resource_heap_slots;
    use crate::state::{CbvSrvUavDescriptor, DeviceState, ObjectTables};
    use crate::tests_buffer_element::raw_element;
    use crate::tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap};
    use crate::tests_uma_dirty_track::{buffer_handle, make_mock_device, resolve_and_commit};

    const MEM_RESERVE: u64 = 0x0000_2000;
    const MEM_PHYSICAL: u64 = 0x0040_0000;
    const PAGE_READWRITE: u64 = 0x04;
    const PAGE_64K: u64 = 64 * 1024;
    const PAGE_64K_USIZE: usize = 64 * 1024;

    fn sym(name: &str) -> SymbolKey {
        SymbolKey::Name(name.to_owned())
    }

    fn ptr_u64<T>(p: *const T) -> u64 {
        u64::try_from(p.addr()).unwrap_or_else(|err| panic!("pointer exceeds u64: {err}"))
    }

    fn mut_ptr_u64<T>(p: *mut T) -> u64 {
        u64::try_from(p.addr()).unwrap_or_else(|err| panic!("pointer exceeds u64: {err}"))
    }

    #[derive(Clone, Copy, Default)]
    struct StoreCounters {
        read_virtual_calls: usize,
        read_virtual_bytes: usize,
        expand_calls: usize,
        versioned_changed_calls: usize,
    }

    struct CountingXMemStore {
        inner: Arc<dyn PhysicalPageStore>,
        counters: Arc<ConsistentCell<StoreCounters>>,
    }

    impl CountingXMemStore {
        fn new(inner: XMemAddressSpace) -> Self {
            Self {
                inner: Arc::new(inner),
                counters: Arc::new(ConsistentCell::new(StoreCounters::default())),
            }
        }

        fn wrap(&self, inner: Arc<dyn PhysicalPageStore>) -> Arc<dyn PhysicalPageStore> {
            Arc::new(Self {
                inner,
                counters: Arc::clone(&self.counters),
            })
        }

        fn reset(&self) {
            self.counters.modify(|_| (StoreCounters::default(), ()));
        }

        fn snapshot(&self) -> StoreCounters {
            *self.counters.read()
        }
    }

    impl PhysicalPageStore for CountingXMemStore {
        fn write_pages(
            &self,
            pfns: &[u64],
            first_page_offset: usize,
            data: &[u8],
        ) -> Result<(), RuntimeError> {
            self.inner.write_pages(pfns, first_page_offset, data)
        }

        fn read_pages(
            &self,
            pfns: &[u64],
            first_page_offset: usize,
            out: &mut [u8],
        ) -> Result<(), RuntimeError> {
            self.inner.read_pages(pfns, first_page_offset, out)
        }

        fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError> {
            let len = out.len();
            self.counters.modify(|cur| {
                let mut next = *cur;
                next.read_virtual_calls += 1;
                next.read_virtual_bytes += len;
                (next, ())
            });
            self.inner.read_virtual_range(va, out)
        }

        fn snapshot_mapped_virtual_ranges(
            &self,
        ) -> Result<Option<MappedVirtualRanges>, RuntimeError> {
            let snapshot = self.inner.snapshot_mapped_virtual_ranges()?;
            Ok(snapshot.map(|snapshot| {
                let pinned_store = snapshot.pinned_store.map(|inner| self.wrap(inner));
                assert!(pinned_store.is_some());
                MappedVirtualRanges {
                    pinned_store,
                    ..snapshot
                }
            }))
        }

        fn written_virtual_ranges_since(
            &self,
            cursor: u64,
        ) -> Result<WrittenVirtualRanges, RuntimeError> {
            self.inner.written_virtual_ranges_since(cursor)
        }

        fn aliased_virtual_ranges(&self) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
            self.inner.aliased_virtual_ranges()
        }

        fn aliased_virtual_ranges_versioned(
            &self,
            since_gen: u64,
        ) -> Result<Option<AliasedVirtualRangesVersioned>, RuntimeError> {
            let res = self.inner.aliased_virtual_ranges_versioned(since_gen)?;
            if matches!(res, Some((_, Some(_)))) {
                self.counters.modify(|cur| {
                    let mut next = *cur;
                    next.versioned_changed_calls += 1;
                    (next, ())
                });
            }
            Ok(res)
        }

        fn expand_aliased_dirty_ranges(
            &self,
            dirty_va_ranges: &[(u64, u64)],
        ) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
            self.counters.modify(|cur| {
                let mut next = *cur;
                next.expand_calls += 1;
                (next, ())
            });
            self.inner.expand_aliased_dirty_ranges(dirty_va_ranges)
        }

        fn copy_page_mappings(
            &self,
            pool_va: u64,
            pool_page_count: u32,
            batches: &[PageMappingBatch<'_>],
        ) -> Result<Vec<(u64, u64)>, RuntimeError> {
            self.inner
                .copy_page_mappings(pool_va, pool_page_count, batches)
        }
    }

    struct XMemAliasPair {
        module: XMemModule,
        pfn: u64,
        va1: u64,
        va2: u64,
    }

    impl XMemAliasPair {
        fn new() -> (Self, CountingXMemStore) {
            let space = XMemAddressSpace::new();
            let module = XMemModule::new(space.clone());
            let mut page_count = 1u64;
            let mut pfn = 0u64;
            let alloc = module.invoke(
                &sym("XMemAllocatePhysicalPages"),
                &[
                    0,
                    mut_ptr_u64(&raw mut page_count),
                    mut_ptr_u64(&raw mut pfn),
                ],
            );
            assert_eq!(alloc.status, ApiStatus::Ok);
            assert_eq!(alloc.return_value, 1);

            let reserve = || {
                let out = module.invoke(
                    &sym("XMemVirtualAlloc"),
                    &[0, PAGE_64K, MEM_RESERVE | MEM_PHYSICAL, 0, PAGE_READWRITE],
                );
                assert_eq!(out.status, ApiStatus::Ok);
                assert_ne!(out.return_value, 0);
                out.return_value
            };
            let va1 = reserve();
            let va2 = reserve();
            assert_ne!(va1, va2);

            for va in [va1, va2] {
                let map = module.invoke(
                    &sym("XMemMapPhysicalPages"),
                    &[va, 1, ptr_u64(&raw const pfn)],
                );
                assert_eq!(map.status, ApiStatus::Ok);
            }
            (
                Self {
                    module,
                    pfn,
                    va1,
                    va2,
                },
                CountingXMemStore::new(space),
            )
        }

        fn write_va1(&self, offset: usize, data: &[u8]) {
            Self::write_mapped(self.va1, offset, data);
        }

        fn write_va2(&self, offset: usize, data: &[u8]) {
            Self::write_mapped(self.va2, offset, data);
        }

        fn write_mapped(base_va: u64, offset: usize, data: &[u8]) {
            assert!(
                offset
                    .checked_add(data.len())
                    .is_some_and(|end| end <= PAGE_64K_USIZE)
            );
            let addr = base_va
                .checked_add(
                    u64::try_from(offset).unwrap_or_else(|err| panic!("offset exceeds u64: {err}")),
                )
                .unwrap_or_else(|| panic!("va overflow"));
            let dst = usize::try_from(addr).unwrap_or_else(|err| panic!("va exceeds usize: {err}"));
            // SAFETY: `base_va` is a live read-write 64 KiB mapping owned by `self` via `XMemMapPhysicalPages`, and `[offset, offset + data.len())` is bounds-checked inside `PAGE_64K_USIZE`.
            unsafe {
                ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    ptr::with_exposed_provenance_mut::<u8>(dst),
                    data.len(),
                );
            }
        }
    }

    impl Drop for XMemAliasPair {
        fn drop(&mut self) {
            for va in [self.va2, self.va1] {
                assert_eq!(
                    self.module
                        .invoke(&sym("XMemMapPhysicalPages"), &[va, 1, 0])
                        .status,
                    ApiStatus::Ok
                );
                assert_eq!(
                    self.module.invoke(&sym("XMemFree"), &[va, 0]).status,
                    ApiStatus::Ok
                );
            }
            assert_eq!(
                self.module
                    .invoke(
                        &sym("XMemFreePhysicalPages"),
                        &[1, ptr_u64(&raw const self.pfn)]
                    )
                    .status,
                ApiStatus::Ok
            );
        }
    }

    #[test]
    fn xmem_aliased_buffer_skips_clean_probes_and_propagates_va2_cpu_writes_to_va1() {
        let (pair, store) = XMemAliasPair::new();
        let initial = vec![0x3Au8; PAGE_64K_USIZE];
        pair.write_va1(0, &initial);

        let gpu_dev = make_mock_device();
        let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
        let dev_handle = 1u64;
        let heap_handle = 2u64;
        let span_buf = buffer_handle(9101);
        let digest = ContentDigest::from_bytes([0xAB; 32]);
        let variant = DrawVariantKey::default();
        let mut dev = DeviceState::new(Some(gpu_dev), None);
        dev.resource_heap_variants
            .extend([(digest, vec![variant.clone()])]);
        tables.devices.extend([(dev_handle, dev)]);
        tables
            .descriptor_heaps
            .extend([(heap_handle, make_resource_heap(dev_handle, 8))]);
        let redundant = commit_raw_uma_heap_spans_on_tables(
            &mut tables,
            dev_handle,
            RawUmaHeapSpanCommit {
                spans: vec![(
                    RawUmaHeapSpan {
                        base_va: pair.va1,
                        byte_size: PAGE_64K,
                        buffer: span_buf,
                    },
                    true,
                )],
                evict_bound_cap: None,
                heap_span_room: None,
            },
        );
        assert_eq!(redundant, Vec::new());
        let ops = [make_dispatch_op(digest, variant, heap_handle)];

        let f1 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
        assert_eq!(f1.len(), 1);
        assert_eq!(f1[0].2, initial);

        store.reset();
        let f2 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
        assert_eq!(f2.len(), 0);
        let c2 = store.snapshot();
        assert_eq!(c2.read_virtual_calls, 0);
        assert_eq!(c2.read_virtual_bytes, 0);
        assert_eq!(c2.expand_calls, 0);
        assert_eq!(c2.versioned_changed_calls, 0);

        let mut expected = initial;
        let patch = [0xDEu8, 0xAD, 0xBE, 0xEF, 0x42, 0x99, 0x17, 0xC3];
        let patch_off = 0x2080usize;
        pair.write_va2(patch_off, &patch);
        expected[patch_off..patch_off + patch.len()].copy_from_slice(&patch);

        store.reset();
        let f3 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
        let c3 = store.snapshot();
        assert_eq!(c3.expand_calls, 1);
        assert_eq!(c3.versioned_changed_calls, 0);
        assert_eq!(f3.len(), 1);
        assert_eq!(f3[0].0, span_buf);
        let flush_off = usize::try_from(f3[0].1).unwrap_or(usize::MAX);
        assert!(patch_off >= flush_off);
        assert!(patch_off + patch.len() <= flush_off + f3[0].2.len());
        let rel = patch_off - flush_off;
        assert_eq!(&f3[0].2[rel..rel + patch.len()], &patch);
        assert_eq!(f3[0].2, expected[flush_off..flush_off + f3[0].2.len()]);

        store.reset();
        let f4 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
        assert_eq!(f4.len(), 0);
        let c4 = store.snapshot();
        assert_eq!(c4.read_virtual_calls, 0);
        assert_eq!(c4.read_virtual_bytes, 0);
        assert_eq!(c4.expand_calls, 0);
        assert_eq!(c4.versioned_changed_calls, 0);
    }

    #[test]
    fn xmem_aliased_descriptor_heap_detects_va2_write_and_returns_empty_when_clean() {
        let (pair, store) = XMemAliasPair::new();
        pair.write_va1(0, &vec![0u8; PAGE_64K_USIZE]);

        let desc0 = CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va: 0x6000_0000,
            size: 256,
            is_uav: false,
            element: raw_element(16),
        };
        let raw0 = encode_tagged_descriptor_bytes(Some(desc0));
        pair.write_va1(0, &raw0);

        let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
        let dev_handle = 1u64;
        let heap_handle = 77u64;
        let slot_count = u32::try_from(PAGE_64K_USIZE / 32).unwrap_or(0);
        tables
            .devices
            .extend([(dev_handle, DeviceState::new(None, None))]);
        let mut heap = make_resource_heap(dev_handle, slot_count);
        heap.cpu_start = pair.va1;
        heap.cpu_end = pair.va1 + PAGE_64K;
        heap.gpu_start = pair.va1;
        heap.host_alloc = Some((pair.va1, XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS));
        tables.descriptor_heaps.extend([(heap_handle, heap)]);

        refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, Some(&store))
            .unwrap_or_else(|err| panic!("initial heap refresh failed: {err:?}"));
        if let Some(h) = tables.descriptor_heaps.get_mut(&heap_handle) {
            assert_eq!(h.decoded_guest_slots.get(&0), Some(&desc0));
            h.dirty_resource_slots.clear();
        }

        refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, Some(&store))
            .unwrap_or_else(|err| panic!("alias warmup refresh failed: {err:?}"));
        if let Some(h) = tables.descriptor_heaps.get_mut(&heap_handle) {
            assert!(h.dirty_resource_slots.is_empty());
        }

        store.reset();
        refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, Some(&store))
            .unwrap_or_else(|err| panic!("clean heap refresh failed: {err:?}"));
        let c_clean = store.snapshot();
        assert_eq!(c_clean.expand_calls, 0);
        assert_eq!(c_clean.versioned_changed_calls, 0);
        if let Some(h) = tables.descriptor_heaps.get(&heap_handle) {
            assert!(h.dirty_resource_slots.is_empty());
        }

        let desc300 = CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va: 0x7100_0000,
            size: 512,
            is_uav: false,
            element: raw_element(32),
        };
        let raw300 = encode_tagged_descriptor_bytes(Some(desc300));
        let slot_idx = 300u32;
        pair.write_va2(300 * 32, &raw300);

        store.reset();
        refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, Some(&store))
            .unwrap_or_else(|err| panic!("va2 write heap refresh failed: {err:?}"));
        let c_dirty = store.snapshot();
        assert_eq!(c_dirty.expand_calls, 1);
        assert_eq!(c_dirty.versioned_changed_calls, 0);
        if let Some(h) = tables.descriptor_heaps.get_mut(&heap_handle) {
            assert_eq!(h.decoded_guest_slots.get(&slot_idx), Some(&desc300));
            assert_eq!(h.dirty_resource_slots, HashSet::from([slot_idx]));
            h.dirty_resource_slots.clear();
        }

        store.reset();
        let tracker = UmaDirtyTracker::new();
        let Some(ep0) = tracker.arm_va_range(pair.va1, PAGE_64K) else {
            panic!("direct arm_va_range failed");
        };
        let Some((ep1, _)) = tracker
            .scan_va_range_since(pair.va1, PAGE_64K, ep0, Some(&store))
            .unwrap_or_else(|err| panic!("direct warmup scan failed: {err:?}"))
        else {
            panic!("expected Some warmup scan");
        };
        store.reset();
        let Some((ep2, clean_ranges)) = tracker
            .scan_va_range_since(pair.va1, PAGE_64K, ep1, Some(&store))
            .unwrap_or_else(|err| panic!("direct clean scan failed: {err:?}"))
        else {
            panic!("expected Some clean scan");
        };
        assert_eq!(clean_ranges, Vec::new());
        assert_eq!(store.snapshot().expand_calls, 0);

        pair.write_va2(4096 + 64, &[0x9Eu8; 16]);
        let Some((_, dirty_ranges)) = tracker
            .scan_va_range_since(pair.va1, PAGE_64K, ep2, Some(&store))
            .unwrap_or_else(|err| panic!("direct va2 dirty scan failed: {err:?}"))
        else {
            panic!("expected Some dirty scan");
        };
        assert_eq!(dirty_ranges, vec![(pair.va1, pair.va1 + PAGE_64K)]);
        assert_eq!(store.snapshot().expand_calls, 1);
    }
}
