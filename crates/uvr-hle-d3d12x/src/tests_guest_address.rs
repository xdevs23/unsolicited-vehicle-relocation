// SPDX-License-Identifier: MIT

#[path = "tests_guest_address_audit.rs"]
mod audit;
#[path = "tests_guest_address_views.rs"]
mod views;

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferElement, BufferHandle, BufferStrideTableEntry, ContentDigest, DescriptorResourceRef,
    DrawVariantKey, GLOBAL_VA_TABLE_ENTRY_BYTES, GLOBAL_VA_TABLE_HEADER_BYTES, GlobalVaTableEntry,
    PipelineHandle,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::CreatedComObject;

use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, commit_uma_buffer_digests, record_gpu_written_buffer_pages,
    resolve_source_flushes,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::descriptor_write_collector::{BoundBufferView, StrideCollection, WriteCollector};
use crate::device_descriptors::handle_create_srv_or_uav;
use crate::error::HRESULT_S_OK;
use crate::global_va_table::{heaps_of_heap_guest_address_pipelines, sync_global_va_table};
use crate::guest_address::descriptor_guest_address;
use crate::queue_flush::snapshot_source_flushes;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::{BoundSpanCap, RawUmaHeapSpan};
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE, D3D12ShaderResourceViewDescRaw,
};
use crate::state::{CbvSrvUavDescriptor, DeviceState, ImageDescriptorAccess, RecordedCmdOp};
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::ptr_u64;
use crate::tests_live_uma_fixture::with_readability;
use crate::tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap};

pub(crate) const STRUCTURE_VA: u64 = 0x0012_3456_0000;
pub(crate) const HEAP: u64 = 900;
pub(crate) const OTHER_HEAP: u64 = 901;

pub(crate) fn buffer_handle(raw: u64) -> BufferHandle {
    let Some(raw) = NonZeroU64::new(raw) else {
        panic!("buffer handles are non-zero");
    };
    BufferHandle::new(raw)
}

pub(crate) fn raw_view(gpu_va: u64) -> CbvSrvUavDescriptor {
    CbvSrvUavDescriptor::RawUmaBuffer {
        gpu_va,
        size: 128,
        is_uav: false,
        element: BufferElement::UNSPECIFIED,
    }
}

pub(crate) struct TraceDevice {
    pub(crate) direct: DirectTables,
    pub(crate) dev: CreatedComObject,
    pub(crate) dev_handle: u64,
    pub(crate) digest: ContentDigest,
}

impl TraceDevice {
    pub(crate) fn new() -> Self {
        let backend = MockGraphicsBackend {
            state: MockGpuHandle::new(),
        };
        let mut direct = DirectTables::new();
        let dev = direct.create_device(Some(&backend), None);
        let dev_handle = dev.handle;
        let digest = ContentDigest::from_bytes([0x5A; 32]);
        let mut fixture = Self {
            direct,
            dev,
            dev_handle,
            digest,
        };
        let pipeline = PipelineHandle::new(NonZeroU64::MIN);
        let dev = fixture.device();
        dev.resolved_pipelines
            .extend([((digest, DrawVariantKey::default()), pipeline)]);
        dev.pipeline_uses_global_va_table.extend([(pipeline, true)]);
        dev.pipeline_uses_heap_guest_address
            .extend([(pipeline, true)]);
        dev.resource_heap_variants
            .extend([(digest, vec![DrawVariantKey::default()])]);
        fixture
    }

    pub(crate) fn device(&mut self) -> &mut DeviceState {
        let Some(dev) = self.direct.tables.devices.get_mut(&self.dev_handle) else {
            panic!("device must exist");
        };
        dev
    }

    pub(crate) fn add_span(
        &mut self,
        base_va: u64,
        byte_size: u64,
        buffer: BufferHandle,
        in_resource_heap: bool,
    ) {
        let dev = self.device();
        dev.buffer_refcounts.extend([(buffer, 1)]);
        assert!(dev.raw_uma_heap_buffers.try_insert_with_kind(
            RawUmaHeapSpan {
                base_va,
                byte_size,
                buffer,
            },
            in_resource_heap,
        ));
    }

    pub(crate) fn add_bound_only_span(
        &mut self,
        base_va: u64,
        byte_size: u64,
        buffer: BufferHandle,
    ) {
        self.add_span(base_va, byte_size, buffer, false);
    }

    pub(crate) fn add_heap(&mut self, heap: u64, slots: &[(u32, CbvSrvUavDescriptor)]) {
        let mut state = make_resource_heap(self.dev_handle, 64);
        state.decoded_guest_slots.extend(slots.iter().copied());
        state.note_decoded_guest_slots_changed();
        self.direct.tables.descriptor_heaps.extend([(heap, state)]);
    }

    pub(crate) fn trace(&self, heap: u64) -> RecordedCmdOp {
        make_dispatch_op(self.digest, DrawVariantKey::default(), heap)
    }

    pub(crate) fn uploaded_pages(
        &mut self,
        ops: &[RecordedCmdOp],
    ) -> Vec<(BufferHandle, u64, u64)> {
        let tables = &mut self.direct.tables;
        let mut cache = DescriptorTableCache::new(tables, self.dev_handle);
        let snapshot = match snapshot_source_flushes(
            tables,
            self.dev_handle,
            ops,
            true,
            &PooledRawUmaBindings::default(),
            &mut cache,
            None,
        ) {
            Ok(snapshot) => snapshot,
            Err(err) => panic!("flush snapshot failed: {err}"),
        };
        let resolved = match with_readability(None, |map| resolve_source_flushes(&snapshot, map)) {
            Ok(resolved) => resolved,
            Err(err) => panic!("flush resolution failed: {err}"),
        };
        commit_uma_buffer_digests(tables, self.dev_handle, &resolved.digest_commits);
        resolved
            .flushes
            .iter()
            .map(|(_, buffer, offset, bytes, _)| {
                let pages = u64::try_from(bytes.len()).unwrap_or(0) / BUFFER_SYNC_PAGE_SIZE;
                (*buffer, offset / BUFFER_SYNC_PAGE_SIZE, pages)
            })
            .collect()
    }

    pub(crate) fn table_entries(&mut self, ops: &[RecordedCmdOp]) -> Vec<GlobalVaTableEntry> {
        let mut flushes = Vec::new();
        let synced = match sync_global_va_table(
            &mut self.direct.tables,
            self.dev_handle,
            ops,
            None,
            None,
            &PooledRawUmaBindings::default(),
            &mut flushes,
        ) {
            Ok(synced) => synced,
            Err(err) => panic!("global VA table sync failed: {err}"),
        };
        assert_eq!(synced.reservations.len(), 1);
        let reservation = &synced.reservations[0];
        let token = reservation.release_token();
        let entries: Vec<GlobalVaTableEntry> =
            reservation.uploaded_entries.clone().unwrap_or_default();
        self.device().global_va_table.release_reservation(token);
        let [(_, _, _, bytes, _)] = &flushes[..] else {
            panic!("one table upload expected, got {}", flushes.len());
        };
        let dword = |offset: usize| {
            let Some(&[b0, b1, b2, b3]) = bytes[offset..].first_chunk() else {
                panic!("table header is truncated");
            };
            usize::try_from(u32::from_le_bytes([b0, b1, b2, b3])).unwrap_or(0)
        };
        let heap_slots = entries.iter().filter(|entry| entry.is_heap_slot()).count();
        assert_eq!(
            (dword(0), dword(4)),
            (entries.len() - heap_slots, heap_slots)
        );
        assert!(entries.is_sorted_by_key(|entry| entry.guest_start));
        assert_eq!(
            bytes.len(),
            GLOBAL_VA_TABLE_HEADER_BYTES + entries.len() * GLOBAL_VA_TABLE_ENTRY_BYTES
        );
        entries
    }

    pub(crate) fn host_address(&mut self, buffer: BufferHandle) -> u64 {
        let Some(gpu) = self.device().gpu_device.as_ref().map(Arc::clone) else {
            panic!("mock GPU must be attached");
        };
        match gpu.buffer_device_address(buffer) {
            Ok(address) => address,
            Err(err) => panic!("mock buffer has a device address: {err}"),
        }
    }
}

pub(crate) fn lookup(entries: &[GlobalVaTableEntry], guest_va: u64) -> Option<u64> {
    entries
        .iter()
        .find(|entry| (entry.guest_start..entry.guest_end).contains(&guest_va))
        .map(|entry| guest_va.wrapping_add(entry.host_delta))
}

#[test]
fn unbound_gpu_built_structures_are_addressable_and_never_overwritten_by_guest_memory() {
    let page_bytes = usize::try_from(BUFFER_SYNC_PAGE_SIZE).unwrap_or(0);
    let Ok(memory) = GuestBuffer::new_zeroed(5 * page_bytes) else {
        panic!("guest memory must allocate");
    };
    let Some(base_va) = memory
        .addr()
        .checked_next_multiple_of(BUFFER_SYNC_PAGE_SIZE)
    else {
        panic!("guest memory must hold an aligned page");
    };
    let skipped = usize::try_from(base_va - memory.addr()).unwrap_or(0);
    assert!(memory.write_at(skipped, &vec![0x11; 4 * page_bytes]));
    let structure = buffer_handle(77);
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_bound_only_span(base_va, 4 * BUFFER_SYNC_PAGE_SIZE, structure);
    let ops = [fixture.trace(HEAP)];

    assert_eq!(fixture.uploaded_pages(&ops), [(structure, 0, 4)]);
    let dev_handle = fixture.dev_handle;
    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev_handle, structure, &[(1, 2)]);
    assert!(memory.write_at(skipped + 2 * page_bytes + 8, &[0xEE; 16]));
    assert_eq!(fixture.uploaded_pages(&ops), [(structure, 2, 1)]);

    assert!(memory.write_at(skipped + page_bytes + 8, &[0xDD; 16]));
    assert_eq!(fixture.uploaded_pages(&ops), [(structure, 1, 1)]);
    assert!(
        fixture
            .device()
            .buffer_sync
            .get(&structure)
            .is_some_and(|sync| sync.gpu_diverged_pages.is_empty())
    );

    let host = fixture.host_address(structure);
    let entries = fixture.table_entries(&ops);
    for offset in [0, BUFFER_SYNC_PAGE_SIZE + 48, 4 * BUFFER_SYNC_PAGE_SIZE - 4] {
        assert_eq!(lookup(&entries, base_va + offset), Some(host + offset));
    }
    assert_eq!(lookup(&entries, base_va + 4 * BUFFER_SYNC_PAGE_SIZE), None);
}

#[test]
fn overlapping_spans_resolve_to_the_buffer_that_bindings_use() {
    let (first, second) = (buffer_handle(5), buffer_handle(6));
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_bound_only_span(STRUCTURE_VA + 0x2000, 0x2000, first);
    fixture.add_bound_only_span(STRUCTURE_VA, 0x6000, second);
    let ops = [fixture.trace(HEAP)];
    let entries = fixture.table_entries(&ops);
    for offset in (0..0x6000).step_by(0x800) {
        let va = STRUCTURE_VA + offset;
        let bound = fixture.device().raw_uma_heap_buffers.resolve(va, 0x800);
        let Some((buffer, buffer_offset)) = bound else {
            panic!("offset {offset:#x} must be covered");
        };
        assert_eq!(
            lookup(&entries, va),
            Some(fixture.host_address(buffer) + buffer_offset),
            "offset {offset:#x}"
        );
    }
}

#[test]
fn tracing_keeps_gpu_written_spans_resident_while_idle_spans_are_evicted() {
    let (structure, idle) = (buffer_handle(8), buffer_handle(9));
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_bound_only_span(STRUCTURE_VA, 0x4000, structure);
    fixture.add_bound_only_span(STRUCTURE_VA + 0x10_0000, 0x4000, idle);
    let dev_handle = fixture.dev_handle;
    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev_handle, structure, &[(0, 4)]);
    for _ in 0..16 {
        fixture.device().raw_uma_heap_buffers.advance_frame();
    }
    let ops = [fixture.trace(HEAP)];
    assert_eq!(fixture.table_entries(&ops).len(), 2);
    let dev = fixture.device();
    dev.raw_uma_heap_buffers.advance_submit_gen();
    let buffer_sync = &dev.buffer_sync;
    let evicted = dev.raw_uma_heap_buffers.evict_lru_bound_only(
        BoundSpanCap::KeepRecentFrames {
            soft_cap_bytes: 0,
            vram_share_bytes: 0x10_0000,
        },
        |buf| {
            buffer_sync
                .get(&buf)
                .is_some_and(|sync| !sync.gpu_diverged_pages.is_empty())
        },
    );
    assert_eq!(evicted, [idle]);
}

#[test]
fn heap_slots_follow_the_guest_spans_in_slot_order() {
    let mut fixture = TraceDevice::new();
    fixture.add_heap(
        HEAP,
        &[
            (9, raw_view(STRUCTURE_VA + 0x900)),
            (3, raw_view(STRUCTURE_VA + 0x300)),
            (
                4,
                CbvSrvUavDescriptor::Image {
                    resource_handle: 1,
                    access: ImageDescriptorAccess::Srv,
                    view: None,
                },
            ),
        ],
    );
    fixture.add_bound_only_span(STRUCTURE_VA, 0x1000, buffer_handle(3));
    let ops = [fixture.trace(HEAP)];
    let entries = fixture.table_entries(&ops);
    assert_eq!(
        entries[1..],
        [
            GlobalVaTableEntry::heap_slot(3, STRUCTURE_VA + 0x300),
            GlobalVaTableEntry::heap_slot(9, STRUCTURE_VA + 0x900),
        ]
    );
}

#[test]
fn pipelines_without_global_memory_collect_no_heap_slots() {
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[(1, raw_view(0x1_0000))]);
    fixture.device().pipeline_uses_global_va_table.clear();
    let ops = [fixture.trace(HEAP)];
    assert!(
        heaps_of_heap_guest_address_pipelines(&fixture.direct.tables, fixture.dev_handle, &ops)
            .is_empty()
    );
}

#[test]
fn stride_entries_carry_guest_addresses_only_for_global_memory_pipelines() {
    let resource = DescriptorResourceRef::Buffer {
        buffer: buffer_handle(1),
        offset: 0,
        range: 128,
    };
    let structure = BoundBufferView {
        guest_address: Some(STRUCTURE_VA),
        ..BoundBufferView::default()
    };
    let addressed =
        BufferStrideTableEntry::new(6, BufferElement::UNSPECIFIED).with_guest_address(STRUCTURE_VA);
    for (uses_stride_table, uses_global_memory, expected) in [
        (true, true, vec![addressed]),
        (true, false, Vec::new()),
        (false, true, Vec::new()),
    ] {
        let collection = StrideCollection::for_pipeline(uses_stride_table, uses_global_memory);
        let mut collector = WriteCollector::with_capacity(1, collection);
        collector.push_buffer_view(0, 6, resource, structure);
        assert_eq!(collector.strides, expected);
        assert_eq!(collector.writes.len(), 1);
    }
}

#[test]
fn acceleration_structure_views_keep_their_location() {
    let mut direct = DirectTables::new();
    let dev = direct.create_device(None, None);
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 0x2000,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let buffer = direct.committed_resource(dev, D3D12_HEAP_TYPE_DEFAULT, &desc);
    let Some(buffer_va) = direct
        .tables
        .resources
        .get(&buffer.handle)
        .map(|resource| resource.gpu_va)
    else {
        panic!("committed buffer must exist");
    };
    for (slot, location) in [(1u64, buffer_va + 0x400), (2, STRUCTURE_VA)] {
        let view = D3D12ShaderResourceViewDescRaw {
            view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            payload_u64: location,
            ..D3D12ShaderResourceViewDescRaw::default()
        };
        let created = handle_create_srv_or_uav(
            &mut direct.tables,
            dev.handle,
            &[0, ptr_u64(&raw const view), slot * 32],
            false,
            false,
        );
        assert_eq!(created.return_value, HRESULT_S_OK);
        let Some(&stored) = direct
            .tables
            .devices
            .get(&dev.handle)
            .and_then(|dev| dev.cbv_srv_uav_views.get(&(slot * 32)))
        else {
            panic!("acceleration structure view must not become a null view");
        };
        assert_eq!(
            descriptor_guest_address(&direct.tables, stored),
            Some(location)
        );
    }
}
