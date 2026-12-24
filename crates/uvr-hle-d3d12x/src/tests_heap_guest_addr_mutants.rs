// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::num::NonZeroU64;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GlobalVaTableEntry, InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
};

use super::bvh_reaudit_tests::aligned_guest_pages;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::global_va_table::heaps_of_heap_guest_address_pipelines;
use crate::guest_address::tests::{HEAP, STRUCTURE_VA, TraceDevice};
use crate::pso_resolve_state::{
    ResolvedPipelineEntry, ResolvedPipelineUsage, apply_resolved_pipelines_on_tables,
};
use crate::resource_heap_sync::{
    evict_destroyed_resource_from_heaps, refresh_bound_resource_heaps,
};
use crate::tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap};

fn encode_vsharp(gpu_va: u64, byte_size: u32) -> [u8; 32] {
    let lo = u32::try_from(gpu_va & 0xFFFF_FFFF).unwrap_or(0);
    let hi = u32::try_from((gpu_va >> 32) & 0xFFFF).unwrap_or(0);
    let w3 = (1 << 12) | 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let words = [lo, hi, byte_size, w3, 0, 0, 0, 0];
    let mut out = [0u8; 32];
    for (idx, word) in words.into_iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

struct HeapGuestAddressMockResolver {
    heap_pipe: PipelineHandle,
    plain_pipe: PipelineHandle,
}

impl PipelineResolver for HeapGuestAddressMockResolver {
    fn resolve_graphics(
        &self,
        _: &uvr_gfx_core::PipelineStateDescriptor,
        _: &DrawVariantKey,
        _: &[uvr_gfx_core::StageBytecodeRef<'_>],
    ) -> Result<uvr_gfx_core::ResolvedPipeline, GfxError> {
        Err(GfxError::AllocatorStateCorrupted)
    }

    fn resolve_compute(
        &self,
        _: &uvr_gfx_core::PipelineStateDescriptor,
        _: uvr_gfx_core::StageBytecodeRef<'_>,
    ) -> Result<uvr_gfx_core::ResolvedPipeline, GfxError> {
        Err(GfxError::AllocatorStateCorrupted)
    }

    fn on_frame_boundary(&self, _: FramePaceSample) -> Result<FrameOptimizationReport, GfxError> {
        Ok(FrameOptimizationReport::default())
    }

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        Ok(())
    }

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }

    fn pipeline_descriptor_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        None
    }

    fn pipeline_uses_sampler_heap(&self, _: PipelineHandle) -> bool {
        false
    }

    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        None
    }

    fn pipeline_uses_global_va_table(&self, handle: PipelineHandle) -> bool {
        handle == self.heap_pipe || handle == self.plain_pipe
    }

    fn pipeline_uses_heap_guest_address(&self, handle: PipelineHandle) -> bool {
        handle == self.heap_pipe
    }
}

#[test]
fn pso_resolve_state_propagates_pipeline_uses_heap_guest_address() {
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    let heap_pipe = PipelineHandle::new(NonZeroU64::MIN.saturating_add(10));
    let plain_pipe = PipelineHandle::new(NonZeroU64::MIN.saturating_add(11));
    let resolver = HeapGuestAddressMockResolver {
        heap_pipe,
        plain_pipe,
    };
    let heap_digest = ContentDigest::from_bytes([0xA1; 32]);
    let plain_digest = ContentDigest::from_bytes([0xA2; 32]);
    let make_entry = |digest, handle| ResolvedPipelineEntry {
        key: (digest, DrawVariantKey::default()),
        handle,
        descriptor_slots: None,
        sampler_slots: None,
        table_slot_limits: None,
        sampler_table_slot_limits: None,
        inline_samplers: None,
        sampled_image_bindings: Vec::new(),
        storage_image_bindings: Vec::new(),
        usage: ResolvedPipelineUsage::from_resolver(&resolver, handle),
        workgroup_size: None,
    };
    apply_resolved_pipelines_on_tables(
        &mut fixture.direct.tables,
        fixture.dev_handle,
        vec![
            make_entry(heap_digest, heap_pipe),
            make_entry(plain_digest, plain_pipe),
        ],
    );
    assert_eq!(
        fixture
            .device()
            .pipeline_uses_heap_guest_address
            .get(&heap_pipe),
        Some(&true)
    );
    assert_eq!(
        fixture
            .device()
            .pipeline_uses_heap_guest_address
            .get(&plain_pipe),
        Some(&false)
    );
    let heap_ops = [make_dispatch_op(
        heap_digest,
        DrawVariantKey::default(),
        HEAP,
    )];
    let plain_ops = [make_dispatch_op(
        plain_digest,
        DrawVariantKey::default(),
        HEAP,
    )];
    assert_eq!(
        heaps_of_heap_guest_address_pipelines(
            &fixture.direct.tables,
            fixture.dev_handle,
            &heap_ops
        ),
        BTreeSet::from([HEAP])
    );
    assert_eq!(
        heaps_of_heap_guest_address_pipelines(
            &fixture.direct.tables,
            fixture.dev_handle,
            &plain_ops,
        ),
        BTreeSet::new()
    );
}

struct LiveHeapCacheFixture {
    fixture: TraceDevice,
    heap_mem: uvr_guest_mem::GuestBuffer,
    heap_va: u64,
    heap_skip: usize,
    res_handle: u64,
    res_va: u64,
    ops: [crate::state::RecordedCmdOp; 1],
}

impl LiveHeapCacheFixture {
    fn new() -> Self {
        let (heap_mem, heap_va, heap_skip) = aligned_guest_pages(2);
        let mut fixture = TraceDevice::new();
        let dev = fixture.dev;
        let pipeline = PipelineHandle::new(NonZeroU64::MIN);
        fixture
            .device()
            .pipeline_uses_resource_heap
            .extend([(pipeline, true)]);
        let buf_desc = D3D12ResourceDesc {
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
        let res = fixture
            .direct
            .committed_resource(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc);
        let res_va = fixture.direct.tables.resources[&res.handle].gpu_va;
        let mut heap_state = make_resource_heap(fixture.dev_handle, 64);
        heap_state.cpu_start = heap_va;
        heap_state.cpu_end = heap_va + 64 * 32;
        heap_state.gpu_start = heap_va;
        heap_state.host_alloc = Some((heap_va, 64 * 32));
        fixture
            .direct
            .tables
            .descriptor_heaps
            .extend([(HEAP, heap_state)]);
        let ops = [fixture.trace(HEAP)];
        Self {
            fixture,
            heap_mem,
            heap_va,
            heap_skip,
            res_handle: res.handle,
            res_va,
            ops,
        }
    }

    fn write(&self, off: usize, bytes: &[u8]) {
        assert!(self.heap_mem.write_at(self.heap_skip + off, bytes));
    }

    fn mark_dirty_and_refresh(&mut self) {
        self.fixture
            .device()
            .uma_dirty_tracker
            .record_dirty_va_ranges(&[(self.heap_va, self.heap_va + BUFFER_SYNC_PAGE_SIZE)]);
        self.refresh();
    }

    fn refresh(&mut self) {
        assert!(
            refresh_bound_resource_heaps(
                &mut self.fixture.direct.tables,
                self.fixture.dev_handle,
                &self.ops,
                true,
                None,
            )
            .is_ok()
        );
    }

    fn heap_slots(&mut self) -> Vec<GlobalVaTableEntry> {
        self.fixture
            .table_entries(&self.ops)
            .into_iter()
            .filter(|e| e.is_heap_slot())
            .collect()
    }

    fn rebuilds(&self) -> u64 {
        self.fixture
            .direct
            .tables
            .descriptor_heaps
            .get(&HEAP)
            .and_then(|h| h.guest_address_cache.as_ref())
            .map_or(0, |c| c.rebuilds)
    }
}

#[test]
fn all_four_decoded_guest_slot_mutation_sites_invalidate_heap_guest_address_cache() {
    let mut env = LiveHeapCacheFixture::new();
    assert_eq!(env.heap_slots(), []);
    assert_eq!(env.rebuilds(), 1);

    env.write(32, &encode_vsharp(STRUCTURE_VA + 0x100, 128));
    env.refresh();
    assert_eq!(
        env.heap_slots(),
        [GlobalVaTableEntry::heap_slot(1, STRUCTURE_VA + 0x100)]
    );
    assert_eq!(env.rebuilds(), 2);

    env.write(32, &[0u8; 32]);
    env.mark_dirty_and_refresh();
    assert_eq!(env.heap_slots(), []);
    assert_eq!(env.rebuilds(), 3);

    env.write(2 * 32, &encode_vsharp(env.res_va, 256));
    env.mark_dirty_and_refresh();
    assert_eq!(
        env.heap_slots(),
        [GlobalVaTableEntry::heap_slot(2, env.res_va)]
    );
    assert_eq!(env.rebuilds(), 4);

    let res_handle = env.res_handle;
    let Some(released) = env.fixture.direct.tables.resources.remove(&res_handle) else {
        panic!("resource must exist before eviction");
    };
    evict_destroyed_resource_from_heaps(&mut env.fixture.direct.tables, res_handle, &released);
    assert_eq!(env.heap_slots(), []);
    assert_eq!(env.rebuilds(), 5);

    env.write(2 * 32, &[0u8; 32]);
    env.write(4 * 32, &encode_vsharp(STRUCTURE_VA + 0x400, 128));
    env.mark_dirty_and_refresh();
    assert_eq!(
        env.heap_slots(),
        [GlobalVaTableEntry::heap_slot(4, STRUCTURE_VA + 0x400)]
    );
    assert_eq!(env.rebuilds(), 6);

    env.write(0, &[0u8; 64 * 32]);
    if let Some(heap) = env.fixture.direct.tables.descriptor_heaps.get_mut(&HEAP) {
        heap.raw_heap_shadow_initialized = false;
    }
    env.refresh();
    assert_eq!(env.heap_slots(), []);
    assert_eq!(env.rebuilds(), 7);
}
