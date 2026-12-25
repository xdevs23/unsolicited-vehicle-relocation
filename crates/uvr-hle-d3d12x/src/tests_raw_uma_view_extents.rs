// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, InputElementSummary, PipelineKind, PipelineStageMask,
    PipelineStateDescriptor, PixelFormat, RecordedGpuOp,
};
use uvr_guest_mem::ReadableVmaMap;
use uvr_runtime_core::{PhysicalPageStore, PhysicalPageStoreConsumer};

use super::super::{
    MAX_ROOT_VIEW_EXTENT_BYTES, PooledRawUmaBindings, ROOT_VIEW_WINDOW_BYTES, TILE_BYTES,
    buffer_handle, raw_draw_streams,
};
use super::{descriptor_buffer_bindings, submit_cmd};
use crate::abi::{
    D3D12_REQ_CONSTANT_BUFFER_BYTES, D3D12ConstantBufferViewDesc, D3D12IndexBufferView,
    D3D12VertexBufferView, raw_vertex_stream_bytes,
};
use crate::device_descriptors::handle_create_cbv;
use crate::raw_uma_heap_buffers::{RawUmaHeapBufferPool, RawUmaHeapSpan};
use crate::state::{
    BoundVertexBuffer, BufferSource, BundleRootConstantOverlay, CbvSrvUavDescriptor, DeviceState,
    ObjectTables, RecordedDrawState,
};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_live_uma_fixture::UniformPageStore;
use crate::tests_srv_views::DrawHarness;
use uvr_bridge_abi::ComInterfaceId;

const HEAP_VA: u64 = 0x0000_2E00_0000_0000;
const FLOAT_ONE: u32 = 0x3F80_0000;

fn begin_draw(h: &DrawHarness) {
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
}

#[test]
fn garbage_stream_views_over_a_readable_heap_create_no_gpu_buffer() {
    let h = DrawHarness::new(b"garbage_stream_views_vs");
    let store = Arc::new(UniformPageStore::new(
        0x3F,
        &[(HEAP_VA, HEAP_VA + (2 << 30))],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);
    let vbv = D3D12VertexBufferView {
        buffer_location: HEAP_VA + 0xA40,
        size_in_bytes: FLOAT_ONE,
        stride_in_bytes: FLOAT_ONE,
    };
    let ibv = D3D12IndexBufferView {
        buffer_location: HEAP_VA + 0x2_0A40,
        size_in_bytes: FLOAT_ONE,
        format: FLOAT_ONE,
    };
    begin_draw(&h);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 47, &[ptr_u64(&raw const ibv)]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let snap = submit_cmd(&h);
    assert_eq!((snap.created_buffers, snap.uploads.len()), (0, 0));
    assert!(!snap.submitted_ops.iter().any(|op| matches!(
        op,
        RecordedGpuOp::BindVertexBuffers { .. } | RecordedGpuOp::BindIndexBuffer(_)
    )));
    h.release();
}

#[test]
fn a_vertex_stream_reaches_no_further_than_its_stride_allows() {
    assert_eq!(raw_vertex_stream_bytes(4096, 16), Some(4096));
    assert_eq!(raw_vertex_stream_bytes(1 << 30, 2048), Some(1 << 30));
    assert_eq!(raw_vertex_stream_bytes(1 << 30, 0), Some(2048));
    assert_eq!(raw_vertex_stream_bytes(64, 0), Some(64));
    assert_eq!(raw_vertex_stream_bytes(64, 2049), None);
}

#[test]
fn unsized_root_views_reach_the_end_of_mapped_title_memory_while_constant_buffers_keep_64_kib() {
    let span = RawUmaHeapSpan {
        base_va: HEAP_VA,
        byte_size: 8 * TILE_BYTES,
        buffer: buffer_handle(4),
    };
    let mut pool = RawUmaHeapBufferPool::default();
    assert!(pool.try_insert_with_kind(span, false));
    let (constants, structure) = (HEAP_VA + 0x100, HEAP_VA + TILE_BYTES);
    let mut roots = BTreeSet::from([constants, structure]);
    let mut pooled = PooledRawUmaBindings::take_from(
        &pool,
        256,
        &mut BTreeSet::new(),
        &mut BTreeSet::new(),
        &mut roots,
    );
    let mapped_end = HEAP_VA + 6 * TILE_BYTES;
    pooled.extend_unsized_root_views(
        &BTreeSet::from([structure]),
        &ReadableVmaMap::from_coalesced(Arc::from([(HEAP_VA, mapped_end)])),
        None,
        None,
    );

    let slices: BTreeSet<(u64, u64)> = pooled
        .root_view_slices()
        .map(|(_, gpu_va, len)| (gpu_va, len))
        .collect();
    assert_eq!(
        slices,
        BTreeSet::from([
            (constants, ROOT_VIEW_WINDOW_BYTES),
            (structure, 5 * TILE_BYTES),
        ])
    );
    pooled.extend_unsized_root_views(
        &BTreeSet::from([constants]),
        &ReadableVmaMap::from_coalesced(Arc::from([])),
        None,
        None,
    );
    assert!(
        pooled
            .root_view_slices()
            .any(|(_, gpu_va, len)| { (gpu_va, len) == (constants, ROOT_VIEW_WINDOW_BYTES) })
    );
    let Some(write) = pooled.resolve_root_write(structure) else {
        panic!("structure must resolve");
    };
    assert_eq!(
        (write.offset, write.reachable_bytes),
        (TILE_BYTES, 5 * TILE_BYTES)
    );
}

#[test]
fn root_uav_over_a_raw_buffer_larger_than_64_kib_binds_all_of_it() {
    const BUFFER_BYTES: u64 = 5 << 20;
    let h = DrawHarness::new(b"large_root_uav_vs");
    let store = Arc::new(UniformPageStore::new(
        0x21,
        &[(HEAP_VA, HEAP_VA + BUFFER_BYTES)],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);
    begin_draw(&h);
    ok_slot(&h.module, h.cmd, 46, &[1, HEAP_VA]);
    ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA + 0x2_0000]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let snap = submit_cmd(&h);
    let ranges: BTreeSet<(u32, u64, u64)> = descriptor_buffer_bindings(&snap)
        .into_iter()
        .map(|(binding, _, offset, range)| (binding, offset, range))
        .collect();
    assert_eq!(
        ranges,
        BTreeSet::from([(1, 0, BUFFER_BYTES), (2, 0x2_0000, BUFFER_BYTES - 0x2_0000)])
    );
    h.release();
}

#[test]
fn prior_small_tile_does_not_suppress_growing_lone_root_srv_or_uav() {
    const BUFFER_BYTES: u64 = 5 << 20;
    let h = DrawHarness::new(b"prior_tile_root_srv_vs");
    let store = Arc::new(UniformPageStore::new(
        0x22,
        &[(HEAP_VA, HEAP_VA + BUFFER_BYTES)],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);

    let vbv = D3D12VertexBufferView {
        buffer_location: HEAP_VA,
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };
    begin_draw(&h);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let first = submit_cmd(&h);
    assert_eq!(first.created_buffers, 1);

    ok_slot(&h.module, h.alloc, 8, &[]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, h.alloc.handle);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, h.pso.handle);
    ok_slot(
        &h.module,
        h.cmd,
        10,
        &[
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
        ],
    );
    begin_draw(&h);
    ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let second = submit_cmd(&h);
    let srv_ranges: BTreeSet<(u32, u64, u64)> = descriptor_buffer_bindings(&second)
        .into_iter()
        .map(|(binding, _, offset, range)| (binding, offset, range))
        .collect();
    assert_eq!(srv_ranges, BTreeSet::from([(2, 0, BUFFER_BYTES)]));
    h.release();
}

#[test]
fn root_view_creation_and_200_mib_span_binding_both_cap_at_16_mib() {
    const LARGE_SPAN: u64 = 200 << 20;
    let span = RawUmaHeapSpan {
        base_va: HEAP_VA,
        byte_size: LARGE_SPAN,
        buffer: buffer_handle(7),
    };
    let mut pool = RawUmaHeapBufferPool::default();
    assert!(pool.try_insert_with_kind(span, false));
    let mut roots = BTreeSet::from([HEAP_VA]);
    let mut pooled = PooledRawUmaBindings::take_from(
        &pool,
        256,
        &mut BTreeSet::new(),
        &mut BTreeSet::new(),
        &mut roots,
    );
    pooled.extend_unsized_root_views(
        &BTreeSet::from([HEAP_VA]),
        &ReadableVmaMap::from_coalesced(Arc::from([(HEAP_VA, HEAP_VA + LARGE_SPAN)])),
        None,
        Some((&pool, 256)),
    );
    let slices: Vec<(u64, u64)> = pooled
        .root_view_slices()
        .map(|(_, gpu_va, len)| (gpu_va, len))
        .collect();
    assert_eq!(slices, vec![(HEAP_VA, MAX_ROOT_VIEW_EXTENT_BYTES)]);

    let mapped_32_mib: u64 = 32 << 20;
    let h = DrawHarness::new(b"capped_root_srv_vs");
    let store = Arc::new(UniformPageStore::new(
        0x23,
        &[(HEAP_VA, HEAP_VA + mapped_32_mib)],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);
    begin_draw(&h);
    ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let snap = submit_cmd(&h);
    let ranges: BTreeSet<(u32, u64, u64)> = descriptor_buffer_bindings(&snap)
        .into_iter()
        .map(|(binding, _, offset, range)| (binding, offset, range))
        .collect();
    assert_eq!(ranges, BTreeSet::from([(2, 0, MAX_ROOT_VIEW_EXTENT_BYTES)]));
    h.release();
}

fn empty_pso(input_elements: Vec<InputElementSummary>) -> PipelineStateDescriptor {
    let d = crate::pso_abi::ParsedPipelineDesc::default_d3d12(PipelineKind::Graphics);
    PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([1; 32]),
        kind: PipelineKind::Graphics,
        stages: PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT,
        stage_digests: Vec::new(),
        root_signature_digest: None,
        root_argument_layout: None,
        color_formats: d.color_formats,
        depth_format: d.depth_format,
        sample_count: d.sample_count,
        sample_quality: d.sample_quality,
        topology_class: d.topology_class,
        strip_cut: d.strip_cut,
        blend: d.blend,
        rasterizer: d.rasterizer,
        depth_stencil: d.depth_stencil,
        input_elements,
        stream_output: d.stream_output,
        view_instancing: d.view_instancing,
        sample_mask: d.sample_mask,
        flags: d.flags,
    }
}

#[test]
fn raw_draw_streams_filters_out_vertex_slots_unused_by_the_input_layout() {
    let pso = empty_pso(vec![InputElementSummary {
        semantic_name: String::from("POSITION"),
        semantic_index: 0,
        format: PixelFormat::Rgba32Float,
        input_slot: 0,
        aligned_byte_offset: Some(0),
        per_instance: false,
        instance_step_rate: 0,
        shader_location: Some(0),
    }]);
    let state = RecordedDrawState {
        pipeline_digest: ContentDigest::from_bytes([1; 32]),
        variant: DrawVariantKey::default(),
        topology_set: true,
        pso_descriptor: Arc::new(pso),
        rtv_resources: Vec::new(),
        rtv_subresources: Vec::new(),
        dsv_resource: None,
        dsv_subresource: None,
        viewports: Vec::new(),
        scissors: Vec::new(),
        stencil_ref: None,
        blend_factor: None,
        depth_bounds: None,
        vertex_buffers: vec![
            Some(BoundVertexBuffer {
                source: BufferSource::RawUma {
                    gpu_va: HEAP_VA,
                    size: 256,
                },
                size: 256,
                stride: 16,
            }),
            Some(BoundVertexBuffer {
                source: BufferSource::RawUma {
                    gpu_va: HEAP_VA + 0x1000,
                    size: 512,
                },
                size: 512,
                stride: 16,
            }),
        ],
        index_buffer: None,
        root_constants: Vec::new(),
        root_constant_overlay: BundleRootConstantOverlay::default(),
        root_views: Vec::new(),
        root_tables: Vec::new(),
        root_signature: None,
        bound_sampler_heap: None,
        bound_resource_heap: None,
    };
    let fetched: Vec<(u64, u64)> = raw_draw_streams(&state).collect();
    assert_eq!(fetched, vec![(HEAP_VA, 256)]);

    let mut no_layout = state;
    no_layout.pso_descriptor = Arc::new(empty_pso(Vec::new()));
    let all: Vec<(u64, u64)> = raw_draw_streams(&no_layout).collect();
    assert_eq!(all, vec![(HEAP_VA, 256), (HEAP_VA + 0x1000, 512)]);
}

#[test]
fn create_cbv_caps_raw_constant_buffer_view_size_at_64_kib() {
    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    tables.devices.extend([(1, DeviceState::new(None, None))]);
    let desc = D3D12ConstantBufferViewDesc {
        buffer_location: HEAP_VA,
        size_in_bytes: 256 * 1024,
        pad0: 0,
    };
    let dest_cpu_handle = 0x5000u64;
    let outcome = handle_create_cbv(
        &mut tables,
        1,
        &[ptr_u64(&raw const desc), dest_cpu_handle],
        false,
    );
    assert_eq!(outcome.return_value, 0);
    let view = tables.devices[&1]
        .cbv_srv_uav_views
        .get(&dest_cpu_handle)
        .copied();
    match view {
        Some(CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. }) => {
            assert_eq!(gpu_va, HEAP_VA);
            assert_eq!(size, D3D12_REQ_CONSTANT_BUFFER_BYTES);
        }
        other => panic!("expected capped RawUmaBuffer CBV, got {other:?}"),
    }
}
