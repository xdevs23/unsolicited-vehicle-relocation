// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::clear_com_vtables;
use uvr_gfx_core::{
    ContentDigest, DeviceOpenRequest, DrawVariantKey, GraphicsBackend, GraphicsBackendConsumer,
    GraphicsDevice, PipelineKind, PipelineStageMask, PipelineStateDescriptor,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use super::LiveUmaReadabilityMap;
use crate::D3D12XModule;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::guids::IID_ID3D12DEVICE;
use crate::raw_uma_heap_buffers::{
    UncoveredHeapStaging, materialize_resource_heap_raw_uma_spans, raw_uma_span_limits,
};
use crate::state::{
    BoundVertexBuffer, BufferSource, BundleRootConstantOverlay, DeviceState, ObjectTables,
    RecordedCmdOp, RecordedDrawState,
};
use crate::state_services::D3D12XServices;
use crate::submit_profile::SubmitProfile;
use crate::tests::create_device_with_iid;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::uma_mirror::{pack_uma_staging, snapshot_uma_staging};
use crate::uma_read::LiveUmaSource;
use crate::uma_upload_pipeline::tests::CapsOverrideBackend;

const SMALL_BUDGET: u32 = 64 * 1024;
const OVERSIZED_HOST_LEN: usize = 128 * 1024;

fn capped_backend() -> (
    MockGpuHandle,
    Arc<CapsOverrideBackend>,
    Arc<dyn GraphicsDevice>,
) {
    let mock_handle = MockGpuHandle::new();
    let mock_backend = Arc::new(MockGraphicsBackend {
        state: mock_handle.clone(),
    });
    let (backend, _, _) = CapsOverrideBackend::new(mock_backend, SMALL_BUDGET);
    let backend = Arc::new(backend);
    let gpu = backend
        .open_device(&DeviceOpenRequest {
            preferred_device_uuid: None,
            enable_presentation: false,
            run_pipeline_cache_probe: false,
        })
        .unwrap_or_else(|err| panic!("open_device failed: {err:?}"));
    (mock_handle, backend, gpu)
}

#[test]
fn limit_host_views_caps_host_process_ranges_without_page_store() {
    let heap = GuestBuffer::new_zeroed(8192)
        .unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"));
    let profile = SubmitProfile::default();
    let map = LiveUmaReadabilityMap::snapshot(None, &profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    assert_eq!(
        map.classify_range(heap.addr(), 8192)
            .unwrap_or_else(|err| panic!("classify failed: {err:?}")),
        Some(LiveUmaSource::HostProcess)
    );
    map.limit_host_views(4096);
    assert_eq!(
        map.classify_range(heap.addr(), 8192)
            .unwrap_or_else(|err| panic!("classify failed: {err:?}")),
        None
    );
    assert_eq!(
        map.classify_range(heap.addr(), 4096)
            .unwrap_or_else(|err| panic!("classify failed: {err:?}")),
        Some(LiveUmaSource::HostProcess)
    );
}

#[test]
fn planning_raw_uma_spans_enforces_host_view_limit_on_fresh_readability_map() {
    let (mock_handle, backend, gpu) = capped_backend();
    let (max_span_bytes, max_buffer_size) = raw_uma_span_limits(gpu.capabilities());
    assert_eq!(max_span_bytes, u64::from(SMALL_BUDGET));
    let oversized_u64 = u64::try_from(OVERSIZED_HOST_LEN).unwrap_or(0);
    assert!(oversized_u64 <= max_buffer_size);

    clear_com_vtables();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(backend);
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let host = GuestBuffer::new_zeroed(OVERSIZED_HOST_LEN)
        .unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"));
    let profile = SubmitProfile::default();
    let readability = LiveUmaReadabilityMap::snapshot(None, &profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    let res = materialize_resource_heap_raw_uma_spans(
        &module.inner,
        dev.handle,
        Arc::from([]),
        vec![(host.addr(), oversized_u64)],
        &readability,
    );
    assert!(res.is_ok(), "planning failed: {res:?}");
    assert_eq!(mock_handle.snapshot().created_buffers, 0);
    module.release_com(dev.iface_id, dev.handle);
    clear_com_vtables();
}

#[test]
fn staging_raw_uma_slices_enforces_host_view_limit_on_fresh_readability_map() {
    let (_, _, gpu) = capped_backend();
    let (max_span_bytes, max_buffer_size) = raw_uma_span_limits(gpu.capabilities());
    assert_eq!(max_span_bytes, u64::from(SMALL_BUDGET));
    let oversized_u64 = u64::try_from(OVERSIZED_HOST_LEN).unwrap_or(0);
    assert!(oversized_u64 <= max_buffer_size);

    let host = GuestBuffer::new_zeroed(OVERSIZED_HOST_LEN)
        .unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"));
    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let dev_handle = 1u64;
    let dev = DeviceState::new(Some(gpu), None);
    tables.devices.extend([(dev_handle, dev)]);

    let d = crate::pso_abi::ParsedPipelineDesc::default_d3d12(PipelineKind::Graphics);
    let pso = Arc::new(PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([7; 32]),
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
        input_elements: Vec::new(),
        stream_output: d.stream_output,
        view_instancing: d.view_instancing,
        sample_mask: d.sample_mask,
        flags: d.flags,
    });
    let ops = [RecordedCmdOp::Draw {
        state: Box::new(RecordedDrawState {
            pipeline_digest: ContentDigest::from_bytes([7; 32]),
            variant: DrawVariantKey::default(),
            topology_set: true,
            pso_descriptor: pso,
            rtv_resources: Vec::new(),
            rtv_subresources: Vec::new(),
            dsv_resource: None,
            dsv_subresource: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            stencil_ref: None,
            blend_factor: None,
            depth_bounds: None,
            vertex_buffers: vec![Some(BoundVertexBuffer {
                source: BufferSource::RawUma {
                    gpu_va: host.addr(),
                    size: oversized_u64,
                },
                size: oversized_u64,
                stride: 16,
            })],
            index_buffer: None,
            root_constants: Vec::new(),
            root_constant_overlay: BundleRootConstantOverlay::default(),
            root_views: Vec::new(),
            root_tables: Vec::new(),
            root_signature: None,
            bound_sampler_heap: None,
            bound_resource_heap: None,
        }),
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    }];
    let services = D3D12XServices::new();
    let mut desc_cache = DescriptorTableCache::new(&tables, dev_handle);
    let snap = snapshot_uma_staging(
        &services,
        &tables,
        dev_handle,
        &ops,
        true,
        UncoveredHeapStaging::Collect,
        &mut desc_cache,
    )
    .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    let Some(staging) = snap.staging else {
        panic!("expected staging snapshot for oversized host slice");
    };
    let profile = SubmitProfile::default();
    let readability = LiveUmaReadabilityMap::snapshot(None, &profile)
        .unwrap_or_else(|err| panic!("readability snapshot failed: {err:?}"));
    let packed = pack_uma_staging(&services, staging, &readability)
        .unwrap_or_else(|err| panic!("pack failed: {err:?}"));
    assert!(packed.is_none());
}
