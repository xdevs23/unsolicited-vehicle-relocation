// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    DrawSequence, DrawVariantKey, PipelineStageMask, PixelFormat, PrimitiveTopology, ShaderStage,
    ShaderTelemetryConsumer, ShaderTelemetrySource, ShaderTouchEvent,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12CommandQueueDesc, D3D12DescriptorHeapDesc, D3D12IndexBufferView, D3D12VertexBufferView,
    DxgiSampleDesc,
};
use crate::error::HRESULT_S_OK;
use crate::pso_abi::{
    D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw,
    D3D12PipelineStateStreamDescRaw,
};
use crate::tests::pso_tests::{
    bytecode_ref, create_test_root_sig, expect_u64, make_dummy_dxbc, open_pso_device,
    push_stream_shader, push_u32,
};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

pub(crate) struct RecordingTelemetryConsumer {
    events: Mutex<Vec<ShaderTouchEvent>>,
}

impl RecordingTelemetryConsumer {
    pub(crate) fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn snapshot(&self) -> Vec<ShaderTouchEvent> {
        match self.events.lock() {
            Ok(guard) => guard.clone(),
            Err(err) => panic!("recording consumer lock poisoned: {err}"),
        }
    }
}

impl ShaderTelemetryConsumer for RecordingTelemetryConsumer {
    fn record_shader_touch(&self, event: &ShaderTouchEvent) {
        match self.events.lock() {
            Ok(mut guard) => guard.push(event.clone()),
            Err(err) => panic!("recording consumer lock poisoned: {err}"),
        }
    }
}

pub(crate) struct TelemetryFixture {
    pub(crate) module: D3D12XModule,
    pub(crate) consumer: Arc<RecordingTelemetryConsumer>,
    pub(crate) dev: CreatedComObject,
    pub(crate) rs: CreatedComObject,
    pub(crate) unused_pso: CreatedComObject,
    pub(crate) active_pso: CreatedComObject,
    pub(crate) comp_pso: CreatedComObject,
    pub(crate) mesh_pso: CreatedComObject,
    pub(crate) rtv_heap: CreatedComObject,
    pub(crate) dsv_heap: CreatedComObject,
    pub(crate) rtv_h: u64,
    pub(crate) dsv_h: u64,
}

pub(crate) fn create_view_heap_and_format(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    create_slot: u16,
    fmt: u32,
) -> (CreatedComObject, u64) {
    let mut out_slot = 0u64;
    let desc = D3D12DescriptorHeapDesc {
        heap_type,
        num_descriptors: 4,
        flags: 0,
        node_mask: 1,
    };
    let heap = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let handle = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    assert_ne!(handle, 0);
    let rtv_desc = crate::abi::D3D12RtvDescRaw {
        format: fmt,
        ..crate::abi::D3D12RtvDescRaw::default()
    };
    let dsv_desc = crate::abi::D3D12DsvDescRaw {
        format: fmt,
        ..crate::abi::D3D12DsvDescRaw::default()
    };
    let desc_ptr = if create_slot == 21 {
        ptr_u64(&raw const dsv_desc)
    } else {
        ptr_u64(&raw const rtv_desc)
    };
    assert_eq!(
        module
            .invoke_com(
                dev.iface_id,
                dev.handle,
                create_slot,
                &[0, desc_ptr, handle]
            )
            .return_value,
        HRESULT_S_OK
    );
    (heap, handle)
}

fn create_mesh_stream_pso(
    module: &D3D12XModule,
    dev: CreatedComObject,
    rs_proxy_ptr: u64,
) -> CreatedComObject {
    let task_stage_bc = make_dummy_dxbc(&[(b"SHEX", b"mesh_as")]);
    let mesh_stage_bc = make_dummy_dxbc(&[(b"SHEX", b"mesh_ms")]);
    let mesh_frag_bc = make_dummy_dxbc(&[(b"SHEX", b"mesh_ps")]);
    let mut mesh_stream = Vec::new();
    push_u32(&mut mesh_stream, 0);
    push_u32(&mut mesh_stream, 0);
    mesh_stream.extend_from_slice(&rs_proxy_ptr.to_le_bytes());
    push_stream_shader(&mut mesh_stream, 24, &task_stage_bc);
    push_stream_shader(&mut mesh_stream, 25, &mesh_stage_bc);
    push_stream_shader(&mut mesh_stream, 2, &mesh_frag_bc);
    push_u32(&mut mesh_stream, 15);
    push_u32(&mut mesh_stream, 28);
    for _ in 1..8 {
        push_u32(&mut mesh_stream, 0);
    }
    push_u32(&mut mesh_stream, 1);
    let mesh_desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: expect_u64(mesh_stream.len()),
        stream_ptr: ptr_u64(mesh_stream.as_ptr()),
    };
    let mut out_slot = 0u64;
    create_com_obj(
        module,
        dev,
        47,
        &[ptr_u64(&raw const mesh_desc), 0, ptr_u64(&raw mut out_slot)],
    )
}

pub(crate) fn setup_telemetry_fixture() -> TelemetryFixture {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let consumer = Arc::new(RecordingTelemetryConsumer::new());
    module.attach_telemetry_consumer(Arc::clone(&consumer) as Arc<dyn ShaderTelemetryConsumer>);
    let dev = open_pso_device(&module);
    let rs = create_test_root_sig(&module, dev);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let mut out_slot = 0u64;

    let unused_vert_bc = make_dummy_dxbc(&[(b"SHEX", b"unused_boot_vs")]);
    let gfx_vert_bc = make_dummy_dxbc(&[(b"SHEX", b"active_gfx_vs")]);
    let gfx_frag_bc = make_dummy_dxbc(&[(b"SHEX", b"active_gfx_ps")]);
    let dispatch_cs_bc = make_dummy_dxbc(&[(b"SHEX", b"dispatch_cs")]);

    let unused_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&unused_vert_bc),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let unused_pso = create_com_obj(
        &module,
        dev,
        10,
        &[
            ptr_u64(&raw const unused_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );

    let active_desc = D3D12GraphicsPipelineStateDescRaw {
        root_signature_ptr: ptr_u64(&raw const rs_proxy),
        vs: bytecode_ref(&gfx_vert_bc),
        ps: bytecode_ref(&gfx_frag_bc),
        primitive_topology_type: 3,
        num_render_targets: 1,
        rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 45,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let active_pso = create_com_obj(
        &module,
        dev,
        10,
        &[
            ptr_u64(&raw const active_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );

    let comp_desc = D3D12ComputePipelineStateDescRaw {
        root_signature_ptr: ptr_u64(&raw const rs_proxy),
        cs: bytecode_ref(&dispatch_cs_bc),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let comp_pso = create_com_obj(
        &module,
        dev,
        11,
        &[ptr_u64(&raw const comp_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let mesh_pso = create_mesh_stream_pso(&module, dev, ptr_u64(&raw const rs_proxy));

    let (rtv_heap, rtv_h) = create_view_heap_and_format(&module, dev, 2, 20, 28);
    let (dsv_heap, dsv_h) = create_view_heap_and_format(&module, dev, 3, 21, 45);
    TelemetryFixture {
        module,
        consumer,
        dev,
        rs,
        unused_pso,
        active_pso,
        comp_pso,
        mesh_pso,
        rtv_heap,
        dsv_heap,
        rtv_h,
        dsv_h,
    }
}

fn record_gfx_and_compute_list(fx: &TelemetryFixture, cmd: CreatedComObject) {
    let active_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.active_pso.handle);
    let comp_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.comp_pso.handle);
    let vb = D3D12VertexBufferView {
        buffer_location: 0,
        size_in_bytes: 128,
        stride_in_bytes: 32,
    };
    let ib = D3D12IndexBufferView {
        buffer_location: 0,
        size_in_bytes: 64,
        format: 42,
    };
    let rtv_h = fx.rtv_h;
    let dsv_h = fx.dsv_h;
    for (slot, args) in [
        (25u16, vec![ptr_u64(&raw const active_proxy)]),
        (20, vec![4]),
        (48, vec![0, 1, ptr_u64(&raw const vb)]),
        (47, vec![ptr_u64(&raw const ib)]),
        (
            50,
            vec![1, ptr_u64(&raw const rtv_h), 0, ptr_u64(&raw const dsv_h)],
        ),
        (13, vec![3, 1, 0, 0, 0]),
        (13, vec![3, 1, 0, 0, 0]),
        (12, vec![3, 1, 0, 0]),
        (25, vec![ptr_u64(&raw const comp_proxy)]),
        (14, vec![1, 1, 1]),
        (9, Vec::new()),
    ] {
        assert_eq!(
            fx.module
                .invoke_com(cmd.iface_id, cmd.handle, slot, &args)
                .return_value,
            HRESULT_S_OK
        );
    }
}

fn assert_execution_ordered_events(fx: &TelemetryFixture, events: &[ShaderTouchEvent]) {
    assert_eq!(events.len(), 4);
    assert_eq!(
        events[0].draw_sequence,
        DrawSequence {
            submit_ordinal: 0,
            list_index: 0,
            draw_ordinal: 0,
        }
    );
    assert_eq!(
        events[0].variant_key,
        DrawVariantKey {
            primitive_topology: PrimitiveTopology::TriangleList,
            vertex_strides: vec![32],
            index_format: PixelFormat::R32Uint,
            bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
            bound_dsv_format: PixelFormat::D24UnormS8Uint,
        }
    );
    assert_eq!(
        events[0].stages,
        PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT
    );
    assert_eq!(
        events[1].draw_sequence,
        DrawSequence {
            submit_ordinal: 0,
            list_index: 0,
            draw_ordinal: 2,
        }
    );
    assert_eq!(events[1].variant_key.index_format, PixelFormat::Unknown);
    assert_eq!(
        events[2].draw_sequence,
        DrawSequence {
            submit_ordinal: 0,
            list_index: 0,
            draw_ordinal: 3,
        }
    );
    assert_eq!(events[2].variant_key, DrawVariantKey::default());
    assert_eq!(events[2].stages, PipelineStageMask::COMPUTE);
    assert_eq!(
        events[3].draw_sequence,
        DrawSequence {
            submit_ordinal: 0,
            list_index: 1,
            draw_ordinal: 0,
        }
    );
    assert_eq!(
        events[3].stages,
        PipelineStageMask::TASK | PipelineStageMask::MESH | PipelineStageMask::FRAGMENT
    );
    assert_eq!(
        events[3]
            .stage_digests
            .iter()
            .map(|(s, _)| *s)
            .collect::<Vec<_>>(),
        vec![ShaderStage::Task, ShaderStage::Mesh, ShaderStage::Fragment]
    );
    assert_eq!(
        events[3].variant_key.bound_rtv_formats,
        vec![PixelFormat::Rgba8Unorm]
    );
    assert_eq!(
        events[3].variant_key.bound_dsv_format,
        PixelFormat::D24UnormS8Uint
    );

    let tables = match fx.module.inner.lock_tables() {
        Ok(g) => g,
        Err(err) => panic!("tables poisoned: {err}"),
    };
    let Some(unused_pso) = tables.pipeline_states.get(&fx.unused_pso.handle) else {
        panic!("missing unused pso");
    };
    let unused_digest = unused_pso.descriptor.pipeline_digest;
    drop(tables);
    assert!(events.iter().all(|e| e.pipeline_digest != unused_digest));
    let telemetry = match fx.module.inner.lock_telemetry() {
        Ok(g) => g,
        Err(err) => panic!("telemetry poisoned: {err}"),
    };
    let gfx_key = (events[0].pipeline_digest, events[0].variant_key.clone());
    assert_eq!(telemetry.seen.get(&gfx_key).map(|s| s.touch_count), Some(2));
}

fn record_mesh_list(fx: &TelemetryFixture, cmd: CreatedComObject) {
    let mesh_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.mesh_pso.handle);
    let (rtv_h, dsv_h) = (fx.rtv_h, fx.dsv_h);
    for (slot, args) in [
        (
            50u16,
            vec![1, ptr_u64(&raw const rtv_h), 0, ptr_u64(&raw const dsv_h)],
        ),
        (25, vec![ptr_u64(&raw const mesh_proxy)]),
        (83, vec![1, 1, 1]),
        (9, Vec::new()),
    ] {
        assert_eq!(
            fx.module
                .invoke_com(cmd.iface_id, cmd.handle, slot, &args)
                .return_value,
            HRESULT_S_OK
        );
    }
}

#[test]
fn lazy_pso_recording_emits_draw_time_telemetry_in_execution_order() {
    let fx = setup_telemetry_fixture();
    assert_eq!(fx.consumer.snapshot().len(), 0);

    let mut out_slot = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &fx.module,
        fx.dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(&fx.module, fx.dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let unused_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.unused_pso.handle);

    let cmd0 = create_com_obj(
        &fx.module,
        fx.dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const unused_proxy),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    let cmd1 = create_com_obj(
        &fx.module,
        fx.dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            0,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    record_gfx_and_compute_list(&fx, cmd0);
    record_mesh_list(&fx, cmd1);
    assert_eq!(fx.consumer.snapshot().len(), 0);

    let cmd0_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd0.handle);
    let cmd1_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd1.handle);
    let lists = [
        ptr_u64(&raw const cmd0_proxy),
        ptr_u64(&raw const cmd1_proxy),
    ];
    assert_eq!(
        fx.module
            .invoke_com(
                queue.iface_id,
                queue.handle,
                10,
                &[2, ptr_u64(lists.as_ptr())],
            )
            .return_value,
        HRESULT_S_OK
    );

    let events = fx.consumer.snapshot();
    assert_execution_ordered_events(&fx, &events);

    assert_eq!(
        fx.module
            .invoke_com(
                queue.iface_id,
                queue.handle,
                10,
                &[1, ptr_u64(lists.as_ptr())],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(fx.consumer.snapshot().len(), 4);
    let telemetry = match fx.module.inner.lock_telemetry() {
        Ok(g) => g,
        Err(err) => panic!("telemetry poisoned: {err}"),
    };
    let gfx_key = (events[0].pipeline_digest, events[0].variant_key.clone());
    assert_eq!(telemetry.seen.get(&gfx_key).map(|s| s.touch_count), Some(4));
    drop(telemetry);

    for obj in [
        cmd1,
        cmd0,
        alloc,
        queue,
        fx.dsv_heap,
        fx.rtv_heap,
        fx.mesh_pso,
        fx.comp_pso,
        fx.active_pso,
        fx.unused_pso,
        fx.rs,
        fx.dev,
    ] {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}
