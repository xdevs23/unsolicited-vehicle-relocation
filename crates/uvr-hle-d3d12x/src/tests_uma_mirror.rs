// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex, MutexGuard};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, DescriptorResourceRef, GraphicsBackendConsumer, PipelineResolverFactoryConsumer,
    RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12ConstantBufferViewDesc,
    D3D12DescriptorHeapDesc, D3D12IndexBufferView, D3D12ResourceDesc, D3D12VertexBufferView,
    DxgiSampleDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct UmaTestHarness {
    module: D3D12XModule,
    mock: Arc<Mutex<MockGpuState>>,
    dev: CreatedComObject,
    rtv_handle: u64,
    cbv_host_handle: u64,
    cbv_shader_handle: u64,
    gfx_pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

struct RawUmaBindings {
    vertex: (BufferHandle, u64, u32),
    index: (BufferHandle, u64, bool),
    constant: (BufferHandle, u64, u64),
}

fn make_guest_buffer(bytes: &[u8]) -> GuestBuffer {
    let buf = match GuestBuffer::new_zeroed(bytes.len()) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer alloc failed: {err}"),
    };
    assert!(buf.write_at(0, bytes));
    buf
}

fn create_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    flags: u32,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type,
        num_descriptors: 4,
        flags,
        node_mask: 1,
    };
    let mut out = 0u64;
    let obj = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    );
    let cpu_start = module
        .invoke_com(obj.iface_id, obj.handle, 9, &[])
        .return_value;
    let gpu_start = module
        .invoke_com(obj.iface_id, obj.handle, 10, &[])
        .return_value;
    (obj, cpu_start, gpu_start)
}

fn setup_harness() -> UmaTestHarness {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rt = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let (rtv_heap, rtv_handle, _) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 0);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(
        &module,
        dev,
        20,
        &[ptr_u64(&raw const rt_proxy), 0, rtv_handle],
    );

    let (cbv_heap, cbv_host_handle, cbv_shader_handle) = create_heap(
        &module,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"uma_vs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let gfx_pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out)],
    );
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    let cmd = create_com_obj(
        &module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const gfx_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let owned = vec![cmd, alloc, queue, gfx_pso, cbv_heap, rtv_heap, rt, dev];
    UmaTestHarness {
        module,
        mock,
        dev,
        rtv_handle,
        cbv_host_handle,
        cbv_shader_handle,
        gfx_pso,
        queue,
        alloc,
        cmd,
        owned,
    }
}

fn bind_rtv_and_topology(h: &UmaTestHarness) {
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_handle), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
}

fn execute_cmd(h: &UmaTestHarness) {
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
}

fn reset_cmd(h: &UmaTestHarness) {
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, h.alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, h.gfx_pso.handle);
    ok_slot(
        &h.module,
        h.cmd,
        10,
        &[ptr_u64(&raw const alloc_p), ptr_u64(&raw const gfx_p)],
    );
}

fn find_raw_uma_bindings(ops: &[RecordedGpuOp]) -> RawUmaBindings {
    let mut vertex = None;
    let mut index = None;
    let mut constant = None;
    for op in ops {
        match op {
            RecordedGpuOp::BindVertexBuffers {
                first_binding: 0,
                buffers,
            } => {
                if let Some(first) = buffers.first() {
                    vertex = Some((first.buffer, first.offset, first.stride));
                }
            }
            RecordedGpuOp::BindIndexBuffer(bind) => {
                index = Some((bind.buffer, bind.offset, bind.index_32bit));
            }
            RecordedGpuOp::BindDescriptors(desc) => {
                for w in &desc.writes {
                    if w.set == 0
                        && w.binding == 0
                        && let DescriptorResourceRef::Buffer {
                            buffer,
                            offset,
                            range,
                        } = w.resource
                    {
                        constant = Some((buffer, offset, range));
                    }
                }
            }
            _ => {}
        }
    }
    let Some(vertex_hit) = vertex else {
        panic!("missing BindVertexBuffers op");
    };
    let Some(index_hit) = index else {
        panic!("missing BindIndexBuffer op");
    };
    let Some(const_hit) = constant else {
        panic!("missing BindDescriptors CBV write");
    };
    RawUmaBindings {
        vertex: vertex_hit,
        index: index_hit,
        constant: const_hit,
    }
}

fn lock_mock(mock: &Arc<Mutex<MockGpuState>>) -> MutexGuard<'_, MockGpuState> {
    match mock.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    }
}

fn create_placed_uma_buffer(h: &UmaTestHarness, guest_mem: &GuestBuffer) -> CreatedComObject {
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: u64::try_from(guest_mem.len()).unwrap_or(0),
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
    let mut out = 0u64;
    let placed = create_com_obj(
        &h.module,
        h.dev,
        133,
        &[
            guest_mem.addr(),
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let Ok(tables) = h.module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(res) = tables.resources.get(&placed.handle) else {
        panic!("missing placed resource");
    };
    assert_eq!(res.map_count, 0);
    assert!(res.cpu_backing.is_none());
    assert!(res.gpu_buffer.is_none());
    placed
}

fn placed_gpu_buffer(h: &UmaTestHarness, res_handle: u64) -> BufferHandle {
    let Ok(tables) = h.module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(buf) = tables.resources.get(&res_handle).and_then(|r| r.gpu_buffer) else {
        panic!("missing placed GPU buffer");
    };
    buf
}

fn assert_initial_raw_uma_submission(
    mock: &Arc<Mutex<MockGpuState>>,
    vertex_bytes: &[u8],
    index_bytes: &[u8],
    const_bytes: &[u8],
) {
    let guard = lock_mock(mock);
    assert_eq!(guard.created_buffers, 1);
    assert_eq!(guard.destroyed_buffers, 0);
    assert_eq!(guard.uploads.len(), 1);
    let (staging_buf, upload_off, ref blob) = guard.uploads[0];
    assert_eq!(upload_off, 0);

    let bindings = find_raw_uma_bindings(&guard.submitted_ops);
    assert_eq!(bindings.vertex.0, staging_buf);
    assert_eq!(bindings.index.0, staging_buf);
    assert_eq!(bindings.constant.0, staging_buf);
    assert_eq!(bindings.vertex.2, 16);
    assert!(!bindings.index.2);
    assert_eq!(bindings.constant.2, 64);
    assert_eq!(bindings.vertex.1 % 16, 0);
    assert_eq!(bindings.index.1 % 16, 0);
    assert_eq!(bindings.constant.1 % 256, 0);

    let Ok(v_start) = usize::try_from(bindings.vertex.1) else {
        panic!("vertex offset overflow");
    };
    let Ok(i_start) = usize::try_from(bindings.index.1) else {
        panic!("index offset overflow");
    };
    let Ok(c_start) = usize::try_from(bindings.constant.1) else {
        panic!("constant offset overflow");
    };
    assert_eq!(&blob[v_start..v_start + vertex_bytes.len()], vertex_bytes);
    assert_eq!(&blob[i_start..i_start + index_bytes.len()], index_bytes);
    assert_eq!(&blob[c_start..c_start + const_bytes.len()], const_bytes);
}

#[test]
fn placed_uma_buffer_flushes_live_bytes_on_execute_without_map() {
    let h = setup_harness();
    let initial_bytes: Vec<u8> = (0u8..64).collect();
    let guest_mem = make_guest_buffer(&initial_bytes);
    let placed = create_placed_uma_buffer(&h, &guest_mem);

    let vbv = D3D12VertexBufferView {
        buffer_location: guest_mem.addr(),
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };
    bind_rtv_and_topology(&h);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    execute_cmd(&h);
    let placed_gpu_buf = placed_gpu_buffer(&h, placed.handle);

    let updated_bytes: Vec<u8> = (100u8..164).collect();
    assert!(guest_mem.write_at(0, &updated_bytes));
    execute_cmd(&h);

    let guard = lock_mock(&h.mock);
    assert_eq!(guard.created_buffers, 1);
    assert_eq!(guard.uploads.len(), 2);
    assert_eq!(guard.uploads[0], (placed_gpu_buf, 0, initial_bytes));
    assert_eq!(guard.uploads[1], (placed_gpu_buf, 0, updated_bytes));
    drop(guard);

    h.module.release_com(placed.iface_id, placed.handle);
    for obj in h.owned {
        h.module.release_com(obj.iface_id, obj.handle);
    }
    assert_eq!(lock_mock(&h.mock).destroyed_buffers, 1);
}

#[test]
fn placed_uma_root_view_at_offset_flushes_only_scoped_window() {
    let h = setup_harness();
    let total_size = 256 * 1024;
    let offset = 80 * 1024usize;
    let expected_len = 64 * 1024usize;
    let mut backing = vec![0xAAu8; total_size];
    for (idx, byte) in backing[offset..offset + expected_len]
        .iter_mut()
        .enumerate()
    {
        *byte = u8::try_from(idx % 251).unwrap_or(0);
    }
    let expected_slice = backing[offset..offset + expected_len].to_vec();
    let guest_mem = make_guest_buffer(&backing);
    let placed = create_placed_uma_buffer(&h, &guest_mem);

    let offset_u64 = u64::try_from(offset).unwrap_or(0);
    bind_rtv_and_topology(&h);
    ok_slot(&h.module, h.cmd, 42, &[0, guest_mem.addr() + offset_u64]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    execute_cmd(&h);
    let placed_gpu_buf = placed_gpu_buffer(&h, placed.handle);

    let guard = lock_mock(&h.mock);
    assert_eq!(guard.uploads.len(), 1);
    assert_eq!(guard.uploads[0].0, placed_gpu_buf);
    assert_eq!(guard.uploads[0].1, offset_u64);
    assert_eq!(guard.uploads[0].2.len(), expected_len);
    assert_eq!(guard.uploads[0].2, expected_slice);
    drop(guard);

    h.module.release_com(placed.iface_id, placed.handle);
    for obj in h.owned {
        h.module.release_com(obj.iface_id, obj.handle);
    }
    assert_eq!(lock_mock(&h.mock).destroyed_buffers, 1);
}

#[test]
fn raw_uma_vb_ib_cbv_pack_upload_bind_grow_and_destroy_on_device_release() {
    let h = setup_harness();
    let vertex_bytes: Vec<u8> = (0u8..48).map(|i| i.wrapping_add(0x10)).collect();
    let index_bytes: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let const_bytes: Vec<u8> = (0u8..64).map(|i| i.wrapping_add(0x80)).collect();

    let vertex_buf = make_guest_buffer(&vertex_bytes);
    let index_buf = make_guest_buffer(&index_bytes);
    let const_buf = make_guest_buffer(&const_bytes);

    let cbv_desc = D3D12ConstantBufferViewDesc {
        buffer_location: const_buf.addr(),
        size_in_bytes: 64,
        pad0: 0,
    };
    ok_slot(
        &h.module,
        h.dev,
        17,
        &[ptr_u64(&raw const cbv_desc), h.cbv_host_handle],
    );

    let vbv = D3D12VertexBufferView {
        buffer_location: vertex_buf.addr(),
        size_in_bytes: 48,
        stride_in_bytes: 16,
    };
    let ibv = D3D12IndexBufferView {
        buffer_location: index_buf.addr(),
        size_in_bytes: 12,
        format: 57,
    };
    bind_rtv_and_topology(&h);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 47, &[ptr_u64(&raw const ibv)]);
    ok_slot(&h.module, h.cmd, 36, &[0, h.cbv_shader_handle]);
    ok_slot(&h.module, h.cmd, 13, &[6, 1, 0, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    execute_cmd(&h);
    assert_initial_raw_uma_submission(&h.mock, &vertex_bytes, &index_bytes, &const_bytes);
    lock_mock(&h.mock).completed_point = 1;
    execute_cmd(&h);
    {
        let g = lock_mock(&h.mock);
        assert_eq!(
            (g.created_buffers, g.destroyed_buffers, g.uploads.len()),
            (1, 0, 2)
        );
    }
    let big_vertex_bytes = vec![0x5Au8; 2048];
    let big_vertex_buf = make_guest_buffer(&big_vertex_bytes);
    let big_vbv = D3D12VertexBufferView {
        buffer_location: big_vertex_buf.addr(),
        size_in_bytes: 2048,
        stride_in_bytes: 32,
    };
    reset_cmd(&h);
    bind_rtv_and_topology(&h);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const big_vbv)]);
    ok_slot(&h.module, h.cmd, 12, &[64, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    lock_mock(&h.mock).completed_point = 2;
    execute_cmd(&h);
    {
        let g = lock_mock(&h.mock);
        assert_eq!(
            (g.created_buffers, g.destroyed_buffers, g.uploads.len()),
            (2, 1, 3)
        );
        assert_eq!(g.uploads[2].2, big_vertex_bytes);
    }
    for obj in h.owned {
        h.module.release_com(obj.iface_id, obj.handle);
    }
    let g = lock_mock(&h.mock);
    assert_eq!((g.created_buffers, g.destroyed_buffers), (2, 2));
}
