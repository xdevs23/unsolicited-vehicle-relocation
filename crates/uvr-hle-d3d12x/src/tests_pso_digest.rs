// SPDX-License-Identifier: MIT

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_runtime_core::ComDispatcher;

use crate::D3D12XModule;
use crate::abi::DxgiSampleDesc;
use crate::pso_abi::{
    D3D12BlendDescRaw, D3D12CachedPipelineStateRaw, D3D12DepthStencilDescRaw,
    D3D12GraphicsPipelineStateDescRaw, D3D12InputElementDescRaw, D3D12InputLayoutDescRaw,
    D3D12PipelineStateStreamDescRaw, D3D12RasterizerDescRaw, D3D12SoDeclarationEntryRaw,
    D3D12StreamOutputDescRaw, D3D12ViewInstanceLocationRaw, D3D12ViewInstancingDescRaw,
};
use crate::tests::pso_tests::{
    bytecode_ref, create_test_root_sig, expect_u64, make_dummy_dxbc, open_pso_device, pso_digest,
    push_stream_bytes, push_stream_shader, raw_as_bytes,
};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

fn make_canonical_gfx_desc(
    rs_proxy_ptr: u64,
    vert: &[u8],
    frag: &[u8],
    elem: &D3D12InputElementDescRaw,
) -> D3D12GraphicsPipelineStateDescRaw {
    let mut desc = D3D12GraphicsPipelineStateDescRaw {
        root_signature_ptr: rs_proxy_ptr,
        vs: bytecode_ref(vert),
        ps: bytecode_ref(frag),
        blend_state: D3D12BlendDescRaw::default(),
        sample_mask: u32::MAX,
        rasterizer_state: D3D12RasterizerDescRaw {
            fill_mode: 3,
            cull_mode: 3,
            depth_clip_enable: 1,
            ..D3D12RasterizerDescRaw::default()
        },
        depth_stencil_state: D3D12DepthStencilDescRaw {
            depth_enable: 1,
            depth_write_mask: 1,
            depth_func: 2,
            pad: [0x11, 0x22],
            ..D3D12DepthStencilDescRaw::default()
        },
        input_layout: D3D12InputLayoutDescRaw {
            input_element_descs_ptr: ptr_u64(elem),
            num_elements: 1,
            pad0: 0xDEAD,
        },
        primitive_topology_type: 3,
        num_render_targets: 1,
        rtv_formats: [28, 99, 0, 0, 0, 0, 0, 0],
        dsv_format: 45,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        node_mask: 0x0F,
        cached_pso: D3D12CachedPipelineStateRaw {
            cached_blob_ptr: 0x1000,
            cached_blob_size: 128,
        },
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    desc.blend_state.render_target[0].render_target_write_mask = 0x0F;
    desc.blend_state.render_target[0].pad = [0xAA, 0xBB, 0xCC];
    desc
}

fn build_equivalent_graphics_stream(
    rs_proxy_ptr: u64,
    vert: &[u8],
    frag: &[u8],
    desc: &D3D12GraphicsPipelineStateDescRaw,
) -> Vec<u8> {
    let mut stream = Vec::new();
    push_stream_bytes(&mut stream, 0, true, &rs_proxy_ptr.to_le_bytes());
    push_stream_shader(&mut stream, 2, frag);
    push_stream_shader(&mut stream, 1, vert);
    push_stream_bytes(&mut stream, 8, false, &raw_as_bytes(&desc.blend_state));
    push_stream_bytes(&mut stream, 9, false, &desc.sample_mask.to_le_bytes());
    push_stream_bytes(
        &mut stream,
        10,
        false,
        &raw_as_bytes(&desc.rasterizer_state),
    );
    push_stream_bytes(
        &mut stream,
        11,
        false,
        &raw_as_bytes(&desc.depth_stencil_state),
    );
    push_stream_bytes(&mut stream, 12, true, &raw_as_bytes(&desc.input_layout));
    push_stream_bytes(
        &mut stream,
        14,
        false,
        &desc.primitive_topology_type.to_le_bytes(),
    );
    let mut rtv_arr = [0u32; 9];
    rtv_arr[0] = 28;
    rtv_arr[8] = 1;
    push_stream_bytes(&mut stream, 15, false, &raw_as_bytes(&rtv_arr));
    push_stream_bytes(&mut stream, 16, false, &desc.dsv_format.to_le_bytes());
    push_stream_bytes(&mut stream, 17, false, &raw_as_bytes(&desc.sample_desc));
    stream
}

fn assert_stored_vs_retained(module: &D3D12XModule, pso_handle: u64, expected_vs: &[u8]) {
    let tables = match module.inner.lock_tables() {
        Ok(g) => g,
        Err(err) => panic!("tables poisoned: {err}"),
    };
    assert_eq!(tables.shader_store.entries.len(), 2);
    let Some(pso) = tables.pipeline_states.get(&pso_handle) else {
        panic!("missing pso");
    };
    let Some(&(_, vs_digest)) = pso.descriptor.stage_digests.first() else {
        panic!("missing vs stage");
    };
    let Some(stored) = tables.shader_store.entries.get(&vs_digest) else {
        panic!("missing stored vs bytecode");
    };
    assert_eq!(stored.summary.byte_len, expect_u64(expected_vs.len()));
    assert_eq!(stored.summary.part_fourccs, vec![*b"SHEX", *b"ISGN"]);
    assert_eq!(stored.bytes.as_ref(), expected_vs);
}

fn create_so_and_vi_psos(
    module: &D3D12XModule,
    dev: uvr_runtime_core::CreatedComObject,
    base_desc: &D3D12GraphicsPipelineStateDescRaw,
    base_stream: &[u8],
    semantic: &[u8],
) -> (
    uvr_runtime_core::CreatedComObject,
    uvr_runtime_core::CreatedComObject,
) {
    let mut out_slot = 0u64;
    let so_entry = D3D12SoDeclarationEntryRaw {
        semantic_name_ptr: ptr_u64(semantic.as_ptr()),
        component_count: 4,
        ..D3D12SoDeclarationEntryRaw::default()
    };
    let so_strides = [16u32];
    let mut desc_so = *base_desc;
    desc_so.stream_output = D3D12StreamOutputDescRaw {
        so_declaration_ptr: ptr_u64(&raw const so_entry),
        num_entries: 1,
        pad0: 0,
        buffer_strides_ptr: ptr_u64(so_strides.as_ptr()),
        num_strides: 1,
        rasterized_stream: 0,
    };
    let pso_so = create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const desc_so), 0, ptr_u64(&raw mut out_slot)],
    );

    let vi_locs = [D3D12ViewInstanceLocationRaw {
        viewport_array_index: 1,
        render_target_array_index: 2,
    }];
    let vi_desc = D3D12ViewInstancingDescRaw {
        view_instance_count: 1,
        pad0: 0,
        view_instance_locations_ptr: ptr_u64(vi_locs.as_ptr()),
        flags: 1,
        pad1: 0,
    };
    let mut vi_stream = base_stream.to_vec();
    push_stream_bytes(&mut vi_stream, 22, true, &raw_as_bytes(&vi_desc));
    let vi_stream_desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: expect_u64(vi_stream.len()),
        stream_ptr: ptr_u64(vi_stream.as_ptr()),
    };
    let pso_vi = create_com_obj(
        module,
        dev,
        47,
        &[
            ptr_u64(&raw const vi_stream_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    (pso_so, pso_vi)
}

#[test]
fn canonical_digest_matches_across_legacy_stream_case_and_distinguishes_so_vi() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = open_pso_device(&module);
    let rs = create_test_root_sig(&module, dev);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let mut out_slot = 0u64;

    let mut vert_a = make_dummy_dxbc(&[(b"SHEX", b"vs_body_a"), (b"ISGN", b"in_sig")]);
    let mut frag_a = make_dummy_dxbc(&[(b"SHEX", b"ps_body_a"), (b"OSGN", b"out_sig")]);
    let semantic_upper = b"POSITION\0";
    let semantic_mixed = b"pOsItIoN\0";
    let elem_upper = D3D12InputElementDescRaw {
        semantic_name_ptr: ptr_u64(semantic_upper.as_ptr()),
        format: 6,
        ..D3D12InputElementDescRaw::default()
    };
    let elem_mixed = D3D12InputElementDescRaw {
        semantic_name_ptr: ptr_u64(semantic_mixed.as_ptr()),
        format: 6,
        ..D3D12InputElementDescRaw::default()
    };
    let desc_a =
        make_canonical_gfx_desc(ptr_u64(&raw const rs_proxy), &vert_a, &frag_a, &elem_upper);
    let pso_a = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const desc_a), 0, ptr_u64(&raw mut out_slot)],
    );
    vert_a.fill(0xFF);
    frag_a.fill(0xEE);
    drop((vert_a, frag_a));

    let vert_b = make_dummy_dxbc(&[(b"SHEX", b"vs_body_a"), (b"ISGN", b"in_sig")]);
    let frag_b = make_dummy_dxbc(&[(b"SHEX", b"ps_body_a"), (b"OSGN", b"out_sig")]);
    let mut desc_b = desc_a;
    desc_b.vs = bytecode_ref(&vert_b);
    desc_b.ps = bytecode_ref(&frag_b);
    desc_b.input_layout.input_element_descs_ptr = ptr_u64(&raw const elem_mixed);
    desc_b.blend_state.render_target[0].pad = [0, 0, 0];
    desc_b.depth_stencil_state.pad = [0, 0];
    desc_b.rtv_formats[1] = 42;
    desc_b.node_mask = 1;
    desc_b.cached_pso = D3D12CachedPipelineStateRaw::default();
    let pso_b = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const desc_b), 0, ptr_u64(&raw mut out_slot)],
    );

    let eq_stream =
        build_equivalent_graphics_stream(ptr_u64(&raw const rs_proxy), &vert_b, &frag_b, &desc_b);
    let eq_stream_desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: expect_u64(eq_stream.len()),
        stream_ptr: ptr_u64(eq_stream.as_ptr()),
    };
    let pso_stream_eq = create_com_obj(
        &module,
        dev,
        47,
        &[
            ptr_u64(&raw const eq_stream_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    let (pso_so, pso_vi) = create_so_and_vi_psos(&module, dev, &desc_b, &eq_stream, semantic_upper);

    let digest_a = pso_digest(&module, pso_a.handle);
    assert_eq!(digest_a, pso_digest(&module, pso_b.handle));
    assert_eq!(digest_a, pso_digest(&module, pso_stream_eq.handle));
    assert_ne!(digest_a, pso_digest(&module, pso_so.handle));
    assert_ne!(digest_a, pso_digest(&module, pso_vi.handle));
    assert_stored_vs_retained(&module, pso_a.handle, &vert_b);

    for obj in [pso_vi, pso_so, pso_stream_eq, pso_b, pso_a, rs, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
