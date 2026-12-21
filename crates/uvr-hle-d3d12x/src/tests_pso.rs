// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BlendFactor, BlendOp, CompareOp, ContentDigest, CullMode, DepthStencilFlags, FillMode, LogicOp,
    PipelineKind, RasterizerFlags, StencilOp,
};
use uvr_runtime_core::{ApiModule, CreatedComObject, SymbolKey};

use crate::D3D12XModule;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{
    D3D12DepthStencilDescRaw, D3D12GraphicsPipelineStateDescRaw, D3D12InputElementDescRaw,
    D3D12InputLayoutDescRaw, D3D12PipelineStateStreamDescRaw, D3D12ShaderBytecodeRaw,
    D3D12StreamOutputDescRaw, D3D12ViewInstancingDescRaw,
};
use crate::pso_record::scan_shader_container_fourccs;
use crate::rootsig::{
    RootParameterKind, RootParameterModel, RootSignatureModel, RootSignatureVersion,
};
use crate::tests::direct::DirectTables;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

pub(crate) fn expect_u32(value: usize) -> u32 {
    match u32::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("usize {value} exceeds u32: {err}"),
    }
}

pub(crate) fn expect_u64(value: usize) -> u64 {
    match u64::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("usize {value} exceeds u64: {err}"),
    }
}

pub(crate) fn open_pso_device(module: &D3D12XModule) -> CreatedComObject {
    let params = [1u32, 0, 0, 0];
    let iid_dev = IID_ID3D12DEVICE;
    let mut out_slot = 0u64;
    let res = module.invoke(
        &SymbolKey::Name(String::from("D3D12XboxCreateDevice")),
        &[
            0,
            ptr_u64(params.as_ptr()),
            ptr_u64(&raw const iid_dev),
            ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(dev) = res.created_object else {
        panic!("expected device");
    };
    dev
}

pub(crate) fn make_dummy_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_len = 32 + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_len;
    for (_, body) in chunks {
        offsets.push(cursor);
        cursor += 8 + body.len();
    }
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&expect_u32(cursor).to_le_bytes());
    out.extend_from_slice(&expect_u32(chunks.len()).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&expect_u32(off).to_le_bytes());
    }
    for (fourcc, body) in chunks {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&expect_u32(body.len()).to_le_bytes());
        out.extend_from_slice(body);
    }
    out
}

pub(crate) fn create_test_root_sig(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> CreatedComObject {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::Constants {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
            },
        }],
        static_samplers: Vec::new(),
        flags: 1,
    };
    let Ok(blob) = model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let mut out_slot = 0u64;
    create_com_obj(
        module,
        dev,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            expect_u64(blob.len()),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    )
}

pub(crate) fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn push_stream_shader(buf: &mut Vec<u8>, tag: u32, bytes: &[u8]) {
    push_u32(buf, tag);
    push_u32(buf, 0);
    buf.extend_from_slice(&ptr_u64(bytes.as_ptr()).to_le_bytes());
    buf.extend_from_slice(&expect_u64(bytes.len()).to_le_bytes());
}

pub(crate) fn push_stream_bytes(buf: &mut Vec<u8>, tag: u32, pad4: bool, payload: &[u8]) {
    push_u32(buf, tag);
    if pad4 {
        push_u32(buf, 0);
    }
    buf.extend_from_slice(payload);
    while !buf.len().is_multiple_of(8) {
        buf.push(0);
    }
}

pub(crate) fn raw_as_bytes<T: Copy>(val: &T) -> Vec<u8> {
    let len = size_of::<T>();
    let mut out = vec![0u8; len];
    // SAFETY: `val` is a live `#[repr(C)]` `Copy` POD struct whose `len` bytes are initialized.
    unsafe {
        std::ptr::copy_nonoverlapping((&raw const *val).cast::<u8>(), out.as_mut_ptr(), len);
    }
    out
}

pub(crate) fn bytecode_ref(bytes: &[u8]) -> D3D12ShaderBytecodeRaw {
    D3D12ShaderBytecodeRaw {
        bytecode_ptr: ptr_u64(bytes.as_ptr()),
        bytecode_len: expect_u64(bytes.len()),
    }
}

pub(crate) fn create_direct_root_sig(
    dt: &mut DirectTables,
    dev: CreatedComObject,
) -> CreatedComObject {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_0,
        parameters: Vec::new(),
        static_samplers: Vec::new(),
        flags: 0,
    };
    let Ok(bytes) = model.serialize_dxbc() else {
        panic!("root sig serialize failed");
    };
    let mut out_slot = 0u64;
    dt.create_com_obj(
        dev,
        16,
        &[
            0,
            ptr_u64(bytes.as_ptr()),
            expect_u64(bytes.len()),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    )
}

pub(crate) fn pso_digest(dt: &DirectTables, handle: u64) -> ContentDigest {
    let Some(pso) = dt.tables.pipeline_states.get(&handle) else {
        panic!("missing pso handle 0x{handle:x}");
    };
    pso.descriptor.pipeline_digest
}

fn invoke_stream_create(dt: &mut DirectTables, dev: CreatedComObject, stream: &[u8]) -> u64 {
    let desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: expect_u64(stream.len()),
        stream_ptr: ptr_u64(stream.as_ptr()),
    };
    let mut out_slot = 0u64;
    dt.invoke_com(
        dev.iface_id,
        dev.handle,
        47,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out_slot)],
    )
    .return_value
}

fn assert_invalid_graphics_descs(
    dt: &mut DirectTables,
    dev: CreatedComObject,
    rs2_proxy_ptr: u64,
    vs_bytes: &[u8],
) {
    let empty_sem = b"\0";
    let bad_elem = D3D12InputElementDescRaw {
        semantic_name_ptr: ptr_u64(empty_sem.as_ptr()),
        ..D3D12InputElementDescRaw::default()
    };
    let bad_descs = [
        D3D12GraphicsPipelineStateDescRaw {
            vs: D3D12ShaderBytecodeRaw {
                bytecode_ptr: 0,
                bytecode_len: 16,
            },
            ..D3D12GraphicsPipelineStateDescRaw::default()
        },
        D3D12GraphicsPipelineStateDescRaw {
            num_render_targets: 9,
            ..D3D12GraphicsPipelineStateDescRaw::default()
        },
        D3D12GraphicsPipelineStateDescRaw {
            vs: bytecode_ref(vs_bytes),
            depth_stencil_state: D3D12DepthStencilDescRaw {
                depth_write_mask: 2,
                ..D3D12DepthStencilDescRaw::default()
            },
            ..D3D12GraphicsPipelineStateDescRaw::default()
        },
        D3D12GraphicsPipelineStateDescRaw {
            root_signature_ptr: rs2_proxy_ptr,
            vs: bytecode_ref(vs_bytes),
            ..D3D12GraphicsPipelineStateDescRaw::default()
        },
        D3D12GraphicsPipelineStateDescRaw {
            vs: bytecode_ref(vs_bytes),
            input_layout: D3D12InputLayoutDescRaw {
                input_element_descs_ptr: ptr_u64(&raw const bad_elem),
                num_elements: 1,
                pad0: 0,
            },
            ..D3D12GraphicsPipelineStateDescRaw::default()
        },
        D3D12GraphicsPipelineStateDescRaw {
            vs: bytecode_ref(vs_bytes),
            stream_output: D3D12StreamOutputDescRaw {
                so_declaration_ptr: 0,
                num_entries: 1,
                ..D3D12StreamOutputDescRaw::default()
            },
            ..D3D12GraphicsPipelineStateDescRaw::default()
        },
    ];
    let mut out_slot = 0u64;
    for desc in &bad_descs {
        assert_eq!(
            dt.invoke_com(
                dev.iface_id,
                dev.handle,
                10,
                &[ptr_u64(desc), 0, ptr_u64(&raw mut out_slot)],
            )
            .return_value,
            HRESULT_E_INVALIDARG
        );
    }
}

#[test]
fn pso_stream_validation_rejects_invalid_and_applies_d3d12_defaults() {
    clear_com_vtables();
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None);
    let dev2 = dt.create_device(None, None);
    let rs2 = create_direct_root_sig(&mut dt, dev2);
    let rs2_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs2.handle);
    let mut out_slot = 0u64;

    let vs_bytes = make_dummy_dxbc(&[(b"SHEX", b"vs0")]);
    let ps_bytes = make_dummy_dxbc(&[(b"SHEX", b"ps0")]);
    let cs_bytes = make_dummy_dxbc(&[(b"SHEX", b"cs0")]);
    let as_bytes = make_dummy_dxbc(&[(b"SHEX", b"as0")]);
    let mesh_bytes = make_dummy_dxbc(&[(b"MSHN", b"mesh0")]);
    assert_invalid_graphics_descs(&mut dt, dev, ptr_u64(&raw const rs2_proxy), &vs_bytes);

    let mut invalid_streams: Vec<Vec<u8>> = Vec::new();
    let mut dup_stream = Vec::new();
    for val in [20u32, 0, 20, 1] {
        push_u32(&mut dup_stream, val);
    }
    invalid_streams.push(dup_stream);
    for bad_tag in [23u32, 26u32, 0x100u32] {
        let mut s = Vec::new();
        push_u32(&mut s, bad_tag);
        push_u32(&mut s, 0);
        invalid_streams.push(s);
    }
    let mut as_only = Vec::new();
    push_stream_shader(&mut as_only, 24, &as_bytes);
    invalid_streams.push(as_only);
    let mut ps_only = Vec::new();
    push_stream_shader(&mut ps_only, 2, &ps_bytes);
    invalid_streams.push(ps_only);
    let mut flags_only = Vec::new();
    push_u32(&mut flags_only, 20);
    push_u32(&mut flags_only, 0);
    invalid_streams.push(flags_only);
    let mut cs_and_vs = Vec::new();
    push_stream_shader(&mut cs_and_vs, 6, &cs_bytes);
    push_stream_shader(&mut cs_and_vs, 1, &vs_bytes);
    invalid_streams.push(cs_and_vs);
    let mut bad_vi = Vec::new();
    push_stream_shader(&mut bad_vi, 1, &vs_bytes);
    let vi_null = D3D12ViewInstancingDescRaw {
        view_instance_count: 2,
        pad0: 0,
        view_instance_locations_ptr: 0,
        flags: 0,
        pad1: 0,
    };
    push_stream_bytes(&mut bad_vi, 22, true, &raw_as_bytes(&vi_null));
    invalid_streams.push(bad_vi);
    for s in &invalid_streams {
        assert_eq!(invoke_stream_create(&mut dt, dev, s), HRESULT_E_INVALIDARG);
    }

    let mut default_stream = Vec::new();
    push_stream_shader(&mut default_stream, 25, &mesh_bytes);
    let default_desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: expect_u64(default_stream.len()),
        stream_ptr: ptr_u64(default_stream.as_ptr()),
    };
    let stream_pso = dt.create_com_obj(
        dev,
        47,
        &[
            ptr_u64(&raw const default_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    assert_stream_pso_defaults(&dt, stream_pso.handle);

    let mut malformed_dxbc = make_dummy_dxbc(&[(b"SHEX", b"ok")]);
    malformed_dxbc[32..36].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    assert_eq!(scan_shader_container_fourccs(&malformed_dxbc), None);

    for obj in [stream_pso, rs2, dev2, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}

fn assert_stream_pso_defaults(dt: &DirectTables, pso_handle: u64) {
    let Some(pso) = dt.tables.pipeline_states.get(&pso_handle) else {
        panic!("missing stream pso");
    };
    assert_eq!(pso.descriptor.kind, PipelineKind::Mesh);
    assert_eq!(pso.descriptor.sample_mask, u32::MAX);
    assert_eq!(pso.descriptor.sample_count, 1);
    assert!(!pso.descriptor.blend.alpha_to_coverage_enable);
    assert!(!pso.descriptor.blend.independent_blend_enable);
    for rt in &pso.descriptor.blend.render_targets {
        assert!(!rt.blend_enable && !rt.logic_op_enable);
        assert_eq!(
            (rt.src_blend, rt.dst_blend, rt.blend_op),
            (BlendFactor::One, BlendFactor::Zero, BlendOp::Add)
        );
        assert_eq!(
            (rt.src_blend_alpha, rt.dst_blend_alpha, rt.blend_op_alpha),
            (BlendFactor::One, BlendFactor::Zero, BlendOp::Add)
        );
        assert_eq!((rt.logic_op, rt.write_mask), (LogicOp::Noop, 0x0F));
    }
    assert_eq!(pso.descriptor.rasterizer.fill_mode, FillMode::Solid);
    assert_eq!(pso.descriptor.rasterizer.cull_mode, CullMode::Back);
    assert_eq!(
        pso.descriptor.rasterizer.flags,
        RasterizerFlags::DEPTH_CLIP_ENABLE
    );
    assert_eq!(
        pso.descriptor.depth_stencil.flags,
        DepthStencilFlags::DEPTH_ENABLE | DepthStencilFlags::DEPTH_WRITE_ALL
    );
    assert_eq!(pso.descriptor.depth_stencil.depth_func, CompareOp::Less);
    assert_eq!(pso.descriptor.depth_stencil.stencil_read_mask, 0xFF);
    assert_eq!(pso.descriptor.depth_stencil.stencil_write_mask, 0xFF);
    for face in [
        pso.descriptor.depth_stencil.front_face,
        pso.descriptor.depth_stencil.back_face,
    ] {
        assert_eq!(
            (face.fail_op, face.depth_fail_op, face.pass_op, face.func),
            (
                StencilOp::Keep,
                StencilOp::Keep,
                StencilOp::Keep,
                CompareOp::Always
            )
        );
    }
}
