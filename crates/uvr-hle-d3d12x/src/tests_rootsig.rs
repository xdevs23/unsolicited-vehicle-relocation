// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use uvr_gfx_core::D3D12_MAX_ROOT_COST;
use uvr_runtime_core::{ApiModule, ApiStatus, ComDispatcher, CreatedComObject, SymbolKey};

use crate::D3D12XModule;
use crate::abi::{
    D3D_ROOT_SIGNATURE_VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
    D3D12DescriptorRange1Raw, D3D12DescriptorRangeRaw, D3D12HeapDesc, D3D12HeapProperties,
    D3D12MipRegion, D3D12ResourceBarrierRaw, D3D12ResourceDesc, D3D12ResourceDesc1,
    D3D12RootParameterRaw, D3D12RootSignatureDescRaw, D3D12StaticSamplerDescRaw,
    D3D12VersionedRootSignatureDescRaw,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK, RootSigErrorKind};
use crate::guids::{
    IID_ID3D12DEVICE, IID_ID3D12ROOT_SIGNATURE_DESERIALIZER,
    IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
};
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};
use crate::rootsig_arena::build_guest_desc_arena;
use crate::rootsig_dxbc::compute_dxbc_digest;
use crate::tests::{create_device_with_iid, ptr_u64};

#[test]
fn d3d12_abi_structs_match_msvc_x64_sizes_and_offsets() {
    assert_eq!(size_of::<D3D12HeapProperties>(), 20);
    assert_eq!(size_of::<D3D12HeapDesc>(), 48);
    assert_eq!(offset_of!(D3D12HeapDesc, alignment), 32);
    assert_eq!(offset_of!(D3D12HeapDesc, flags), 40);

    assert_eq!(size_of::<D3D12ResourceDesc>(), 56);
    assert_eq!(size_of::<D3D12MipRegion>(), 12);
    assert_eq!(size_of::<D3D12ResourceDesc1>(), 64);
    assert_eq!(
        offset_of!(D3D12ResourceDesc1, sampler_feedback_mip_region),
        52
    );
    assert_eq!(offset_of!(D3D12ResourceDesc, alignment), 8);
    assert_eq!(offset_of!(D3D12ResourceDesc, width), 16);
    assert_eq!(offset_of!(D3D12ResourceDesc, height), 24);
    assert_eq!(offset_of!(D3D12ResourceDesc, format), 32);
    assert_eq!(offset_of!(D3D12ResourceDesc, layout), 44);
    assert_eq!(offset_of!(D3D12ResourceDesc, flags), 48);

    assert_eq!(size_of::<D3D12ResourceBarrierRaw>(), 32);
    assert_eq!(size_of::<D3D12RootParameterRaw>(), 32);
    assert_eq!(offset_of!(D3D12RootParameterRaw, data0), 8);
    assert_eq!(offset_of!(D3D12RootParameterRaw, shader_visibility), 24);
    assert_eq!(size_of::<D3D12DescriptorRangeRaw>(), 20);
    assert_eq!(size_of::<D3D12DescriptorRange1Raw>(), 24);
    assert_eq!(size_of::<D3D12StaticSamplerDescRaw>(), 52);
    assert_eq!(size_of::<D3D12RootSignatureDescRaw>(), 40);
    assert_eq!(size_of::<D3D12VersionedRootSignatureDescRaw>(), 48);
}

fn sample_sampler() -> D3D12StaticSamplerDescRaw {
    D3D12StaticSamplerDescRaw {
        filter: 0x15,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 16.0f32.to_bits(),
        shader_register: 0,
        register_space: 2,
        shader_visibility: 5,
    }
}

fn sample_v11_model() -> RootSignatureModel {
    RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![
                    DescriptorRangeModel {
                        range_type: 0,
                        num_descriptors: 4,
                        base_shader_register: 0,
                        register_space: 0,
                        flags: 0x2,
                        offset_in_descriptors_from_table_start: u32::MAX,
                    },
                    DescriptorRangeModel {
                        range_type: 1,
                        num_descriptors: 2,
                        base_shader_register: 0,
                        register_space: 1,
                        flags: 0x4,
                        offset_in_descriptors_from_table_start: 4,
                    },
                ]),
            },
            RootParameterModel {
                shader_visibility: 1,
                kind: RootParameterKind::Constants {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 8,
                },
            },
            RootParameterModel {
                shader_visibility: 5,
                kind: RootParameterKind::Cbv {
                    shader_register: 1,
                    register_space: 0,
                    flags: 0x4,
                },
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::Srv {
                    shader_register: 2,
                    register_space: 1,
                    flags: 0x2,
                },
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::Uav {
                    shader_register: 3,
                    register_space: 2,
                    flags: 0x1,
                },
            },
        ],
        static_samplers: vec![sample_sampler()],
        flags: 0x1,
    }
}

#[test]
fn rootsig_dxbc_round_trips_v10_v11_and_extracts_from_multipart_container() {
    let v11 = sample_v11_model();
    let dxbc_v11 = match v11.serialize_dxbc() {
        Ok(b) => b,
        Err(err) => panic!("v1.1 serialize failed: {err}"),
    };
    assert_eq!(&dxbc_v11[0..4], b"DXBC");
    let v11_digest = match compute_dxbc_digest(&dxbc_v11[20..]) {
        Ok(d) => d,
        Err(err) => panic!("v11 digest failed: {err}"),
    };
    assert_eq!(&dxbc_v11[4..20], &v11_digest);
    assert_eq!(
        RootSignatureModel::deserialize_dxbc(&dxbc_v11),
        Ok(v11.clone())
    );

    let mut corrupt = dxbc_v11.clone();
    corrupt[4] ^= 0xFF;
    assert_eq!(
        RootSignatureModel::deserialize_dxbc(&corrupt),
        Err(RootSigErrorKind::InvalidChecksum)
    );

    let v10 = v11.convert_version(RootSignatureVersion::V1_0);
    let dxbc_v10 = match v10.serialize_dxbc() {
        Ok(b) => b,
        Err(err) => panic!("v1.0 serialize failed: {err}"),
    };
    assert_eq!(
        RootSignatureModel::deserialize_dxbc(&dxbc_v10),
        Ok(v10.clone())
    );

    let rts0_payload = &dxbc_v10[44..];
    let dummy_chunk = b"SHDR\x04\x00\x00\x00\xDE\xAD\xBE\xEF";
    let off0 = 32u32 + 8;
    let off1 = off0 + u32::try_from(dummy_chunk.len()).unwrap_or(0);
    let total = off1 + 8 + u32::try_from(rts0_payload.len()).unwrap_or(0);
    let mut multipart = Vec::new();
    multipart.extend_from_slice(b"DXBC");
    multipart.extend_from_slice(&[0u8; 16]);
    multipart.extend_from_slice(&1u32.to_le_bytes());
    multipart.extend_from_slice(&total.to_le_bytes());
    multipart.extend_from_slice(&2u32.to_le_bytes());
    multipart.extend_from_slice(&off0.to_le_bytes());
    multipart.extend_from_slice(&off1.to_le_bytes());
    multipart.extend_from_slice(dummy_chunk);
    multipart.extend_from_slice(b"RTS0");
    multipart.extend_from_slice(&(u32::try_from(rts0_payload.len()).unwrap_or(0)).to_le_bytes());
    multipart.extend_from_slice(rts0_payload);
    let digest = match compute_dxbc_digest(&multipart[20..]) {
        Ok(d) => d,
        Err(err) => panic!("multipart digest failed: {err}"),
    };
    multipart[4..20].copy_from_slice(&digest);

    assert_eq!(RootSignatureModel::deserialize_dxbc(&multipart), Ok(v10));

    assert_eq!(
        RootSignatureModel::deserialize_dxbc(b"NOT_DXBC"),
        Err(RootSigErrorKind::InvalidContainer)
    );
    let arena = match build_guest_desc_arena(&v11, true, 0x1000_0000) {
        Ok(a) => a,
        Err(err) => panic!("arena build failed: {err}"),
    };
    assert!(arena.len() >= 48 + 5 * 32 + 52);
    let ver = u32::from_le_bytes([arena[0], arena[1], arena[2], arena[3]]);
    assert_eq!(ver, 2);
}

fn serialize_sample_blob(module: &D3D12XModule) -> (CreatedComObject, u64, u64) {
    let root_param = D3D12RootParameterRaw {
        parameter_type: 1,
        pad0: 0,
        data0: 0,
        data1: 4,
        shader_visibility: 0,
        pad1: 0,
    };
    let desc = D3D12VersionedRootSignatureDescRaw {
        version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        pad0: 0,
        desc: D3D12RootSignatureDescRaw {
            num_parameters: 1,
            pad0: 0,
            parameters_ptr: ptr_u64(&raw const root_param),
            num_static_samplers: 0,
            pad1: 0,
            static_samplers_ptr: 0,
            flags: 0x1,
            pad2: 0,
        },
    };
    let mut out_blob = 0u64;
    let mut err_blob = 0xDEADu64;
    let ser = module.invoke(
        &SymbolKey::Name(String::from("D3D12SerializeVersionedRootSignature")),
        &[
            ptr_u64(&raw const desc),
            ptr_u64(&raw mut out_blob),
            ptr_u64(&raw mut err_blob),
        ],
    );
    assert_eq!(ser.return_value, HRESULT_S_OK);
    assert_eq!(err_blob, 0);
    let Some(blob_obj) = ser.created_object else {
        panic!("expected blob object");
    };
    let ptr_res = module.invoke_com(blob_obj.iface_id, blob_obj.handle, 3, &[]);
    let len_res = module.invoke_com(blob_obj.iface_id, blob_obj.handle, 4, &[]);
    assert_ne!(ptr_res.return_value, 0);
    assert!(len_res.return_value >= 44);
    (blob_obj, ptr_res.return_value, len_res.return_value)
}

#[test]
fn d3d12_exports_serialize_deserialize_and_validate_riid() {
    let module = D3D12XModule::new();
    let cfg_word = 0x1234u32;
    let cfg_res = module.invoke(
        &SymbolKey::Name(String::from("D3D12ConfigureVirtualMemoryX")),
        &[ptr_u64(&raw const cfg_word)],
    );
    assert_eq!(cfg_res.status, ApiStatus::Ok);
    assert_eq!(cfg_res.return_value, HRESULT_S_OK);

    let (blob_obj, blob_ptr, blob_len) = serialize_sample_blob(&module);
    let iid_d10 = IID_ID3D12ROOT_SIGNATURE_DESERIALIZER;
    let iid_d11 = IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER;
    let iid_dev = IID_ID3D12DEVICE;
    let mut out_deser = 0u64;

    let d10 = module.invoke(
        &SymbolKey::Name(String::from("D3D12CreateRootSignatureDeserializer")),
        &[
            blob_ptr,
            blob_len,
            ptr_u64(&raw const iid_d10),
            ptr_u64(&raw mut out_deser),
        ],
    );
    assert_eq!(d10.return_value, HRESULT_S_OK);
    let Some(d10_obj) = d10.created_object else {
        panic!("expected v1.0 deserializer");
    };
    assert_ne!(
        module
            .invoke_com(d10_obj.iface_id, d10_obj.handle, 3, &[])
            .return_value,
        0
    );

    let d11 = module.invoke(
        &SymbolKey::Name(String::from("D3D12CreateRootSignatureDeserializer")),
        &[
            blob_ptr,
            blob_len,
            ptr_u64(&raw const iid_d11),
            ptr_u64(&raw mut out_deser),
        ],
    );
    assert_eq!(d11.return_value, HRESULT_S_OK);
    let Some(d11_obj) = d11.created_object else {
        panic!("expected versioned deserializer");
    };
    let mut converted_ptr = 0u64;
    let conv = module.invoke_com(
        d11_obj.iface_id,
        d11_obj.handle,
        3,
        &[
            u64::from(D3D_ROOT_SIGNATURE_VERSION_1_0),
            ptr_u64(&raw mut converted_ptr),
        ],
    );
    assert_eq!(conv.return_value, HRESULT_S_OK);
    assert_ne!(converted_ptr, 0);

    let bad_iid = module.invoke(
        &SymbolKey::Name(String::from("D3D12CreateRootSignatureDeserializer")),
        &[
            blob_ptr,
            blob_len,
            ptr_u64(&raw const iid_dev),
            ptr_u64(&raw mut out_deser),
        ],
    );
    assert_eq!(bad_iid.return_value, HRESULT_E_NOINTERFACE);

    let bad_desc = D3D12VersionedRootSignatureDescRaw {
        version: 99,
        ..D3D12VersionedRootSignatureDescRaw::default()
    };
    let mut out_blob = 0u64;
    let mut err_blob = 0u64;
    let bad_ser = module.invoke(
        &SymbolKey::Name(String::from("D3D12SerializeVersionedRootSignature")),
        &[
            ptr_u64(&raw const bad_desc),
            ptr_u64(&raw mut out_blob),
            ptr_u64(&raw mut err_blob),
        ],
    );
    assert_eq!(bad_ser.return_value, HRESULT_E_INVALIDARG);
    assert!(bad_ser.created_object.is_some());

    module.release_com(d10_obj.iface_id, d10_obj.handle);
    module.release_com(d11_obj.iface_id, d11_obj.handle);
    module.release_com(blob_obj.iface_id, blob_obj.handle);
}

#[test]
fn dxbc_digest_matches_spec_for_short_and_long_tails_and_upgrades_v10_flags() {
    let short_body = b"0123456789ABCDEF";
    let expected_short: [u8; 16] = [
        0x3A, 0x53, 0x0F, 0x6E, 0xE9, 0x99, 0x54, 0x2C, 0xBE, 0xD0, 0xB9, 0xDD, 0x83, 0x78, 0x57,
        0x53,
    ];
    assert_eq!(compute_dxbc_digest(short_body), Ok(expected_short));

    let long_body = [0x5Au8; 60];
    let expected_long: [u8; 16] = [
        0x96, 0xA1, 0x4F, 0x23, 0xEB, 0x24, 0xA0, 0x53, 0x7F, 0x5A, 0x5C, 0xBE, 0x20, 0x60, 0x91,
        0xAE,
    ];
    assert_eq!(compute_dxbc_digest(&long_body), Ok(expected_long));

    let v10 = RootSignatureModel {
        version: RootSignatureVersion::V1_0,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![
                    DescriptorRangeModel {
                        range_type: 0,
                        num_descriptors: 2,
                        base_shader_register: 0,
                        register_space: 0,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 0,
                    },
                    DescriptorRangeModel {
                        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                        num_descriptors: 1,
                        base_shader_register: 0,
                        register_space: 0,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 2,
                    },
                ]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::Cbv {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let upgraded = v10.convert_version(RootSignatureVersion::V1_1);
    assert_eq!(upgraded.version, RootSignatureVersion::V1_1);
    let RootParameterKind::DescriptorTable(ranges) = &upgraded.parameters[0].kind else {
        panic!("expected descriptor table");
    };
    assert_eq!(
        ranges[0].flags,
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
    );
    assert_eq!(
        ranges[1].flags,
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
    );
    let RootParameterKind::Cbv { flags, .. } = upgraded.parameters[1].kind else {
        panic!("expected cbv");
    };
    assert_eq!(flags, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE);
}

#[test]
fn rejects_root_signature_with_more_than_64_parameters() {
    let make_model = |count: usize| RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: (0..count)
            .map(|idx| RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::Cbv {
                    shader_register: u32::try_from(idx).unwrap_or(0),
                    register_space: 0,
                    flags: 0,
                },
            })
            .collect(),
        static_samplers: Vec::new(),
        flags: 0,
    };

    let max_params = usize::try_from(D3D12_MAX_ROOT_COST).unwrap_or(64);
    assert!(make_model(max_params).to_root_argument_layout().is_ok());

    let oversized = make_model(max_params + 1);
    assert_eq!(
        oversized.to_root_argument_layout(),
        Err(RootSigErrorKind::TooManyParameters {
            count: max_params + 1,
            max: D3D12_MAX_ROOT_COST,
        })
    );

    let Ok(blob) = oversized.serialize_dxbc() else {
        panic!("65-parameter DXBC serialization failed");
    };
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut rs_out = 0u64;
    let create = module.invoke_com(
        dev.iface_id,
        dev.handle,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            u64::try_from(blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut rs_out),
        ],
    );
    assert_eq!(create.return_value, HRESULT_E_INVALIDARG);
    assert!(create.created_object.is_none());
    module.release_com(dev.iface_id, dev.handle);
}
