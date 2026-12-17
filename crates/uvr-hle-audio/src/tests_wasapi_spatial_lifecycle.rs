// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::ComDispatcher;

use crate::error::{HRESULT_E_POINTER, HRESULT_S_OK};
use crate::tests::ptr_u64;
use crate::tests_wasapi::{activate_spatial_stream, build_activation_propvariant};
use crate::tests_wasapi_harness::{create_default_device, new_test_wasapi, write_f32_to_guest};
use crate::wasapi::WasapiModule;
use crate::wasapi_constants::{SPTLAUDCLNT_E_OUT_OF_ORDER, SPTLAUDCLNT_E_RESOURCES_INVALIDATED};
use crate::wasapi_guids::{IID_ISPATIALAUDIOCLIENT, IID_ISPATIALAUDIOOBJECTRENDERSTREAM};
use crate::wasapi_spatial_abi::{
    AudioObjectType, SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE, STATIC_MASK_STEREO,
};

fn assert_null_spatial_format_rejected(wasapi: &WasapiModule, dev: u64) {
    let iid_spatial = IID_ISPATIALAUDIOCLIENT;
    let mut sp_out: u64 = 0;
    let Some(sp_client) = wasapi
        .invoke_com(
            ComInterfaceId::MMDevice.as_u32(),
            dev,
            3,
            &[
                ptr_u64(&raw const iid_spatial),
                0,
                0,
                ptr_u64(&raw mut sp_out),
            ],
        )
        .created_object
    else {
        panic!("expected ISpatialAudioClient");
    };
    let mut null_fmt_params = [0u8; SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE];
    null_fmt_params[8..12].copy_from_slice(&STATIC_MASK_STEREO.to_le_bytes());
    let pv_null = build_activation_propvariant(&null_fmt_params);
    let iid_stream = IID_ISPATIALAUDIOOBJECTRENDERSTREAM;
    let mut stream_out: u64 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                sp_client.iface_id,
                sp_client.handle,
                10,
                &[
                    ptr_u64(pv_null.as_ptr()),
                    ptr_u64(&raw const iid_stream),
                    ptr_u64(&raw mut stream_out)
                ],
            )
            .return_value,
        HRESULT_E_POINTER
    );
}

fn assert_object_rejects_outside_update_window(
    wasapi: &WasapiModule,
    obj_iface: u32,
    obj_handle: u64,
) {
    let (mut buf_ptr, mut buf_len) = (0u64, 0u32);
    assert_eq!(
        wasapi
            .invoke_com(
                obj_iface,
                obj_handle,
                3,
                &[ptr_u64(&raw mut buf_ptr), ptr_u64(&raw mut buf_len)]
            )
            .return_value,
        SPTLAUDCLNT_E_OUT_OF_ORDER
    );
    assert_eq!(
        wasapi
            .invoke_com(obj_iface, obj_handle, 4, &[0])
            .return_value,
        SPTLAUDCLNT_E_OUT_OF_ORDER
    );
    assert_eq!(
        wasapi
            .invoke_com(obj_iface, obj_handle, 7, &[0, 0, 0])
            .return_value,
        SPTLAUDCLNT_E_OUT_OF_ORDER
    );
    assert_eq!(
        wasapi
            .invoke_com(obj_iface, obj_handle, 8, &[u64::from(1.0f32.to_bits())])
            .return_value,
        SPTLAUDCLNT_E_OUT_OF_ORDER
    );
}

#[test]
fn spatial_stream_update_window_voice_ids_alias_and_invalidation() {
    let (wasapi, recorder, _host) = new_test_wasapi();
    let (_cf, _enumerator, dev) = create_default_device(&wasapi);
    assert_null_spatial_format_rejected(&wasapi, dev);

    let (_client_h, _fmt_h, stream_h) = activate_spatial_stream(&wasapi, dev);
    let stream_iface = ComInterfaceId::SpatialAudioObjectRenderStream.as_u32();
    let iid_stream = IID_ISPATIALAUDIOOBJECTRENDERSTREAM;

    let mut alias_out: u64 = 0;
    let Some(alias_obj) = wasapi
        .invoke_com(
            stream_iface,
            stream_h,
            4,
            &[ptr_u64(&raw const iid_stream), ptr_u64(&raw mut alias_out)],
        )
        .created_object
    else {
        panic!("expected distinct GetService proxy handle");
    };
    assert_ne!(alias_obj.handle, stream_h);
    wasapi.release_com(alias_obj.iface_id, alias_obj.handle);

    let mut obj_out: u64 = 0;
    let Some(static_obj) = wasapi
        .invoke_com(
            stream_iface,
            stream_h,
            10,
            &[
                u64::from(AudioObjectType::FrontLeft.as_u32()),
                ptr_u64(&raw mut obj_out),
            ],
        )
        .created_object
    else {
        panic!("expected static spatial object activated before Start()");
    };
    assert_object_rejects_outside_update_window(&wasapi, static_obj.iface_id, static_obj.handle);
    let (mut buf_ptr, mut buf_len) = (0u64, 0u32);
    let (mut avail, mut qframes) = (0u32, 0u32);
    assert_eq!(
        wasapi
            .invoke_com(
                stream_iface,
                stream_h,
                8,
                &[ptr_u64(&raw mut avail), ptr_u64(&raw mut qframes)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        wasapi
            .invoke_com(
                static_obj.iface_id,
                static_obj.handle,
                3,
                &[ptr_u64(&raw mut buf_ptr), ptr_u64(&raw mut buf_len)]
            )
            .return_value,
        HRESULT_S_OK
    );
    let samples = vec![0.3f32; usize::try_from(qframes).unwrap_or(0)];
    write_f32_to_guest(buf_ptr, &samples);
    assert_eq!(
        wasapi
            .invoke_com(stream_iface, stream_h, 9, &[])
            .return_value,
        HRESULT_S_OK
    );
    let spatial_subs = recorder.take_voice_buffers();
    assert_eq!(spatial_subs.len(), 1);
    assert_eq!(spatial_subs[0].0, stream_h);

    wasapi.release_com(stream_iface, stream_h);
    assert!(recorder.take_removed_voices().contains(&stream_h));
    write_f32_to_guest(buf_ptr, &samples);
    let mut is_active: u32 = 1;
    assert_eq!(
        wasapi
            .invoke_com(
                static_obj.iface_id,
                static_obj.handle,
                5,
                &[ptr_u64(&raw mut is_active)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(is_active, 0);
    assert_eq!(
        wasapi
            .invoke_com(
                static_obj.iface_id,
                static_obj.handle,
                3,
                &[ptr_u64(&raw mut buf_ptr), ptr_u64(&raw mut buf_len)]
            )
            .return_value,
        SPTLAUDCLNT_E_RESOURCES_INVALIDATED
    );
    wasapi.release_com(static_obj.iface_id, static_obj.handle);
}
