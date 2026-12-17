// SPDX-License-Identifier: MIT

use std::f32::consts::TAU;
use std::num::NonZeroU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::read_utf16_nul;
use uvr_runtime_core::{ApiModule, ComDispatcher, SymbolKey};

use crate::error::HRESULT_S_OK;
use crate::tests::ptr_u64;
use crate::tests_wasapi_harness::{
    DUP_HANDLE_OFFSET, RecordingBackend, create_default_device, invoke_com_alloc, invoke_start,
    new_test_wasapi, write_f32_to_guest,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::{
    PKEY_AUDIO_ENDPOINT_FORM_FACTOR, PKEY_DEVICE_FRIENDLY_NAME, PROPVARIANT_WIRE_SIZE,
    PropVariantType,
};
use crate::wasapi_constants::{
    DEVICE_STATE_ACTIVE, ENDPOINT_FORM_FACTOR_SPEAKERS, HRESULT_S_FALSE, MMDEVAPI_DLL_NAME,
    SPTLAUDCLNT_E_OUT_OF_ORDER, WASAPI_FRIENDLY_NAME, WASAPI_OUTPUT_QUANTUM_FRAMES,
};
use crate::wasapi_guids::{IID_ISPATIALAUDIOCLIENT, IID_ISPATIALAUDIOOBJECTRENDERSTREAM};
use crate::wasapi_spatial_abi::{
    AudioObjectType, SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE, STATIC_MASK_STEREO,
};

pub(crate) fn build_activation_propvariant(
    params_buf: &[u8; SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE],
) -> [u8; PROPVARIANT_WIRE_SIZE] {
    let mut pv = [0u8; PROPVARIANT_WIRE_SIZE];
    pv[0..2].copy_from_slice(&PropVariantType::Blob.as_u16().to_le_bytes());
    let size_u32 = match u32::try_from(SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE) {
        Ok(v) => v,
        Err(err) => panic!("params size overflow: {err}"),
    };
    pv[8..12].copy_from_slice(&size_u32.to_le_bytes());
    pv[16..24].copy_from_slice(&ptr_u64(params_buf.as_ptr()).to_le_bytes());
    pv
}

fn verify_device_properties(wasapi: &WasapiModule, dev: u64) {
    let dev_id = ComInterfaceId::MMDevice.as_u32();
    let mut state: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(dev_id, dev, 6, &[ptr_u64(&raw mut state)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(state, DEVICE_STATE_ACTIVE);

    let mut store_out: u64 = 0;
    let store_res = wasapi.invoke_com(dev_id, dev, 4, &[0, ptr_u64(&raw mut store_out)]);
    assert_eq!(store_res.return_value, HRESULT_S_OK);
    let Some(store_obj) = store_res.created_object else {
        panic!("expected property store");
    };
    let name_key = PKEY_DEVICE_FRIENDLY_NAME.to_le_bytes();
    let mut name_pv = [0u8; PROPVARIANT_WIRE_SIZE];
    let (name_res, name_buf) = invoke_com_alloc(
        wasapi,
        store_obj.iface_id,
        store_obj.handle,
        5,
        &[ptr_u64(name_key.as_ptr()), ptr_u64(name_pv.as_mut_ptr())],
    );
    assert_eq!(name_res.return_value, HRESULT_S_OK);
    let Some(name_owned) = name_buf else {
        panic!("expected CoTaskMemAlloc buffer for VT_LPWSTR friendly name");
    };
    assert_eq!(
        u16::from_le_bytes([name_pv[0], name_pv[1]]),
        PropVariantType::Lpwstr.as_u16()
    );
    let name_ptr = u64::from_le_bytes([
        name_pv[8],
        name_pv[9],
        name_pv[10],
        name_pv[11],
        name_pv[12],
        name_pv[13],
        name_pv[14],
        name_pv[15],
    ]);
    assert_eq!(name_ptr, name_owned.addr());
    // SAFETY: `name_ptr` points to the caller-owned `CoTaskMemAlloc` UTF-16LE buffer.
    let friendly = match unsafe { read_utf16_nul(name_ptr) } {
        Ok(text) => text,
        Err(err) => panic!("failed reading friendly name: {err}"),
    };
    assert_eq!(friendly, WASAPI_FRIENDLY_NAME);
    drop(name_owned);

    let ff_key = PKEY_AUDIO_ENDPOINT_FORM_FACTOR.to_le_bytes();
    let mut ff_pv = [0u8; PROPVARIANT_WIRE_SIZE];
    assert_eq!(
        wasapi
            .invoke_com(
                store_obj.iface_id,
                store_obj.handle,
                5,
                &[ptr_u64(ff_key.as_ptr()), ptr_u64(ff_pv.as_mut_ptr())],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        u16::from_le_bytes([ff_pv[0], ff_pv[1]]),
        PropVariantType::Ui4.as_u16()
    );
    assert_eq!(
        u32::from_le_bytes([ff_pv[8], ff_pv[9], ff_pv[10], ff_pv[11]]),
        ENDPOINT_FORM_FACTOR_SPEAKERS
    );
    wasapi.release_com(store_obj.iface_id, store_obj.handle);
}

fn assert_static_z_axis_orientation(wasapi: &WasapiModule, client_iface: u32, client_handle: u64) {
    let (mut fx, mut fy, mut fz) = (0.0f32, 0.0f32, 0.0f32);
    assert_eq!(
        wasapi
            .invoke_com(
                client_iface,
                client_handle,
                3,
                &[
                    u64::from(AudioObjectType::FrontCenter.as_u32()),
                    ptr_u64(&raw mut fx),
                    ptr_u64(&raw mut fy),
                    ptr_u64(&raw mut fz),
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert!(fz < 0.0);
    let (mut bx, mut by, mut bz) = (0.0f32, 0.0f32, 0.0f32);
    assert_eq!(
        wasapi
            .invoke_com(
                client_iface,
                client_handle,
                3,
                &[
                    u64::from(AudioObjectType::BackCenter.as_u32()),
                    ptr_u64(&raw mut bx),
                    ptr_u64(&raw mut by),
                    ptr_u64(&raw mut bz),
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert!(bz > 0.0);
}

fn query_spatial_format(
    wasapi: &WasapiModule,
    client_iface: u32,
    client_handle: u64,
) -> (u64, u64) {
    assert_static_z_axis_orientation(wasapi, client_iface, client_handle);

    let mut static_mask: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                client_iface,
                client_handle,
                4,
                &[ptr_u64(&raw mut static_mask)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(static_mask, STATIC_MASK_STEREO);

    let mut fmt_enum_out: u64 = 0;
    let fmt_enum_res = wasapi.invoke_com(
        client_iface,
        client_handle,
        6,
        &[ptr_u64(&raw mut fmt_enum_out)],
    );
    assert_eq!(fmt_enum_res.return_value, HRESULT_S_OK);
    let Some(fmt_enum) = fmt_enum_res.created_object else {
        panic!("expected IAudioFormatEnumerator");
    };
    let mut fmt_count: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                fmt_enum.iface_id,
                fmt_enum.handle,
                3,
                &[ptr_u64(&raw mut fmt_count)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(fmt_count, 1);

    let mut fmt_ptr: u64 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                fmt_enum.iface_id,
                fmt_enum.handle,
                4,
                &[0, ptr_u64(&raw mut fmt_ptr)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_ne!(fmt_ptr, 0);
    assert_eq!(
        wasapi
            .invoke_com(client_iface, client_handle, 8, &[fmt_ptr])
            .return_value,
        HRESULT_S_OK
    );
    let mut max_frames: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                client_iface,
                client_handle,
                7,
                &[fmt_ptr, ptr_u64(&raw mut max_frames)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(max_frames, WASAPI_OUTPUT_QUANTUM_FRAMES);
    (fmt_enum.handle, fmt_ptr)
}

pub(crate) fn activate_spatial_stream(wasapi: &WasapiModule, dev: u64) -> (u64, u64, u64) {
    let iid_spatial = IID_ISPATIALAUDIOCLIENT;
    let mut spatial_out: u64 = 0;
    let client_res = wasapi.invoke_com(
        ComInterfaceId::MMDevice.as_u32(),
        dev,
        3,
        &[
            ptr_u64(&raw const iid_spatial),
            0,
            0,
            ptr_u64(&raw mut spatial_out),
        ],
    );
    assert_eq!(client_res.return_value, HRESULT_S_OK);
    let Some(client_obj) = client_res.created_object else {
        panic!("expected ISpatialAudioClient");
    };
    let (fmt_enum_handle, fmt_ptr) =
        query_spatial_format(wasapi, client_obj.iface_id, client_obj.handle);

    let mut params_raw = [0u8; SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE];
    params_raw[0..8].copy_from_slice(&fmt_ptr.to_le_bytes());
    params_raw[8..12].copy_from_slice(&STATIC_MASK_STEREO.to_le_bytes());
    params_raw[12..16].copy_from_slice(&0u32.to_le_bytes());
    params_raw[16..20].copy_from_slice(&4u32.to_le_bytes());
    params_raw[24..32].copy_from_slice(&0x1234u64.to_le_bytes());
    let pv_blob = build_activation_propvariant(&params_raw);
    let iid_stream = IID_ISPATIALAUDIOOBJECTRENDERSTREAM;
    let mut stream_out: u64 = 0;
    let stream_res = wasapi.invoke_com(
        client_obj.iface_id,
        client_obj.handle,
        10,
        &[
            ptr_u64(pv_blob.as_ptr()),
            ptr_u64(&raw const iid_stream),
            ptr_u64(&raw mut stream_out),
        ],
    );
    assert_eq!(stream_res.return_value, HRESULT_S_OK);
    let Some(stream_obj) = stream_res.created_object else {
        panic!("expected ISpatialAudioObjectRenderStream");
    };
    (client_obj.handle, fmt_enum_handle, stream_obj.handle)
}

fn activate_and_fill_object(
    wasapi: &WasapiModule,
    stream_handle: u64,
    obj_type: AudioObjectType,
    samples: &[f32],
    pos_and_vol: Option<((f32, f32, f32), f32)>,
) -> u64 {
    let stream_iface = ComInterfaceId::SpatialAudioObjectRenderStream.as_u32();
    let mut obj_out: u64 = 0;
    let obj_res = wasapi.invoke_com(
        stream_iface,
        stream_handle,
        10,
        &[u64::from(obj_type.as_u32()), ptr_u64(&raw mut obj_out)],
    );
    assert_eq!(obj_res.return_value, HRESULT_S_OK);
    let Some(obj) = obj_res.created_object else {
        panic!("expected ISpatialAudioObject");
    };
    if let Some(((x, y, z), vol)) = pos_and_vol {
        assert_eq!(
            wasapi
                .invoke_com(obj.iface_id, obj.handle, 8, &[u64::from(vol.to_bits())])
                .return_value,
            HRESULT_S_OK
        );
        assert_eq!(
            wasapi
                .invoke_com(
                    obj.iface_id,
                    obj.handle,
                    7,
                    &[
                        u64::from(x.to_bits()),
                        u64::from(y.to_bits()),
                        u64::from(z.to_bits()),
                    ],
                )
                .return_value,
            HRESULT_S_OK
        );
    }
    let mut buf_ptr: u64 = 0;
    let mut buf_len: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                obj.iface_id,
                obj.handle,
                3,
                &[ptr_u64(&raw mut buf_ptr), ptr_u64(&raw mut buf_len)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(buf_len, WASAPI_OUTPUT_QUANTUM_FRAMES * 4);
    write_f32_to_guest(buf_ptr, samples);
    obj.handle
}

fn verify_mixed_quantum(recorder: &RecordingBackend, left_sine: &[f32]) {
    let submitted = recorder.take_buffers();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].frames, WASAPI_OUTPUT_QUANTUM_FRAMES);
    assert_eq!(submitted[0].format.sample_rate_hz, 48_000);
    assert_eq!(submitted[0].format.channels, 2);
    assert_eq!(submitted[0].format.bits_per_sample, 32);
    let out_samples: Vec<f32> = submitted[0]
        .samples
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(out_samples.len(), left_sine.len() * 2);
    for (idx, &left_val) in left_sine.iter().enumerate() {
        assert!((out_samples[idx * 2] - (left_val + 0.1)).abs() < 1.0e-4);
        assert!((out_samples[idx * 2 + 1] - (-0.4)).abs() < 1.0e-4);
    }
}

fn build_test_left_sine(frame_count: usize) -> Vec<f32> {
    (0..frame_count)
        .map(|i| 0.25 * (f32::from(u16::try_from(i).unwrap_or(0)) * TAU * 440.0 / 48_000.0).sin())
        .collect()
}

#[test]
fn spatial_audio_full_chain_mixes_stereo_and_paces_events() {
    let (wasapi, recorder, host) = new_test_wasapi();
    assert_eq!(wasapi.dll_name(), MMDEVAPI_DLL_NAME);
    assert_eq!(
        wasapi
            .invoke(&SymbolKey::Name(String::from("DllCanUnloadNow")), &[])
            .return_value,
        HRESULT_S_FALSE
    );

    let (cf, enumerator, dev) = create_default_device(&wasapi);
    verify_device_properties(&wasapi, dev);
    let (spatial_client, fmt_enum, stream_handle) = activate_spatial_stream(&wasapi, dev);
    let stream_iface = ComInterfaceId::SpatialAudioObjectRenderStream.as_u32();

    assert_eq!(
        invoke_start(&wasapi, stream_iface, stream_handle, 5),
        (HRESULT_S_OK, true)
    );
    let Some(dup_ev) = NonZeroU64::new(0x1234 + DUP_HANDLE_OFFSET) else {
        panic!("invalid test handle");
    };
    assert!(host.wait_for_signals(dup_ev, 3) >= 3);

    let (mut avail_dyn, mut q_frames) = (0u32, 0u32);
    assert_eq!(
        wasapi
            .invoke_com(
                stream_iface,
                stream_handle,
                8,
                &[ptr_u64(&raw mut avail_dyn), ptr_u64(&raw mut q_frames)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!((avail_dyn, q_frames), (4, WASAPI_OUTPUT_QUANTUM_FRAMES));

    let frame_count = usize::try_from(WASAPI_OUTPUT_QUANTUM_FRAMES).unwrap_or(0);
    let left_sine = build_test_left_sine(frame_count);
    let left_h = activate_and_fill_object(
        &wasapi,
        stream_handle,
        AudioObjectType::FrontLeft,
        &left_sine,
        None,
    );
    let right_h = activate_and_fill_object(
        &wasapi,
        stream_handle,
        AudioObjectType::FrontRight,
        &vec![-0.4f32; frame_count],
        None,
    );
    let dyn_h = activate_and_fill_object(
        &wasapi,
        stream_handle,
        AudioObjectType::Dynamic,
        &vec![0.2f32; frame_count],
        Some(((-1.0, 0.0, 0.0), 0.5)),
    );
    assert_eq!(
        wasapi
            .invoke_com(stream_iface, stream_handle, 9, &[])
            .return_value,
        HRESULT_S_OK
    );
    verify_mixed_quantum(&recorder, &left_sine);
    assert_eq!(
        wasapi
            .invoke_com(stream_iface, stream_handle, 9, &[])
            .return_value,
        SPTLAUDCLNT_E_OUT_OF_ORDER
    );
    assert_eq!(
        wasapi
            .invoke_com(stream_iface, stream_handle, 6, &[])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        wasapi
            .invoke_com(stream_iface, stream_handle, 7, &[])
            .return_value,
        HRESULT_S_OK
    );
    wasapi.shutdown();
    assert!(host.closed_handles().contains(&dup_ev));
    release_all_spatial_handles(
        &wasapi,
        &[
            (ComInterfaceId::SpatialAudioObject.as_u32(), dyn_h),
            (ComInterfaceId::SpatialAudioObject.as_u32(), right_h),
            (ComInterfaceId::SpatialAudioObject.as_u32(), left_h),
            (stream_iface, stream_handle),
            (ComInterfaceId::SpatialAudioClient.as_u32(), spatial_client),
            (ComInterfaceId::AudioFormatEnumerator.as_u32(), fmt_enum),
            (ComInterfaceId::MMDevice.as_u32(), dev),
            (ComInterfaceId::MMDeviceEnumerator.as_u32(), enumerator),
            (ComInterfaceId::WasapiClassFactory.as_u32(), cf),
        ],
    );
}

fn release_all_spatial_handles(wasapi: &WasapiModule, pairs: &[(u32, u64)]) {
    for &(iface, h) in pairs {
        wasapi.release_com(iface, h);
    }
}
