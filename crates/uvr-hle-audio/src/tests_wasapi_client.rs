// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{Guid, read_bytes, read_utf16_nul};
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, SymbolKey,
};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::tests::ptr_u64;
use crate::tests_wasapi_harness::{
    create_default_device, invoke_com_alloc, invoke_start, new_test_wasapi, write_f32_to_guest,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::{
    AudioClientShareMode, DataFlow, WAVE_FORMAT_PCM, WAVEFORMATEXTENSIBLE_WIRE_SIZE,
    WaveFormatWire, encode_utf16_nul, mix_stereo_48k_f32_extensible_bytes,
};
use crate::wasapi_constants::{
    DEVICE_STATE_ACTIVE, HRESULT_CLASS_E_CLASSNOTAVAILABLE, HRESULT_E_NOTFOUND, HRESULT_S_FALSE,
    WASAPI_DEVICE_ID,
};
use crate::wasapi_guids::{IID_IAUDIOCLIENT, IID_IAUDIORENDERCLIENT, IID_ICLASSFACTORY};

pub(crate) fn initialize_shared_client(wasapi: &WasapiModule, dev: u64) -> (u32, u64) {
    let iid_client = IID_IAUDIOCLIENT;
    let mut client_out: u64 = 0;
    let cl_res = wasapi.invoke_com(
        ComInterfaceId::MMDevice.as_u32(),
        dev,
        3,
        &[
            ptr_u64(&raw const iid_client),
            0,
            0,
            ptr_u64(&raw mut client_out),
        ],
    );
    assert_eq!(cl_res.return_value, HRESULT_S_OK);
    let Some(cl_obj) = cl_res.created_object else {
        panic!("expected IAudioClient");
    };
    let (cl_id, cl_h) = (cl_obj.iface_id, cl_obj.handle);

    let mut mix_fmt_ptr: u64 = 0;
    let (mix_res, mix_buf) =
        invoke_com_alloc(wasapi, cl_id, cl_h, 8, &[ptr_u64(&raw mut mix_fmt_ptr)]);
    assert_eq!(mix_res.return_value, HRESULT_S_OK);
    let Some(mix_owned) = mix_buf else {
        panic!("expected CoTaskMemAlloc buffer for GetMixFormat");
    };
    assert_eq!(mix_fmt_ptr, mix_owned.addr());

    let mut closest: u64 = 0;
    let (sup_res, sup_buf) = invoke_com_alloc(
        wasapi,
        cl_id,
        cl_h,
        7,
        &[
            u64::from(AudioClientShareMode::Shared as u32),
            mix_fmt_ptr,
            ptr_u64(&raw mut closest),
        ],
    );
    assert_eq!(sup_res.return_value, HRESULT_S_OK);
    assert!(sup_buf.is_none());
    assert_eq!(closest, 0);

    let unsupported = WaveFormatWire {
        format_tag: WAVE_FORMAT_PCM,
        channels: 2,
        samples_per_sec: 44_100,
        avg_bytes_per_sec: 176_400,
        block_align: 4,
        bits_per_sample: 16,
        cb_size: 0,
    }
    .to_le_bytes();
    let (closest_res, closest_buf) = invoke_com_alloc(
        wasapi,
        cl_id,
        cl_h,
        7,
        &[
            u64::from(AudioClientShareMode::Shared as u32),
            ptr_u64(unsupported.as_ptr()),
            ptr_u64(&raw mut closest),
        ],
    );
    assert_eq!(closest_res.return_value, HRESULT_S_FALSE);
    let Some(closest_owned) = closest_buf else {
        panic!("expected CoTaskMemAlloc buffer for closest match");
    };
    assert_eq!(closest, closest_owned.addr());
    assert_ne!(closest, mix_fmt_ptr);
    // SAFETY: `closest` points to the caller-owned 40-byte `WAVEFORMATEXTENSIBLE` test buffer.
    let closest_bytes = match unsafe { read_bytes::<WAVEFORMATEXTENSIBLE_WIRE_SIZE>(closest) } {
        Ok(b) => b,
        Err(err) => panic!("failed to read closest match bytes: {err}"),
    };
    assert_eq!(closest_bytes, mix_stereo_48k_f32_extensible_bytes());

    assert_eq!(
        wasapi
            .invoke_com(
                cl_id,
                cl_h,
                3,
                &[
                    u64::from(AudioClientShareMode::Shared as u32),
                    0,
                    200_000,
                    0,
                    mix_fmt_ptr,
                    0,
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    drop(closest_owned);
    drop(mix_owned);
    (cl_id, cl_h)
}

#[test]
fn audio_client_shared_mode_renders_stereo_f32_to_backend() {
    let (wasapi, recorder, host) = new_test_wasapi();
    assert_eq!(host.signal_count(), 0);
    let (cf, enumerator, dev) = create_default_device(&wasapi);
    let dev_id = ComInterfaceId::MMDevice.as_u32();

    let mut id_ptr: u64 = 0;
    let (id_res, id_buf) = invoke_com_alloc(&wasapi, dev_id, dev, 5, &[ptr_u64(&raw mut id_ptr)]);
    assert_eq!(id_res.return_value, HRESULT_S_OK);
    let Some(id_owned) = id_buf else {
        panic!("expected CoTaskMemAlloc buffer for IMMDevice::GetId");
    };
    assert_eq!(id_ptr, id_owned.addr());
    // SAFETY: `id_ptr` points to the caller-owned UTF-16LE NUL-terminated buffer.
    let dev_id_str = match unsafe { read_utf16_nul(id_ptr) } {
        Ok(text) => text,
        Err(err) => panic!("failed reading device ID: {err}"),
    };
    assert_eq!(dev_id_str, WASAPI_DEVICE_ID);
    assert!(dev_id_str.starts_with("{0.0.0.00000000}.{"));
    drop(id_owned);

    let (cl_id, cl_h) = initialize_shared_client(&wasapi, dev);

    let mut buf_frames: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(cl_id, cl_h, 4, &[ptr_u64(&raw mut buf_frames)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(buf_frames, 960);

    let iid_render = IID_IAUDIORENDERCLIENT;
    let mut rc_out: u64 = 0;
    let rc_res = wasapi.invoke_com(
        cl_id,
        cl_h,
        14,
        &[ptr_u64(&raw const iid_render), ptr_u64(&raw mut rc_out)],
    );
    assert_eq!(rc_res.return_value, HRESULT_S_OK);
    let Some(rc_obj) = rc_res.created_object else {
        panic!("expected IAudioRenderClient");
    };

    assert_eq!(
        invoke_start(&wasapi, cl_id, cl_h, 10),
        (HRESULT_S_OK, false)
    );
    let mut data_ptr: u64 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                rc_obj.iface_id,
                rc_obj.handle,
                3,
                &[4, ptr_u64(&raw mut data_ptr)],
            )
            .return_value,
        HRESULT_S_OK
    );
    let samples = [0.25f32, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0];
    write_f32_to_guest(data_ptr, &samples);
    assert_eq!(
        wasapi
            .invoke_com(rc_obj.iface_id, rc_obj.handle, 4, &[4, 0])
            .return_value,
        HRESULT_S_OK
    );

    let submitted = recorder.take_buffers();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].frames, 4);
    let decoded: Vec<f32> = submitted[0]
        .samples
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(decoded, samples);

    wasapi.shutdown();
    wasapi.release_com(rc_obj.iface_id, rc_obj.handle);
    wasapi.release_com(cl_id, cl_h);
    wasapi.release_com(dev_id, dev);
    wasapi.release_com(ComInterfaceId::MMDeviceEnumerator.as_u32(), enumerator);
    wasapi.release_com(ComInterfaceId::WasapiClassFactory.as_u32(), cf);
}

#[test]
fn enumerator_handles_collections_and_error_paths() {
    let (wasapi, recorder, host) = new_test_wasapi();
    assert_eq!(recorder.take_buffers(), []);
    assert_eq!(host.signal_count(), 0);

    let bad_clsid = Guid::new(1, 2, 3, [0; 8]);
    let iid_cf = IID_ICLASSFACTORY;
    let mut out_cf: u64 = 0;
    assert_eq!(
        wasapi
            .invoke(
                &SymbolKey::Name(String::from("DllGetClassObject")),
                &[
                    ptr_u64(&raw const bad_clsid),
                    ptr_u64(&raw const iid_cf),
                    ptr_u64(&raw mut out_cf),
                ],
            )
            .return_value,
        HRESULT_CLASS_E_CLASSNOTAVAILABLE
    );

    let (cf, enumerator, dev) = create_default_device(&wasapi);
    let enum_id = ComInterfaceId::MMDeviceEnumerator.as_u32();

    let mut cap_out: u64 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                enum_id,
                enumerator,
                4,
                &[
                    u64::from(DataFlow::Capture as u32),
                    0,
                    ptr_u64(&raw mut cap_out),
                ],
            )
            .return_value,
        HRESULT_E_NOTFOUND
    );

    let mut col_out: u64 = 0;
    let col_res = wasapi.invoke_com(
        enum_id,
        enumerator,
        3,
        &[
            u64::from(DataFlow::Render as u32),
            u64::from(DEVICE_STATE_ACTIVE),
            ptr_u64(&raw mut col_out),
        ],
    );
    assert_eq!(col_res.return_value, HRESULT_S_OK);
    let Some(col_obj) = col_res.created_object else {
        panic!("expected IMMDeviceCollection");
    };
    let mut count: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                col_obj.iface_id,
                col_obj.handle,
                3,
                &[ptr_u64(&raw mut count)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(count, 1);

    let mut item_out: u64 = 0;
    let item_res = wasapi.invoke_com(
        col_obj.iface_id,
        col_obj.handle,
        4,
        &[0, ptr_u64(&raw mut item_out)],
    );
    assert_eq!(item_res.return_value, HRESULT_S_OK);
    let Some(item_obj) = item_res.created_object else {
        panic!("expected collection item MMDevice");
    };
    assert_eq!(
        wasapi
            .invoke_com(
                col_obj.iface_id,
                col_obj.handle,
                4,
                &[1, ptr_u64(&raw mut item_out)],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );

    wasapi.release_com(item_obj.iface_id, item_obj.handle);
    wasapi.release_com(col_obj.iface_id, col_obj.handle);
    wasapi.release_com(ComInterfaceId::MMDevice.as_u32(), dev);
    wasapi.release_com(enum_id, enumerator);
    wasapi.release_com(ComInterfaceId::WasapiClassFactory.as_u32(), cf);
}

#[test]
fn enumerator_get_device_validates_id_and_com_alloc_oom_fails_cleanly() {
    let (wasapi, _recorder, _host) = new_test_wasapi();
    let (_cf, enumerator, dev) = create_default_device(&wasapi);
    let enum_id = ComInterfaceId::MMDeviceEnumerator.as_u32();

    let mut out_dev: u64 = 0;
    assert_eq!(
        wasapi
            .invoke_com(enum_id, enumerator, 5, &[0, ptr_u64(&raw mut out_dev)])
            .return_value,
        HRESULT_E_POINTER
    );
    let unknown_id = encode_utf16_nul("{0.0.0.00000000}.{00000000-0000-0000-0000-000000000000}");
    assert_eq!(
        wasapi
            .invoke_com(
                enum_id,
                enumerator,
                5,
                &[ptr_u64(unknown_id.as_ptr()), ptr_u64(&raw mut out_dev)],
            )
            .return_value,
        HRESULT_E_NOTFOUND
    );
    let valid_id = encode_utf16_nul(WASAPI_DEVICE_ID);
    let ok_res = wasapi.invoke_com(
        enum_id,
        enumerator,
        5,
        &[ptr_u64(valid_id.as_ptr()), ptr_u64(&raw mut out_dev)],
    );
    assert_eq!(ok_res.return_value, HRESULT_S_OK);
    assert!(ok_res.created_object.is_some());

    let mut id_out: u64 = 0x1234;
    let oom_ctx = ComInvokeContext {
        com_alloc_result: Some(0),
        ..ComInvokeContext::default()
    };
    let ComInvokeOutcome::Completed(oom_res) = wasapi.invoke_com_with_context(
        ComInterfaceId::MMDevice.as_u32(),
        dev,
        5,
        &[ptr_u64(&raw mut id_out)],
        oom_ctx,
    ) else {
        panic!("expected Completed OOM outcome");
    };
    assert_eq!(oom_res.return_value, HRESULT_E_OUTOFMEMORY);
    assert_eq!(id_out, 0);

    let wrong_alloc_ctx = ComInvokeContext {
        host_alloc_result: Some(0x1000),
        ..ComInvokeContext::default()
    };
    let ComInvokeOutcome::Completed(cross_res) = wasapi.invoke_com_with_context(
        ComInterfaceId::MMDevice.as_u32(),
        dev,
        5,
        &[ptr_u64(&raw mut id_out)],
        wrong_alloc_ctx,
    ) else {
        panic!("expected Completed rejection for host_alloc_result");
    };
    assert_eq!(cross_res.status, ApiStatus::InvalidArgument);

    let ComInvokeOutcome::Completed(null_out_res) = wasapi.invoke_com_with_context(
        ComInterfaceId::MMDevice.as_u32(),
        dev,
        5,
        &[0],
        ComInvokeContext::default(),
    ) else {
        panic!("expected Completed null pointer error before CoTaskMemAlloc");
    };
    assert_eq!(null_out_res.return_value, HRESULT_E_POINTER);
}
