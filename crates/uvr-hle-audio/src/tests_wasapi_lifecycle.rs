// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::ptr;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::error::{HRESULT_E_FAIL, HRESULT_S_OK};
use crate::tests::ptr_u64;
use crate::tests_wasapi_client::initialize_shared_client;
use crate::tests_wasapi_harness::{
    DUP_HANDLE_OFFSET, create_default_device, invoke_start, new_test_wasapi, write_f32_to_guest,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::{
    AudioClientShareMode, WAVE_FORMAT_PCM, WaveFormatWire, mix_stereo_48k_f32_extensible_bytes,
};
use crate::wasapi_constants::{
    AUDCLNT_E_BUFFER_TOO_LARGE, AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED, AUDCLNT_E_EVENTHANDLE_NOT_SET,
    AUDCLNT_E_INVALID_SIZE, AUDCLNT_E_NOT_STOPPED, AUDCLNT_E_OUT_OF_ORDER,
    AUDCLNT_E_UNSUPPORTED_FORMAT, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, HRESULT_S_FALSE, WASAPI_OUTPUT_QUANTUM_FRAMES,
};
use crate::wasapi_guids::{IID_IAUDIOCLIENT, IID_IAUDIORENDERCLIENT};

pub(crate) fn initialize_event_client(wasapi: &WasapiModule, dev: u64) -> (u32, u64) {
    let iid_client = IID_IAUDIOCLIENT;
    let mut client_out: u64 = 0;
    let Some(cl_obj) = wasapi
        .invoke_com(
            ComInterfaceId::MMDevice.as_u32(),
            dev,
            3,
            &[
                ptr_u64(&raw const iid_client),
                0,
                0,
                ptr_u64(&raw mut client_out),
            ],
        )
        .created_object
    else {
        panic!("expected IAudioClient");
    };
    let mix = mix_stereo_48k_f32_extensible_bytes();
    assert_eq!(
        wasapi
            .invoke_com(
                cl_obj.iface_id,
                cl_obj.handle,
                3,
                &[
                    u64::from(AudioClientShareMode::Shared as u32),
                    u64::from(AUDCLNT_STREAMFLAGS_EVENTCALLBACK),
                    200_000,
                    0,
                    ptr_u64(mix.as_ptr()),
                    0,
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    (cl_obj.iface_id, cl_obj.handle)
}

#[test]
fn audio_client_stop_reset_event_refresh_and_post_shutdown_refusal() {
    let (wasapi, _recorder, host) = new_test_wasapi();
    let (_cf, _enumerator, dev) = create_default_device(&wasapi);
    let (plain_id, plain_h) = initialize_shared_client(&wasapi, dev);
    assert_eq!(
        wasapi
            .invoke_com(plain_id, plain_h, 13, &[0x2001])
            .return_value,
        AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED
    );
    wasapi.release_com(plain_id, plain_h);

    let (cl_id, cl_h) = initialize_event_client(&wasapi, dev);
    assert_eq!(
        invoke_start(&wasapi, cl_id, cl_h, 10),
        (AUDCLNT_E_EVENTHANDLE_NOT_SET, false)
    );
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 11, &[]).return_value,
        HRESULT_S_FALSE
    );
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 13, &[0x2001]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(invoke_start(&wasapi, cl_id, cl_h, 10), (HRESULT_S_OK, true));
    assert_eq!(
        invoke_start(&wasapi, cl_id, cl_h, 10),
        (AUDCLNT_E_NOT_STOPPED, false)
    );
    let Some(dup1) = NonZeroU64::new(0x2001 + DUP_HANDLE_OFFSET) else {
        panic!("invalid test handle");
    };
    assert!(host.wait_for_signals(dup1, 2) >= 2);
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 13, &[0x2002]).return_value,
        HRESULT_S_OK
    );
    assert!(host.closed_handles().contains(&dup1));
    let Some(dup2) = NonZeroU64::new(0x2002 + DUP_HANDLE_OFFSET) else {
        panic!("invalid test handle");
    };
    assert!(host.wait_for_signals(dup2, 2) >= 2);
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 11, &[]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 11, &[]).return_value,
        HRESULT_S_FALSE
    );
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 12, &[]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(invoke_start(&wasapi, cl_id, cl_h, 10), (HRESULT_S_OK, true));
    assert!(host.wait_for_signals(dup2, 3) >= 3);
    assert!(host.signaled_handles().contains(&dup2));

    wasapi.shutdown();
    assert!(host.closed_handles().contains(&dup2));
    assert_eq!(
        invoke_start(&wasapi, cl_id, cl_h, 10),
        (HRESULT_E_FAIL, false)
    );
}

#[test]
fn releasing_audio_client_keeps_render_client_and_buffer_alive() {
    let (wasapi, recorder, _host) = new_test_wasapi();
    let (_cf, _enumerator, dev) = create_default_device(&wasapi);
    let (cl_id, cl_h) = initialize_shared_client(&wasapi, dev);

    let iid_render = IID_IAUDIORENDERCLIENT;
    let mut rc_out: u64 = 0;
    let rc_res = wasapi.invoke_com(
        cl_id,
        cl_h,
        14,
        &[ptr_u64(&raw const iid_render), ptr_u64(&raw mut rc_out)],
    );
    let Some(rc_obj) = rc_res.created_object else {
        panic!("expected IAudioRenderClient");
    };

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
    wasapi.release_com(cl_id, cl_h);

    let samples = [0.5f32, -0.5, 0.25, -0.25, 0.125, -0.125, 0.75, -0.75];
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
    wasapi.release_com(rc_obj.iface_id, rc_obj.handle);
}

pub(crate) fn acquire_render_client(
    wasapi: &WasapiModule,
    cl_id: u32,
    cl_h: u64,
) -> CreatedComObject {
    let iid_render = IID_IAUDIORENDERCLIENT;
    let mut rc_out: u64 = 0;
    let Some(rc_obj) = wasapi
        .invoke_com(
            cl_id,
            cl_h,
            14,
            &[ptr_u64(&raw const iid_render), ptr_u64(&raw mut rc_out)],
        )
        .created_object
    else {
        panic!("expected IAudioRenderClient");
    };
    rc_obj
}

pub(crate) fn read_padding(wasapi: &WasapiModule, cl_id: u32, cl_h: u64) -> u32 {
    let mut padding: u32 = 0;
    assert_eq!(
        wasapi
            .invoke_com(cl_id, cl_h, 6, &[ptr_u64(&raw mut padding)])
            .return_value,
        HRESULT_S_OK
    );
    padding
}

#[test]
fn render_client_get_buffer_zero_invalid_release_and_padding() {
    let (wasapi, recorder, _host) = new_test_wasapi();
    let (_cf, _enumerator, dev) = create_default_device(&wasapi);
    let (cl_id, cl_h) = initialize_shared_client(&wasapi, dev);
    let rc_obj = acquire_render_client(&wasapi, cl_id, cl_h);

    let mut zero_ptr: u64 = 0xDEAD;
    assert_eq!(
        wasapi
            .invoke_com(
                rc_obj.iface_id,
                rc_obj.handle,
                3,
                &[0, ptr_u64(&raw mut zero_ptr)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(zero_ptr, 0);
    assert_eq!(
        wasapi
            .invoke_com(rc_obj.iface_id, rc_obj.handle, 4, &[0, 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        wasapi
            .invoke_com(rc_obj.iface_id, rc_obj.handle, 4, &[1, 0])
            .return_value,
        AUDCLNT_E_OUT_OF_ORDER
    );

    let mut data_ptr: u64 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                rc_obj.iface_id,
                rc_obj.handle,
                3,
                &[240, ptr_u64(&raw mut data_ptr)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        wasapi
            .invoke_com(rc_obj.iface_id, rc_obj.handle, 4, &[241, 0])
            .return_value,
        AUDCLNT_E_INVALID_SIZE
    );
    assert_eq!(
        wasapi
            .invoke_com(
                rc_obj.iface_id,
                rc_obj.handle,
                3,
                &[4, ptr_u64(&raw mut data_ptr)]
            )
            .return_value,
        AUDCLNT_E_OUT_OF_ORDER
    );
    assert_eq!(
        wasapi
            .invoke_com(rc_obj.iface_id, rc_obj.handle, 4, &[240, 0])
            .return_value,
        HRESULT_S_OK
    );

    assert_eq!(read_padding(&wasapi, cl_id, cl_h), 240);
    assert_eq!(
        wasapi
            .invoke_com(
                rc_obj.iface_id,
                rc_obj.handle,
                3,
                &[960, ptr_u64(&raw mut data_ptr)]
            )
            .return_value,
        AUDCLNT_E_BUFFER_TOO_LARGE
    );
    assert_eq!(read_padding(&wasapi, cl_id, cl_h), 240);
    let (other_iface, other_client) = initialize_shared_client(&wasapi, dev);
    assert_eq!(read_padding(&wasapi, other_iface, other_client), 0);
    let voice_subs = recorder.take_voice_buffers();
    assert_eq!(voice_subs.len(), 1);
    assert_eq!(voice_subs[0].0, cl_h);
    assert_ne!(cl_h, other_client);
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 12, &[]).return_value,
        HRESULT_S_OK
    );
    assert!(recorder.take_removed_voices().contains(&cl_h));
    assert_eq!(read_padding(&wasapi, cl_id, cl_h), 0);
    wasapi.release_com(other_iface, other_client);
}

fn submit_441_i16_mono_packet(wasapi: &WasapiModule, rc_obj: CreatedComObject) {
    let mut data_ptr: u64 = 0;
    assert_eq!(
        wasapi
            .invoke_com(
                rc_obj.iface_id,
                rc_obj.handle,
                3,
                &[441, ptr_u64(&raw mut data_ptr)],
            )
            .return_value,
        HRESULT_S_OK
    );
    let raw_addr = match usize::try_from(data_ptr) {
        Ok(v) => v,
        Err(err) => panic!("guest addr overflow: {err}"),
    };
    // SAFETY: `data_ptr` was returned by `GetBuffer(441)` on a live 16-bit mono render buffer.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(ptr::with_exposed_provenance_mut::<u8>(raw_addr), 441 * 2)
    };
    for chunk in dst.as_chunks_mut::<2>().0 {
        *chunk = 16_384i16.to_le_bytes();
    }
    assert_eq!(
        wasapi
            .invoke_com(rc_obj.iface_id, rc_obj.handle, 4, &[441, 0])
            .return_value,
        HRESULT_S_OK
    );
}

#[test]
fn audio_client_autoconvertpcm_resamples_44100_i16_mono_to_48k_stereo() {
    let (wasapi, recorder, _host) = new_test_wasapi();
    let (_cf, _enumerator, dev) = create_default_device(&wasapi);
    let iid_client = IID_IAUDIOCLIENT;
    let mut cl_out: u64 = 0;
    let Some(cl_obj) = wasapi
        .invoke_com(
            ComInterfaceId::MMDevice.as_u32(),
            dev,
            3,
            &[
                ptr_u64(&raw const iid_client),
                0,
                0,
                ptr_u64(&raw mut cl_out),
            ],
        )
        .created_object
    else {
        panic!("expected IAudioClient");
    };
    let wfx_441 = WaveFormatWire {
        format_tag: WAVE_FORMAT_PCM,
        channels: 1,
        samples_per_sec: 44_100,
        avg_bytes_per_sec: 88_200,
        block_align: 2,
        bits_per_sample: 16,
        cb_size: 0,
    }
    .to_le_bytes();
    let wfx_ptr = ptr_u64(wfx_441.as_ptr());
    let shared = u64::from(AudioClientShareMode::Shared as u32);
    assert_eq!(
        wasapi
            .invoke_com(
                cl_obj.iface_id,
                cl_obj.handle,
                3,
                &[shared, 0, 200_000, 0, wfx_ptr, 0]
            )
            .return_value,
        AUDCLNT_E_UNSUPPORTED_FORMAT
    );
    assert_eq!(
        wasapi
            .invoke_com(
                cl_obj.iface_id,
                cl_obj.handle,
                3,
                &[
                    shared,
                    u64::from(AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM),
                    200_000,
                    0,
                    wfx_ptr,
                    0
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    let rc_obj = acquire_render_client(&wasapi, cl_obj.iface_id, cl_obj.handle);
    submit_441_i16_mono_packet(&wasapi, rc_obj);
    submit_441_i16_mono_packet(&wasapi, rc_obj);
    let submitted = recorder.take_buffers();
    assert_eq!(submitted.len(), 2);
    assert_eq!(submitted[0].format.sample_rate_hz, 48_000);
    assert_eq!(submitted[0].format.channels, 2);
    assert_eq!(submitted[0].frames, WASAPI_OUTPUT_QUANTUM_FRAMES - 1);
    assert_eq!(submitted[1].frames, WASAPI_OUTPUT_QUANTUM_FRAMES);
}
