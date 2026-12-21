// SPDX-License-Identifier: MIT

use std::f32::consts::TAU;

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader};
use uvr_runtime_core::ComDispatcher;

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK, XAUDIO2_E_INVALID_CALL};
use crate::tests::ptr_u64;
use crate::tests_xaudio2_submix::{
    SAMPLE_RATE_HZ, create_master, create_source, create_source_with_flags, create_submix,
    encode_send_list, make_proxy, new_engine, new_engine_on, pump_routed, rms_f64, set_sends,
    submit_f32, svf_frequency,
};
use crate::xaudio2_abi::{
    XAUDIO2_DEFAULT_FREQ_RATIO, XAUDIO2_SEND_USEFILTER, XAUDIO2_VOICE_NOPITCH,
    XAUDIO2_VOICE_USEFILTER, XAudio2FilterParameters, XAudio2SendDescriptor,
};
use crate::xaudio2_mixer::render_voice_frames;

#[test]
fn set_output_voices_rejects_invalid_stages_duplicates_rates_and_cross_engine() {
    let (xa2, eng1) = new_engine();
    let eng2 = new_engine_on(&xa2);
    let master1 = create_master(&xa2, eng1, 2, 48_000);
    let sub0 = create_submix(&xa2, eng1, 2, 48_000, 0, 0, 0);
    let peer0 = create_submix(&xa2, eng1, 2, 48_000, 0, 0, 0);
    let sub1 = create_submix(&xa2, eng1, 2, 48_000, 0, 1, 0);
    let sub_24k = create_submix(&xa2, eng1, 2, 24_000, 0, 1, 0);
    let other_sub = create_submix(&xa2, eng2, 2, 48_000, 0, 1, 0);
    let src = create_source(&xa2, eng1, 2, 2.0);
    let (src_id, sub_id, master_id) = (
        ComInterfaceId::XAudio2SourceVoice,
        ComInterfaceId::XAudio2SubmixVoice,
        ComInterfaceId::XAudio2MasteringVoice,
    );
    let stage0_proxy = make_proxy(sub_id, sub0);
    let peer_proxy = make_proxy(sub_id, peer0);
    let stage1_proxy = make_proxy(sub_id, sub1);
    let rate24_proxy = make_proxy(sub_id, sub_24k);
    let master_proxy = make_proxy(master_id, master1);
    let other_proxy = make_proxy(sub_id, other_sub);
    let send = |p: &ComProxyHeader| XAudio2SendDescriptor {
        flags: 0,
        output_voice: ptr_u64(p),
    };
    assert_eq!(
        set_sends(&xa2, master_id, master1, &[]),
        XAUDIO2_E_INVALID_CALL
    );
    assert_eq!(
        set_sends(&xa2, sub_id, sub0, &[send(&stage0_proxy)]),
        XAUDIO2_E_INVALID_CALL
    );
    assert_eq!(
        set_sends(&xa2, sub_id, sub0, &[send(&peer_proxy)]),
        XAUDIO2_E_INVALID_CALL
    );
    assert_eq!(
        set_sends(&xa2, sub_id, sub1, &[send(&stage0_proxy)]),
        XAUDIO2_E_INVALID_CALL
    );
    assert_eq!(
        set_sends(
            &xa2,
            src_id,
            src,
            &[send(&stage1_proxy), send(&stage1_proxy)]
        ),
        XAUDIO2_E_INVALID_CALL
    );
    assert_eq!(
        set_sends(
            &xa2,
            src_id,
            src,
            &[send(&stage1_proxy), send(&rate24_proxy)]
        ),
        XAUDIO2_E_INVALID_CALL
    );
    assert_eq!(
        set_sends(&xa2, src_id, src, &[send(&other_proxy)]),
        XAUDIO2_E_INVALID_CALL
    );
    assert_eq!(
        set_sends(&xa2, src_id, src, &[send(&master_proxy)]),
        HRESULT_S_OK
    );
    let (desc_bytes, bad_hdr) = encode_send_list(&[send(&stage0_proxy)]);
    let mut out_sub: u64 = 0;
    let create_args = [
        ptr_u64(&raw mut out_sub),
        2,
        48_000,
        0,
        1,
        ptr_u64(bad_hdr.as_ptr()),
        0,
    ];
    assert_eq!(
        xa2.invoke_com(ComInterfaceId::XAudio2.as_u32(), eng1, 6, &create_args)
            .return_value,
        XAUDIO2_E_INVALID_CALL
    );
    drop(desc_bytes);
    xa2.release_com(src_id.as_u32(), src);
    for h in [sub0, peer0, sub1, sub_24k, other_sub] {
        xa2.release_com(sub_id.as_u32(), h);
    }
    xa2.release_com(master_id.as_u32(), master1);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng1);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng2);
}

#[test]
fn submix_zdf_filter_and_send_filter_enforce_flags_and_attenuate() {
    let run = |freq_hz: f32, use_send_filter: bool| -> f64 {
        let (xa2, eng) = new_engine();
        let master = create_master(&xa2, eng, 2, 48_000);
        let sub_flags = if use_send_filter {
            0
        } else {
            XAUDIO2_VOICE_USEFILTER
        };
        let sub = create_submix(&xa2, eng, 1, 48_000, sub_flags, 0, 0);
        let sub_p = make_proxy(ComInterfaceId::XAudio2SubmixVoice, sub);
        let src = create_source(&xa2, eng, 1, 2.0);
        let flags = if use_send_filter {
            XAUDIO2_SEND_USEFILTER
        } else {
            0
        };
        assert_eq!(
            set_sends(
                &xa2,
                ComInterfaceId::XAudio2SourceVoice,
                src,
                &[XAudio2SendDescriptor {
                    flags,
                    output_voice: ptr_u64(&raw const sub_p)
                }],
            ),
            HRESULT_S_OK
        );
        let lp = XAudio2FilterParameters {
            filter_type: 0,
            frequency: svf_frequency(500.0),
            one_over_q: 1.0,
        };
        let lp_bytes = lp.to_le_bytes();
        let (sub_id, src_id) = (
            ComInterfaceId::XAudio2SubmixVoice.as_u32(),
            ComInterfaceId::XAudio2SourceVoice.as_u32(),
        );
        let send_args = [ptr_u64(&raw const sub_p), ptr_u64(lp_bytes.as_ptr()), 0];
        let voice_args = [ptr_u64(lp_bytes.as_ptr()), 0];
        if use_send_filter {
            assert_eq!(
                xa2.invoke_com(sub_id, sub, 8, &voice_args).return_value,
                XAUDIO2_E_INVALID_CALL
            );
            assert_eq!(
                xa2.invoke_com(src_id, src, 10, &send_args).return_value,
                HRESULT_S_OK
            );
        } else {
            assert_eq!(
                xa2.invoke_com(src_id, src, 10, &send_args).return_value,
                XAUDIO2_E_INVALID_CALL
            );
            assert_eq!(
                xa2.invoke_com(sub_id, sub, 8, &voice_args).return_value,
                HRESULT_S_OK
            );
        }
        let frames = 1920usize;
        let samples: Vec<f32> = (0..frames)
            .map(|i| {
                (TAU * freq_hz * f32::from(u16::try_from(i).unwrap_or(0)) / SAMPLE_RATE_HZ).sin()
            })
            .collect();
        submit_f32(&xa2, src, &samples);
        let stereo = pump_routed(&xa2, eng, &[src], u64::try_from(frames).unwrap_or(0));
        let left: Vec<f32> = stereo.into_iter().step_by(2).collect();
        xa2.release_com(src_id, src);
        xa2.release_com(sub_id, sub);
        xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master);
        xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
        rms_f64(&left[960..])
    };
    let ref_rms = f64::from(std::f32::consts::FRAC_1_SQRT_2);
    assert!(run(100.0, false) > 0.85 * ref_rms && run(6000.0, false) < 0.15 * ref_rms);
    assert!(run(100.0, true) > 0.85 * ref_rms && run(6000.0, true) < 0.15 * ref_rms);
}

#[test]
fn frequency_ratio_validates_full_range_nopitch_and_interpolates() {
    let (xa2, eng) = new_engine();
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    let slow = create_source(&xa2, eng, 1, 0.5);
    let mut got_ratio = 0.0f32;
    assert_eq!(
        xa2.invoke_com(src_id, slow, 27, &[ptr_u64(&raw mut got_ratio)])
            .return_value,
        HRESULT_S_OK
    );
    assert!((got_ratio - 0.5).abs() < 1.0e-6);
    assert_eq!(
        xa2.invoke_com(src_id, slow, 26, &[u64::from(0.75f32.to_bits()), 0])
            .return_value,
        HRESULT_E_INVALIDARG
    );
    let neg_zero = create_source(&xa2, eng, 1, -0.0);
    {
        let tables = match xa2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock: {err}"),
        };
        assert_eq!(
            tables
                .source_voices
                .get(&neg_zero)
                .map(|v| v.max_frequency_ratio),
            Some(XAUDIO2_DEFAULT_FREQ_RATIO)
        );
    }
    let nopitch = create_source_with_flags(&xa2, eng, 1, XAUDIO2_VOICE_NOPITCH, 2.0);
    assert_eq!(
        xa2.invoke_com(src_id, nopitch, 26, &[u64::from(1.5f32.to_bits()), 0])
            .return_value,
        XAUDIO2_E_INVALID_CALL
    );
    let src = create_source(&xa2, eng, 1, 2.0);
    assert_eq!(
        xa2.invoke_com(src_id, src, 26, &[u64::from(4.0f32.to_bits()), 0])
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        xa2.invoke_com(src_id, src, 26, &[u64::from(0.0f32.to_bits()), 0])
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        xa2.invoke_com(src_id, src, 26, &[u64::from(0.5f32.to_bits()), 0])
            .return_value,
        HRESULT_S_OK
    );
    submit_f32(&xa2, src, &[0.0, 1.0, 2.0, 3.0]);
    let mut half_out = Vec::new();
    {
        let mut tables = match xa2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock: {err}"),
        };
        let Some(voice) = tables.source_voices.get_mut(&src) else {
            panic!("missing voice")
        };
        render_voice_frames(voice, 16, 1.0, None, &mut half_out);
    }
    let half_left: Vec<f32> = half_out.into_iter().step_by(2).collect();
    let want_half = [0.0f32, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0];
    assert_eq!(half_left.len(), want_half.len());
    for (got, want) in half_left.iter().zip(want_half.iter()) {
        assert!((got - want).abs() < 1.0e-4, "got {got} want {want}");
    }
    let wide = create_source(&xa2, eng, 1, 16.0);
    assert_eq!(
        xa2.invoke_com(src_id, wide, 26, &[u64::from(16.0f32.to_bits()), 0])
            .return_value,
        HRESULT_S_OK
    );
    let ramp: Vec<f32> = (0..32u8).map(f32::from).collect();
    submit_f32(&xa2, wide, &ramp);
    let mut fast_out = Vec::new();
    {
        let mut tables = match xa2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock: {err}"),
        };
        let Some(voice) = tables.source_voices.get_mut(&wide) else {
            panic!("missing voice")
        };
        render_voice_frames(voice, 10, 1.0, None, &mut fast_out);
    }
    assert_eq!(
        fast_out.into_iter().step_by(2).collect::<Vec<_>>(),
        [0.0, 16.0]
    );
    for h in [slow, neg_zero, nopitch, src, wide] {
        xa2.release_com(src_id, h);
    }
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}
