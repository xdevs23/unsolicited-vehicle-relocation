// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{AudioBackend, AudioBuffer, ComDispatcher, RuntimeError};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK, XAUDIO2_E_INVALID_CALL};
use crate::tests::ptr_u64;
use crate::tests_xaudio2_submix::{
    create_master, create_source, create_submix, make_proxy, new_engine, pump_routed, rms_f64,
    set_sends, submit_f32, svf_frequency,
};
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_abi::{
    WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx, XAUDIO2_SEND_USEFILTER, XAUDIO2_VOICE_SENDS_WIRE_SIZE,
    XAUDIO2_VOICE_USEFILTER, XAudio2FilterParameters, XAudio2SendDescriptor, XAudio2VoiceSends,
};
use crate::xaudio2_graph::mix_frame_to_channels;
use crate::xaudio2_routing::pump_engine_routed_voices;

#[derive(Default)]
struct RecordingBackend {
    frames: Mutex<Vec<(u64, Vec<f32>)>>,
}

impl AudioBackend for RecordingBackend {
    fn submit_buffer(&self, _buffer: AudioBuffer) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn submit_voice_frames(&self, voice_id: u64, frames: &[f32]) -> Result<(), RuntimeError> {
        if let Ok(mut guard) = self.frames.lock() {
            guard.push((voice_id, frames.to_vec()));
        }
        Ok(())
    }
    fn remove_voice(&self, _voice_id: u64) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn flush(&self) -> Result<(), RuntimeError> {
        Ok(())
    }
}

#[test]
fn default_channel_mixing_downmixes_and_broadcasts_without_dropping() {
    let mut mono = [0.0f32; 1];
    mix_frame_to_channels(&[0.2, 0.8], &[1.0, 1.0], None, 1.0, &mut mono);
    assert!((mono[0] - 0.5).abs() < 1.0e-6);

    let mut mono4 = [0.0f32; 1];
    mix_frame_to_channels(&[0.0, 0.4, 0.8, 0.4], &[1.0; 4], None, 1.0, &mut mono4);
    assert!((mono4[0] - 0.4).abs() < 1.0e-6);

    let mut quad = [0.0f32; 4];
    mix_frame_to_channels(&[0.5], &[1.0], None, 1.0, &mut quad);
    assert_eq!(quad, [0.5, 0.5, 0.5, 0.5]);

    let mut tri = [0.0f32; 3];
    mix_frame_to_channels(&[0.2, 0.3, 0.4, 0.5], &[1.0; 4], None, 1.0, &mut tri);
    assert!((tri[0] - 0.7).abs() < 1.0e-6);
    assert!((tri[1] - 0.3).abs() < 1.0e-6);
    assert!((tri[2] - 0.4).abs() < 1.0e-6);
}

#[test]
fn destroy_voice_refuses_while_live_sender_exists() {
    let (xa2, eng) = new_engine();
    let master = create_master(&xa2, eng, 2, 48_000);
    let sub = create_submix(&xa2, eng, 2, 48_000, 0, 0, 0);
    let src = create_source(&xa2, eng, 2, 2.0);
    let sub_p = make_proxy(ComInterfaceId::XAudio2SubmixVoice, sub);
    let send = XAudio2SendDescriptor {
        flags: 0,
        output_voice: ptr_u64(&raw const sub_p),
    };
    assert_eq!(
        set_sends(&xa2, ComInterfaceId::XAudio2SourceVoice, src, &[send]),
        HRESULT_S_OK
    );

    let sub_id = ComInterfaceId::XAudio2SubmixVoice.as_u32();
    let master_id = ComInterfaceId::XAudio2MasteringVoice.as_u32();
    assert_eq!(
        xa2.invoke_com(sub_id, sub, 18, &[]).return_value,
        XAUDIO2_E_INVALID_CALL
    );
    xa2.release_com(sub_id, sub);
    {
        let tables = match xa2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock: {err}"),
        };
        assert!(tables.submix_voices.contains_key(&sub));
    }

    assert_eq!(
        xa2.invoke_com(master_id, master, 18, &[]).return_value,
        XAUDIO2_E_INVALID_CALL
    );

    xa2.release_com(ComInterfaceId::XAudio2SourceVoice.as_u32(), src);
    assert_eq!(
        xa2.invoke_com(sub_id, sub, 18, &[]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xa2.invoke_com(master_id, master, 18, &[]).return_value,
        HRESULT_S_OK
    );
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}

#[test]
fn sources_starting_at_different_offsets_align_within_quantum() {
    let (xa2, eng) = new_engine();
    let master = create_master(&xa2, eng, 2, 48_000);
    let sub = create_submix(&xa2, eng, 2, 48_000, 0, 0, 0);
    let sub_p = make_proxy(ComInterfaceId::XAudio2SubmixVoice, sub);
    let send = XAudio2SendDescriptor {
        flags: 0,
        output_voice: ptr_u64(&raw const sub_p),
    };
    let early = create_source(&xa2, eng, 1, 2.0);
    let late = create_source(&xa2, eng, 1, 2.0);
    assert_eq!(
        set_sends(&xa2, ComInterfaceId::XAudio2SourceVoice, early, &[send]),
        HRESULT_S_OK
    );
    assert_eq!(
        set_sends(&xa2, ComInterfaceId::XAudio2SourceVoice, late, &[send]),
        HRESULT_S_OK
    );
    submit_f32(&xa2, early, &[0.25; 10]);
    submit_f32(&xa2, late, &[0.5; 5]);

    let base = Instant::now();
    let ns_for = |f: u64| Duration::from_nanos(f.saturating_mul(1_000_000_000).div_ceil(48_000));
    let mut chunks = Vec::new();
    {
        let mut tables = match xa2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock: {err}"),
        };
        if let Some(v) = tables.source_voices.get_mut(&early) {
            v.started = true;
            v.started_at = Some(base);
        }
        if let Some(v) = tables.source_voices.get_mut(&late) {
            v.started = true;
            v.started_at = Some(base + ns_for(5));
        }
        pump_engine_routed_voices(&mut tables, eng, base + ns_for(10), &mut chunks, None);
    }
    let stereo: Vec<f32> = chunks.into_iter().flat_map(|(_, pcm)| pcm).collect();
    assert_eq!(stereo.len(), 20);
    for f in 0..5usize {
        assert!((stereo[f * 2] - 0.25).abs() < 1.0e-5, "frame {f}");
    }
    for f in 5..10usize {
        assert!((stereo[f * 2] - 0.75).abs() < 1.0e-5, "frame {f}");
    }
    xa2.release_com(ComInterfaceId::XAudio2SourceVoice.as_u32(), early);
    xa2.release_com(ComInterfaceId::XAudio2SourceVoice.as_u32(), late);
    xa2.release_com(ComInterfaceId::XAudio2SubmixVoice.as_u32(), sub);
    xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}

#[test]
fn oversized_send_count_and_unknown_send_flags_rejected() {
    let (xa2, eng) = new_engine();
    let master = create_master(&xa2, eng, 2, 48_000);
    let src = create_source(&xa2, eng, 2, 2.0);
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    let master_p = make_proxy(ComInterfaceId::XAudio2MasteringVoice, master);

    let dummy = 1u64;
    let bogus = XAudio2VoiceSends {
        send_count: u32::MAX,
        sends_ptr: ptr_u64(&raw const dummy),
    };
    let mut hdr = [0u8; XAUDIO2_VOICE_SENDS_WIRE_SIZE];
    hdr[0..4].copy_from_slice(&bogus.send_count.to_le_bytes());
    hdr[4..12].copy_from_slice(&bogus.sends_ptr.to_le_bytes());
    assert_eq!(
        xa2.invoke_com(src_id, src, 1, &[ptr_u64(hdr.as_ptr())])
            .return_value,
        XAUDIO2_E_INVALID_CALL
    );

    let bad_send = XAudio2SendDescriptor {
        flags: XAUDIO2_SEND_USEFILTER | 0x0001,
        output_voice: ptr_u64(&raw const master_p),
    };
    assert_eq!(
        set_sends(&xa2, ComInterfaceId::XAudio2SourceVoice, src, &[bad_send]),
        HRESULT_E_INVALIDARG
    );

    xa2.release_com(src_id, src);
    xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}

#[test]
fn set_output_voices_preserves_send_filter_and_prunes_matrices() {
    let (xa2, eng) = new_engine();
    let master = create_master(&xa2, eng, 2, 48_000);
    let kept = create_submix(&xa2, eng, 2, 48_000, 0, 0, 0);
    let dropped = create_submix(&xa2, eng, 2, 48_000, 0, 0, 0);
    let src = create_source(&xa2, eng, 2, 2.0);
    let (src_iface, sub_iface) = (
        ComInterfaceId::XAudio2SourceVoice,
        ComInterfaceId::XAudio2SubmixVoice,
    );
    let src_id = src_iface.as_u32();
    let kept_proxy = make_proxy(sub_iface, kept);
    let dropped_proxy = make_proxy(sub_iface, dropped);
    let send_kept = XAudio2SendDescriptor {
        flags: XAUDIO2_SEND_USEFILTER,
        output_voice: ptr_u64(&raw const kept_proxy),
    };
    let send_dropped = XAudio2SendDescriptor {
        flags: 0,
        output_voice: ptr_u64(&raw const dropped_proxy),
    };
    assert_eq!(
        set_sends(&xa2, src_iface, src, &[send_kept, send_dropped]),
        HRESULT_S_OK
    );
    let lp = XAudio2FilterParameters {
        filter_type: 0,
        frequency: 0.2,
        one_over_q: 0.8,
    };
    let lp_bytes = lp.to_le_bytes();
    let set_f = [
        ptr_u64(&raw const kept_proxy),
        ptr_u64(lp_bytes.as_ptr()),
        0,
    ];
    assert_eq!(
        xa2.invoke_com(src_id, src, 10, &set_f).return_value,
        HRESULT_S_OK
    );
    let id_mat = [1.0f32, 0.0, 0.0, 1.0];
    let ok_mat = [
        ptr_u64(&raw const dropped_proxy),
        2,
        2,
        ptr_u64(id_mat.as_ptr()),
        0,
    ];
    let bad_mat = [
        ptr_u64(&raw const dropped_proxy),
        1,
        2,
        ptr_u64(id_mat.as_ptr()),
        0,
    ];
    assert_eq!(
        xa2.invoke_com(src_id, src, 16, &ok_mat).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xa2.invoke_com(src_id, src, 16, &bad_mat).return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(set_sends(&xa2, src_iface, src, &[send_kept]), HRESULT_S_OK);
    let mut got_raw = [0u8; 12];
    let get_f = [
        ptr_u64(&raw const kept_proxy),
        ptr_u64(got_raw.as_mut_ptr()),
    ];
    assert_eq!(
        xa2.invoke_com(src_id, src, 11, &get_f).return_value,
        HRESULT_S_OK
    );
    assert_eq!(XAudio2FilterParameters::from_le_bytes(got_raw), lp);
    let has_dropped = match xa2.inner.lock_tables() {
        Ok(t) => t
            .source_voices
            .get(&src)
            .is_some_and(|v| v.common.output_matrices.contains_key(&dropped)),
        Err(err) => panic!("lock: {err}"),
    };
    assert!(!has_dropped);
    xa2.release_com(src_id, src);
    xa2.release_com(sub_iface.as_u32(), kept);
    xa2.release_com(sub_iface.as_u32(), dropped);
    xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}

#[test]
fn public_com_start_and_pump_affected_voices_submits_routed_audio() {
    let recorder = Arc::new(RecordingBackend::default());
    let xa2 = XAudio2Module::new(Arc::clone(&recorder) as Arc<dyn AudioBackend>);
    let mut out_eng: u64 = 0;
    let res = uvr_runtime_core::ApiModule::invoke(
        &xa2,
        &uvr_runtime_core::SymbolKey::Ordinal(1),
        &[ptr_u64(&raw mut out_eng), 0, 0],
    );
    let Some(eng_obj) = res.created_object else {
        panic!("expected engine");
    };
    let eng = eng_obj.handle;
    let master = create_master(&xa2, eng, 2, 48_000);
    let sub = create_submix(&xa2, eng, 2, 48_000, 0, 0, 0);
    let sub_p = make_proxy(ComInterfaceId::XAudio2SubmixVoice, sub);
    let src = create_source(&xa2, eng, 2, 2.0);
    assert_eq!(
        set_sends(
            &xa2,
            ComInterfaceId::XAudio2SourceVoice,
            src,
            &[XAudio2SendDescriptor {
                flags: 0,
                output_voice: ptr_u64(&raw const sub_p),
            }],
        ),
        HRESULT_S_OK
    );
    let pcm_samples = vec![0.5f32; 4800];
    submit_f32(&xa2, src, &pcm_samples);
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    assert_eq!(
        xa2.invoke_com(src_id, src, 19, &[0, 0]).return_value,
        HRESULT_S_OK
    );
    match xa2.inner.lock_tables() {
        Ok(mut t) => {
            if let Some(voice) = t.source_voices.get_mut(&src) {
                voice.started_at = voice
                    .started_at
                    .and_then(|ts| ts.checked_sub(Duration::from_millis(15)));
            }
        }
        Err(err) => panic!("lock: {err}"),
    }
    assert_eq!(
        xa2.invoke_com(src_id, src, 12, &[u64::from(0.8f32.to_bits()), 0])
            .return_value,
        HRESULT_S_OK
    );
    let submitted_any = recorder.frames.lock().is_ok_and(|g| {
        g.iter()
            .any(|(id, pcm)| *id == master && pcm.iter().any(|&s| s != 0.0))
    });
    assert!(submitted_any);

    xa2.release_com(src_id, src);
    xa2.release_com(ComInterfaceId::XAudio2SubmixVoice.as_u32(), sub);
    xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}

#[test]
fn second_mastering_voice_receives_explicit_sends() {
    let (xa2, eng) = new_engine();
    let master1 = create_master(&xa2, eng, 2, 48_000);
    let master2 = create_master(&xa2, eng, 2, 48_000);
    let m2_p = make_proxy(ComInterfaceId::XAudio2MasteringVoice, master2);
    let src = create_source(&xa2, eng, 1, 2.0);
    let send = XAudio2SendDescriptor {
        flags: 0,
        output_voice: ptr_u64(&raw const m2_p),
    };
    assert_eq!(
        set_sends(&xa2, ComInterfaceId::XAudio2SourceVoice, src, &[send]),
        HRESULT_S_OK
    );
    submit_f32(&xa2, src, &[0.5; 4]);
    let mut chunks = Vec::new();
    let base = Instant::now();
    {
        let mut tables = match xa2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock: {err}"),
        };
        if let Some(v) = tables.source_voices.get_mut(&src) {
            v.started = true;
            v.started_at = Some(base);
        }
        pump_engine_routed_voices(
            &mut tables,
            eng,
            base + Duration::from_millis(1),
            &mut chunks,
            None,
        );
    }
    assert!(
        chunks
            .iter()
            .any(|(id, pcm)| *id == master2 && !pcm.is_empty())
    );
    xa2.release_com(ComInterfaceId::XAudio2SourceVoice.as_u32(), src);
    xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master1);
    xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master2);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}

#[test]
fn submix_resampling_and_filter_tail_drain() {
    let (xa2, eng) = new_engine();
    let sub_24k = create_submix(&xa2, eng, 1, 24_000, XAUDIO2_VOICE_USEFILTER, 0, 0);
    let master = create_master(&xa2, eng, 2, 48_000);
    let sub_p = make_proxy(ComInterfaceId::XAudio2SubmixVoice, sub_24k);
    let wfx = WaveFormatEx {
        format_tag: WAVE_FORMAT_IEEE_FLOAT,
        channels: 1,
        samples_per_sec: 48_000,
        avg_bytes_per_sec: 192_000,
        block_align: 4,
        bits_per_sample: 32,
        cb_size: 0,
    };
    let wfx_bytes = wfx.to_le_bytes();
    let mut out_src: u64 = 0;
    let args = [
        ptr_u64(&raw mut out_src),
        ptr_u64(wfx_bytes.as_ptr()),
        0,
        0,
        0,
        0,
        0,
    ];
    let src_res = xa2.invoke_com(ComInterfaceId::XAudio2.as_u32(), eng, 5, &args);
    let Some(src_obj) = src_res.created_object else {
        panic!("expected source");
    };
    let src = src_obj.handle;
    let send = XAudio2SendDescriptor {
        flags: 0,
        output_voice: ptr_u64(&raw const sub_p),
    };
    assert_eq!(
        set_sends(&xa2, ComInterfaceId::XAudio2SourceVoice, src, &[send]),
        HRESULT_S_OK
    );
    let lp = XAudio2FilterParameters {
        filter_type: 0,
        frequency: svf_frequency(300.0),
        one_over_q: 1.0,
    };
    let lp_bytes = lp.to_le_bytes();
    let sub_id = ComInterfaceId::XAudio2SubmixVoice.as_u32();
    assert_eq!(
        xa2.invoke_com(sub_id, sub_24k, 8, &[ptr_u64(lp_bytes.as_ptr()), 0])
            .return_value,
        HRESULT_S_OK
    );
    submit_f32(&xa2, src, &[1.0; 96]);
    assert!(rms_f64(&pump_routed(&xa2, eng, &[src], 96)) > 0.01);
    let mut tail_chunks = Vec::new();
    let mut tail_active = false;
    {
        let mut tables = match xa2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock: {err}"),
        };
        let now = Instant::now() + Duration::from_millis(2);
        pump_engine_routed_voices(
            &mut tables,
            eng,
            now,
            &mut tail_chunks,
            Some(&mut tail_active),
        );
    }
    let tail_pcm: Vec<f32> = tail_chunks.into_iter().flat_map(|(_, pcm)| pcm).collect();
    assert!(rms_f64(&tail_pcm) > 1.0e-4 || tail_active);
    xa2.release_com(ComInterfaceId::XAudio2SourceVoice.as_u32(), src);
    xa2.release_com(sub_id, sub_24k);
    xa2.release_com(ComInterfaceId::XAudio2MasteringVoice.as_u32(), master);
    xa2.release_com(ComInterfaceId::XAudio2.as_u32(), eng);
}
