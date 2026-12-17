// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, AudioBackend, AudioBackendConsumer, AudioBuffer, ComDispatcher, RuntimeError,
    SymbolKey,
};

use crate::error::HRESULT_S_OK;
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_abi::{
    WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, WaveFormatEx, XAUDIO2_LOOP_INFINITE, XAudio2Buffer,
};
use crate::xaudio2_mixer::render_voice_frames;

struct RecordingBackend {
    submitted: Mutex<Vec<(u64, Vec<f32>)>>,
    removed: Mutex<Vec<u64>>,
}

impl RecordingBackend {
    fn new() -> Self {
        Self {
            submitted: Mutex::new(Vec::new()),
            removed: Mutex::new(Vec::new()),
        }
    }

    fn all_samples_for(&self, voice_id: u64) -> Vec<f32> {
        let Ok(list) = self.submitted.lock() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (id, chunk) in list.iter() {
            if *id == voice_id {
                out.extend_from_slice(chunk);
            }
        }
        out
    }
}

impl AudioBackend for RecordingBackend {
    fn submit_buffer(&self, _buffer: AudioBuffer) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn flush(&self) -> Result<(), RuntimeError> {
        if let Ok(mut list) = self.submitted.lock() {
            list.clear();
        }
        Ok(())
    }

    fn queued_frames(&self) -> Result<u64, RuntimeError> {
        let frames = self
            .submitted
            .lock()
            .map_or(0, |list| list.iter().map(|(_, s)| s.len() / 2).sum());
        Ok(u64::try_from(frames).unwrap_or(u64::MAX))
    }

    fn submit_voice_frames(
        &self,
        voice_id: u64,
        stereo_48k_f32: &[f32],
    ) -> Result<(), RuntimeError> {
        if let Ok(mut list) = self.submitted.lock() {
            list.push((voice_id, stereo_48k_f32.to_vec()));
        }
        Ok(())
    }

    fn remove_voice(&self, voice_id: u64) -> Result<(), RuntimeError> {
        if let Ok(mut list) = self.removed.lock() {
            list.push(voice_id);
        }
        Ok(())
    }
}

fn setup_xaudio2_voice(xaudio2: &XAudio2Module, wfx: WaveFormatEx) -> u64 {
    let mut out_engine: u64 = 0;
    let create = xaudio2.invoke(
        &SymbolKey::Name(String::from("XAudio2Create")),
        &[ptr_u64(&raw mut out_engine), 0, 0],
    );
    assert_eq!(create.return_value, HRESULT_S_OK);
    let Some(engine_obj) = create.created_object else {
        panic!("expected engine object");
    };
    let eng = engine_obj.handle;

    let mut out_master: u64 = 0;
    let master_res = xaudio2.invoke_com(
        ComInterfaceId::XAudio2.as_u32(),
        eng,
        7,
        &[ptr_u64(&raw mut out_master), 2, 48_000, 0, 0, 0, 0],
    );
    assert_eq!(master_res.return_value, HRESULT_S_OK);
    let Some(master_obj) = master_res.created_object else {
        panic!("expected mastering voice");
    };
    assert_eq!(
        xaudio2
            .invoke_com(
                ComInterfaceId::XAudio2MasteringVoice.as_u32(),
                master_obj.handle,
                12,
                &[u64::from(0.5f32.to_bits()), 0],
            )
            .return_value,
        HRESULT_S_OK
    );

    let wfx_bytes = wfx.to_le_bytes();
    let mut out_src: u64 = 0;
    let src_res = xaudio2.invoke_com(
        ComInterfaceId::XAudio2.as_u32(),
        eng,
        5,
        &[
            ptr_u64(&raw mut out_src),
            ptr_u64(wfx_bytes.as_ptr()),
            0,
            u64::from(2.0f32.to_bits()),
            0,
            0,
            0,
        ],
    );
    assert_eq!(src_res.return_value, HRESULT_S_OK);
    let Some(src_obj) = src_res.created_object else {
        panic!("expected source voice");
    };
    src_obj.handle
}

#[test]
fn xaudio2_waits_for_start_applies_live_volume_and_stops_immediately() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(fallback);
    let recorder = Arc::new(RecordingBackend::new());
    let backend_arc: Arc<dyn AudioBackend> = Arc::clone(&recorder) as Arc<dyn AudioBackend>;
    xaudio2.attach_audio_backend(backend_arc);

    let wfx = WaveFormatEx {
        format_tag: WAVE_FORMAT_PCM,
        channels: 1,
        samples_per_sec: 24_000,
        avg_bytes_per_sec: 48_000,
        block_align: 2,
        bits_per_sample: 16,
        cb_size: 0,
    };
    let src = setup_xaudio2_voice(&xaudio2, wfx);
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();

    let mut pcm_bytes = Vec::new();
    for _ in 0..16 {
        pcm_bytes.extend_from_slice(&16_384i16.to_le_bytes());
    }
    let xbuf = XAudio2Buffer {
        audio_bytes: u32::try_from(pcm_bytes.len()).unwrap_or(0),
        audio_data: ptr_u64(pcm_bytes.as_ptr()),
        play_begin: 2,
        play_length: 8,
        ..XAudio2Buffer::default()
    };
    let xbuf_bytes = xbuf.to_le_bytes();
    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 21, &[ptr_u64(xbuf_bytes.as_ptr()), 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(recorder.all_samples_for(src), [] as [f32; 0]);

    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 12, &[u64::from(0.5f32.to_bits()), 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xaudio2.invoke_com(src_id, src, 19, &[0, 0]).return_value,
        HRESULT_S_OK
    );
    let has_more = xaudio2
        .inner
        .pump_active_voices(Instant::now() + Duration::from_millis(20));
    assert!(!has_more);

    let samples = recorder.all_samples_for(src);
    assert_eq!(samples.len(), 32);
    for &sample in &samples {
        assert!((sample - 0.125).abs() < 1e-3, "got {sample}");
    }

    assert_eq!(
        xaudio2.invoke_com(src_id, src, 20, &[0, 0]).return_value,
        HRESULT_S_OK
    );
    xaudio2.shutdown();
    let removed = match recorder.removed.lock() {
        Ok(guard) => guard.clone(),
        Err(err) => panic!("removed lock failed: {err}"),
    };
    assert!(removed.contains(&src));
}

fn make_six_frame_float_bytes() -> Vec<u8> {
    let raw_samples: Vec<f32> = (1u8..=6).map(|i| f32::from(i) * 0.1).collect();
    let mut raw_bytes = Vec::new();
    for &s in &raw_samples {
        raw_bytes.extend_from_slice(&s.to_le_bytes());
    }
    raw_bytes
}

fn float_mono_48k_wfx() -> WaveFormatEx {
    WaveFormatEx {
        format_tag: WAVE_FORMAT_IEEE_FLOAT,
        channels: 1,
        samples_per_sec: 48_000,
        avg_bytes_per_sec: 192_000,
        block_align: 4,
        bits_per_sample: 32,
        cb_size: 0,
    }
}

#[test]
fn xaudio2_loop_ordering_plays_prefix_repeats_then_tail() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(fallback);
    let src = setup_xaudio2_voice(&xaudio2, float_mono_48k_wfx());
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    let raw_bytes = make_six_frame_float_bytes();
    let xbuf = XAudio2Buffer {
        audio_bytes: u32::try_from(raw_bytes.len()).unwrap_or(0),
        audio_data: ptr_u64(raw_bytes.as_ptr()),
        play_begin: 0,
        play_length: 6,
        loop_begin: 1,
        loop_length: 2,
        loop_count: 1,
        ..XAudio2Buffer::default()
    };
    let xbuf_bytes = xbuf.to_le_bytes();
    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 21, &[ptr_u64(xbuf_bytes.as_ptr()), 0])
            .return_value,
        HRESULT_S_OK
    );

    let mut rendered = Vec::new();
    {
        let mut tables = match xaudio2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock failed: {err}"),
        };
        let Some(voice) = tables.source_voices.get_mut(&src) else {
            panic!("missing voice");
        };
        render_voice_frames(voice, 16, 1.0, None, &mut rendered);
        assert_eq!(voice.completed_samples, 8);
    }
    let left_only: Vec<f32> = rendered.iter().step_by(2).copied().collect();
    let expected = [0.1f32, 0.2, 0.3, 0.2, 0.3, 0.4, 0.5, 0.6];
    assert_eq!(left_only.len(), expected.len());
    for (got, want) in left_only.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}

#[test]
fn xaudio2_infinite_loop_exit_loop_and_frequency_ratio_work_live() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(fallback);
    let src = setup_xaudio2_voice(&xaudio2, float_mono_48k_wfx());
    let src_id = ComInterfaceId::XAudio2SourceVoice.as_u32();
    let raw_bytes = make_six_frame_float_bytes();

    let inf_buf = XAudio2Buffer {
        audio_bytes: u32::try_from(raw_bytes.len()).unwrap_or(0),
        audio_data: ptr_u64(raw_bytes.as_ptr()),
        play_begin: 0,
        play_length: 6,
        loop_begin: 1,
        loop_length: 2,
        loop_count: XAUDIO2_LOOP_INFINITE,
        ..XAudio2Buffer::default()
    };
    let inf_bytes = inf_buf.to_le_bytes();
    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 21, &[ptr_u64(inf_bytes.as_ptr()), 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xaudio2
            .invoke_com(src_id, src, 26, &[u64::from(2.0f32.to_bits()), 0])
            .return_value,
        HRESULT_S_OK
    );
    {
        let mut tables = match xaudio2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock failed: {err}"),
        };
        let Some(voice) = tables.source_voices.get_mut(&src) else {
            panic!("missing voice");
        };
        let mut inf_out = Vec::new();
        render_voice_frames(voice, 20, 1.0, None, &mut inf_out);
        assert_eq!(inf_out.len(), 40);
        assert_eq!(voice.completed_samples, 40);
        assert_eq!(voice.queued_buffers.len(), 1);
    }
    assert_eq!(
        xaudio2.invoke_com(src_id, src, 24, &[0]).return_value,
        HRESULT_S_OK
    );
    {
        let mut tables = match xaudio2.inner.lock_tables() {
            Ok(g) => g,
            Err(err) => panic!("lock failed: {err}"),
        };
        let Some(voice) = tables.source_voices.get_mut(&src) else {
            panic!("missing voice");
        };
        let mut drain_out = Vec::new();
        render_voice_frames(voice, 20, 1.0, None, &mut drain_out);
        assert_eq!(voice.queued_buffers.len(), 0);
    }
}
