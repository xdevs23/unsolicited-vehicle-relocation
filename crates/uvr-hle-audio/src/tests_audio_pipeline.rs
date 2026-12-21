// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use uvr_actor::{ConsistentCell, ReactorWaker};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, AudioBackend, AudioBackendConsumer, AudioBuffer, ComDispatcher,
    OUTPUT_SAMPLE_RATE_HZ, RuntimeError, SymbolKey,
};

use crate::error::HRESULT_S_OK;
use crate::reactor_wake::EventFdWaker;
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_abi::{
    WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, WaveFormatEx, XAUDIO2_LOOP_INFINITE, XAudio2Buffer,
    XAudio2VoiceState,
};
use crate::xaudio2_actor::{XAudio2Command, XAudio2SourceCommand};
use crate::xaudio2_buffer::QueuedAudioBuffer;
use crate::xaudio2_state::{SourceCodec, SourceVoiceState, VoiceCommonState};

pub(crate) fn duration_for_frames(frames: u64) -> Duration {
    let rate = u64::from(OUTPUT_SAMPLE_RATE_HZ);
    let whole_secs = frames / rate;
    let rem_frames = frames % rate;
    let rem_nanos = rem_frames.saturating_mul(1_000_000_000).div_ceil(rate);
    Duration::new(whole_secs, u32::try_from(rem_nanos).unwrap_or(0))
}

pub(crate) fn pump_active_at(xaudio2: &XAudio2Module, now: Instant) -> bool {
    let (rendered, has_active) = match xaudio2
        .inner
        .ask(|reply| XAudio2Command::PumpActiveVoices { now, reply })
    {
        Ok(pair) => pair,
        Err(err) => panic!("pump active voices failed: {err}"),
    };
    xaudio2.inner.submit_rendered(&rendered);
    has_active
}

pub(crate) fn start_source_at(xaudio2: &XAudio2Module, handle: u64, now: Instant) {
    match xaudio2.inner.ask(|reply| {
        XAudio2Command::Source(XAudio2SourceCommand::SetStarted {
            handle,
            started: true,
            now,
            reply,
        })
    }) {
        Ok(Ok(())) => {}
        Ok(Err(err)) | Err(err) => panic!("source start failed: {err}"),
    }
}

pub(crate) fn read_source_state_at(
    xaudio2: &XAudio2Module,
    handle: u64,
    now: Instant,
) -> XAudio2VoiceState {
    let (state, rendered) = match xaudio2
        .inner
        .ask(|reply| XAudio2Command::Source(XAudio2SourceCommand::GetState { handle, now, reply }))
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) | Err(err) => panic!("source get state failed: {err}"),
    };
    xaudio2.inner.submit_rendered(&rendered);
    state
}

pub(crate) struct TestFrameRecorder {
    submitted: ConsistentCell<Vec<(u64, Vec<f32>)>>,
    removed: ConsistentCell<Vec<u64>>,
    flush_count: AtomicUsize,
    waker: EventFdWaker,
}

impl TestFrameRecorder {
    pub(crate) fn new() -> Self {
        let waker = match EventFdWaker::new() {
            Ok(w) => w,
            Err(err) => panic!("test recorder eventfd failed: {err}"),
        };
        Self {
            submitted: ConsistentCell::new(Vec::new()),
            removed: ConsistentCell::new(Vec::new()),
            flush_count: AtomicUsize::new(0),
            waker,
        }
    }

    pub(crate) fn take_chunks(&self) -> Vec<(u64, Vec<f32>)> {
        self.submitted.modify(|cur| (Vec::new(), cur.clone()))
    }

    pub(crate) fn take_all_samples(&self) -> Vec<f32> {
        self.take_chunks()
            .into_iter()
            .flat_map(|(_, pcm)| pcm)
            .collect()
    }

    pub(crate) fn flush_count(&self) -> usize {
        self.flush_count.load(Ordering::Acquire)
    }

    pub(crate) fn wait_for_voice_nonzero(&self, voice_id: u64) -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let found = self
                .submitted
                .read()
                .iter()
                .any(|(id, pcm)| *id == voice_id && pcm.iter().any(|&s| s != 0.0));
            if found {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            if let Err(err) = self.waker.wait_until(Some(deadline)) {
                panic!("test recorder wait failed: {err}");
            }
        }
    }

    fn all_samples_for(&self, voice_id: u64) -> Vec<f32> {
        let list = self.submitted.read();
        let mut out = Vec::new();
        for (id, chunk) in list.iter() {
            if *id == voice_id {
                out.extend_from_slice(chunk);
            }
        }
        out
    }

    fn removed_voices(&self) -> Vec<u64> {
        self.removed.read().to_vec()
    }
}

impl AudioBackend for TestFrameRecorder {
    fn submit_buffer(&self, _buffer: AudioBuffer) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn flush(&self) -> Result<(), RuntimeError> {
        let prev = self.flush_count.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
        let gen_id = self.submitted.store(Vec::new());
        assert!(gen_id > 0);
        Ok(())
    }

    fn submit_voice_frames(
        &self,
        voice_id: u64,
        stereo_48k_f32: &[f32],
    ) -> Result<(), RuntimeError> {
        self.submitted.modify(|cur| {
            let mut next = cur.clone();
            next.push((voice_id, stereo_48k_f32.to_vec()));
            (next, ())
        });
        self.waker.wake();
        Ok(())
    }

    fn remove_voice(&self, voice_id: u64) -> Result<(), RuntimeError> {
        self.removed.modify(|cur| {
            let mut next = cur.clone();
            next.push(voice_id);
            (next, ())
        });
        Ok(())
    }
}

fn setup_xaudio2_voice_with_master_volume(
    xaudio2: &XAudio2Module,
    wfx: WaveFormatEx,
    master_volume: f32,
) -> u64 {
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
                &[u64::from(master_volume.to_bits()), 0],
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
    let recorder = Arc::new(TestFrameRecorder::new());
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
    let src = setup_xaudio2_voice_with_master_volume(&xaudio2, wfx, 0.5);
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
    let base = Instant::now();
    start_source_at(&xaudio2, src, base);
    assert!(!pump_active_at(&xaudio2, base + duration_for_frames(480)));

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
    assert!(recorder.removed_voices().contains(&src));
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
    let recorder = Arc::new(TestFrameRecorder::new());
    let xaudio2 = XAudio2Module::new(Arc::clone(&recorder) as Arc<dyn AudioBackend>);
    let src = setup_xaudio2_voice_with_master_volume(&xaudio2, float_mono_48k_wfx(), 1.0);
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
    let base = Instant::now();
    start_source_at(&xaudio2, src, base);
    let target = base + duration_for_frames(16);
    assert!(!pump_active_at(&xaudio2, target));
    assert_eq!(
        read_source_state_at(&xaudio2, src, target).samples_played,
        8
    );
    let rendered = recorder.all_samples_for(src);
    let left_only: Vec<f32> = rendered.iter().step_by(2).copied().collect();
    let expected = [0.1f32, 0.2, 0.3, 0.2, 0.3, 0.4, 0.5, 0.6];
    assert_eq!(left_only.len(), expected.len());
    for (got, want) in left_only.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}

#[test]
fn xaudio2_infinite_loop_exit_loop_and_frequency_ratio_work_live() {
    let recorder = Arc::new(TestFrameRecorder::new());
    let xaudio2 = XAudio2Module::new(Arc::clone(&recorder) as Arc<dyn AudioBackend>);
    let src = setup_xaudio2_voice_with_master_volume(&xaudio2, float_mono_48k_wfx(), 1.0);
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
    let base = Instant::now();
    start_source_at(&xaudio2, src, base);
    let t1 = base + duration_for_frames(20);
    assert!(pump_active_at(&xaudio2, t1));
    let inf_out = recorder.all_samples_for(src);
    let state_looping = read_source_state_at(&xaudio2, src, t1);
    assert_eq!(inf_out.len(), 40);
    assert_eq!(state_looping.samples_played, 40);
    assert_eq!(state_looping.buffers_queued, 1);

    let exit_res = xaudio2.inner.ask(|reply| {
        XAudio2Command::Source(XAudio2SourceCommand::ExitLoop {
            handle: src,
            now: t1,
            reply,
        })
    });
    assert!(matches!(exit_res, Ok(Ok(_))));
    let t2 = t1 + duration_for_frames(20);
    assert!(!pump_active_at(&xaudio2, t2));
    assert_eq!(read_source_state_at(&xaudio2, src, t2).buffers_queued, 0);
}

#[test]
fn xaudio2_source_voice_advance_clock_steps_exact_frames() {
    let common = match VoiceCommonState::new(1, 0, 2, 48_000) {
        Ok(c) => c,
        Err(err) => panic!("common state: {err}"),
    };
    let mut direct_voice = SourceVoiceState {
        common,
        format: uvr_runtime_core::AudioFormat {
            sample_rate_hz: 48_000,
            channels: 2,
            bits_per_sample: 16,
        },
        codec: SourceCodec::Pcm(uvr_audio_codec::PcmSampleFormat::I16),
        started: true,
        started_at: None,
        completed_samples: 0,
        queued_buffers: std::collections::VecDeque::from([QueuedAudioBuffer::from_decoded(
            XAudio2Buffer {
                audio_bytes: 1024 * 4,
                ..XAudio2Buffer::default()
            },
            vec![0.0f32; 1024 * 2],
            2,
        )]),
        frequency_ratio: 1.0,
        max_frequency_ratio: 2.0,
        phase_q32: 0,
    };
    let base = Instant::now();
    direct_voice.started_at = Some(base);
    direct_voice.advance_clock(base + Duration::from_millis(10), true);
    assert_eq!(
        (
            direct_voice.completed_samples,
            direct_voice.queued_buffers.len(),
        ),
        (480, 1)
    );
    direct_voice.advance_clock(base + Duration::from_millis(25), true);
    assert_eq!(
        (
            direct_voice.completed_samples,
            direct_voice.queued_buffers.len(),
        ),
        (1024, 0)
    );
}
