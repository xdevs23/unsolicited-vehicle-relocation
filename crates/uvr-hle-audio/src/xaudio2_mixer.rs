// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use uvr_audio_codec::{downmix_frame_to_stereo, ratio_to_q32_clamped};
use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

pub(crate) use crate::xaudio2_buffer::QueuedAudioBuffer;
use crate::xaudio2_buffer::drop_finished_front;
use crate::xaudio2_graph::MAX_QUANTUM_FRAMES;
use crate::xaudio2_routing::pump_engine_routed_voices;
use crate::xaudio2_state::{SourceVoiceState, XAudio2Inner, XAudio2Tables};
use crate::xaudio2_voices::VoiceKind;

const MIXER_QUANTUM: Duration = Duration::from_millis(10);
const Q32_ONE: u64 = 1u64 << 32;
const Q32_FRAC_MASK: u64 = 0xFFFF_FFFF;
const Q32_MIN_FREQ_RATIO: u64 = Q32_ONE / 1024;
const Q32_MAX_FREQ_RATIO: u64 = Q32_ONE * 1024;

fn mix_frame_to_stereo(
    frame: &[f32],
    channel_volumes: &[f32],
    output_matrix: Option<(usize, usize, &[f32])>,
    total_gain: f32,
) -> (f32, f32) {
    let gain = if total_gain.is_finite() {
        total_gain
    } else {
        0.0
    };
    if let Some((src_ch, dst_ch, matrix)) = output_matrix
        && src_ch == frame.len()
        && dst_ch > 0
        && matrix.len() == src_ch.saturating_mul(dst_ch)
    {
        let mut routed = [0.0f32; 8];
        let mut routed_vec = Vec::new();
        let dst_slice: &mut [f32] = if dst_ch > routed.len() {
            if routed_vec.try_reserve_exact(dst_ch).is_err() {
                return (0.0, 0.0);
            }
            routed_vec.resize(dst_ch, 0.0);
            &mut routed_vec[..dst_ch]
        } else {
            &mut routed[..dst_ch]
        };
        for (d, dst_slot) in dst_slice.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let row = d * src_ch;
            for (s, &raw) in frame.iter().enumerate() {
                let ch_vol = channel_volumes.get(s).copied().unwrap_or(1.0);
                let safe_vol = if ch_vol.is_finite() { ch_vol } else { 0.0 };
                let coeff = matrix[row + s];
                let safe_coeff = if coeff.is_finite() { coeff } else { 0.0 };
                if raw.is_finite() {
                    sum += raw * safe_vol * safe_coeff;
                }
            }
            *dst_slot = sum;
        }
        let (left, right) = downmix_frame_to_stereo(dst_slice, &[]);
        return (left * gain, right * gain);
    }
    let (left, right) = downmix_frame_to_stereo(frame, channel_volumes);
    (left * gain, right * gain)
}

fn compute_step_q32_for_rate(sample_rate_hz: u32, frequency_ratio: f32, dst_rate_hz: u32) -> u64 {
    let ratio_q32 = ratio_to_q32_clamped(frequency_ratio, Q32_MIN_FREQ_RATIO, Q32_MAX_FREQ_RATIO);
    let step = (u128::from(sample_rate_hz.max(1)) * u128::from(ratio_q32))
        / u128::from(dst_rate_hz.max(1));
    u64::try_from(step).unwrap_or(u64::MAX).max(1)
}

pub(crate) fn compute_elapsed_frames(since: Instant, now: Instant) -> u64 {
    let out_rate = u64::from(OUTPUT_SAMPLE_RATE_HZ);
    let elapsed = now.saturating_duration_since(since);
    let whole_frames = elapsed.as_secs().saturating_mul(out_rate);
    let subsec_frames = u64::from(elapsed.subsec_nanos()).saturating_mul(out_rate) / 1_000_000_000;
    whole_frames.saturating_add(subsec_frames)
}

pub(crate) fn advance_started_at(since: Instant, total_out_frames: u64, now: Instant) -> Instant {
    let out_rate = u64::from(OUTPUT_SAMPLE_RATE_HZ);
    let whole_secs = total_out_frames / out_rate;
    let rem_nanos = (total_out_frames % out_rate).saturating_mul(1_000_000_000) / out_rate;
    let step = Duration::from_secs(whole_secs).saturating_add(Duration::from_nanos(rem_nanos));
    match since.checked_add(step) {
        Some(advanced) => advanced.min(now),
        None => now,
    }
}

struct InterpScratch<'a> {
    stack: &'a mut [f32; 8],
    heap: &'a mut Vec<f32>,
}

fn step_and_interpolate(
    queued_buffers: &mut std::collections::VecDeque<QueuedAudioBuffer>,
    phase_q32: &mut u64,
    completed_samples: &mut u64,
    filter_state: &mut crate::xaudio2_filter::VoiceFilterState,
    step_q32: u64,
    in_filter: Option<crate::xaudio2_filter::ResolvedFilter>,
    scratch: &mut InterpScratch<'_>,
) -> Option<usize> {
    drop_finished_front(queued_buffers);
    let front = queued_buffers.front()?;
    let curr = front.current_frame()?;
    let next = front
        .peek_next_frame()
        .or_else(|| {
            queued_buffers
                .get(1)
                .and_then(QueuedAudioBuffer::first_playable_frame)
        })
        .filter(|n| n.len() == curr.len())
        .unwrap_or(curr);

    let frac_u16 = u16::try_from((*phase_q32 >> 16) & 0xFFFF).unwrap_or(0);
    let frac = f32::from(frac_u16) / 65_536.0;
    let ch = curr.len();
    let frame_buf: &mut [f32] = if ch <= scratch.stack.len() {
        &mut scratch.stack[..ch]
    } else {
        scratch.heap.clear();
        scratch.heap.try_reserve_exact(ch).ok()?;
        scratch.heap.resize(ch, 0.0);
        &mut scratch.heap[..ch]
    };
    for c in 0..ch {
        let s0 = curr[c];
        let s1 = next[c];
        frame_buf[c] = s0 + (s1 - s0) * frac;
    }
    filter_state.process_frame(in_filter, frame_buf);

    *phase_q32 = phase_q32.saturating_add(step_q32);
    let whole = usize::try_from(*phase_q32 >> 32).unwrap_or(0);
    *phase_q32 &= Q32_FRAC_MASK;
    for _ in 0..whole {
        let Some(active) = queued_buffers.front_mut() else {
            break;
        };
        *completed_samples = completed_samples.saturating_add(1);
        if active.advance_one_frame() {
            drop(queued_buffers.pop_front());
        }
    }
    Some(ch)
}

pub(crate) fn render_source_frames_raw_at_rate(
    voice: &mut SourceVoiceState,
    output_frames: usize,
    dst_rate_hz: u32,
    out_frames: &mut Vec<f32>,
) -> (usize, usize) {
    let ch_hint = usize::try_from(voice.common.channels).unwrap_or(1).max(1);
    if output_frames == 0 || voice.queued_buffers.is_empty() {
        return (ch_hint, 0);
    }
    let step_q32 =
        compute_step_q32_for_rate(voice.common.sample_rate, voice.frequency_ratio, dst_rate_hz);
    let in_filter = crate::xaudio2_filter::ResolvedFilter::from_parameters(voice.common.filter);
    if out_frames
        .try_reserve_exact(output_frames.saturating_mul(ch_hint))
        .is_err()
    {
        return (ch_hint, 0);
    }
    let mut interp_stack = [0.0f32; 8];
    let mut interp_vec = Vec::new();
    let mut scratch = InterpScratch {
        stack: &mut interp_stack,
        heap: &mut interp_vec,
    };
    let mut produced = 0usize;
    let mut src_ch = ch_hint;
    for _ in 0..output_frames {
        let Some(ch) = step_and_interpolate(
            &mut voice.queued_buffers,
            &mut voice.phase_q32,
            &mut voice.completed_samples,
            &mut voice.common.filter_state,
            step_q32,
            in_filter,
            &mut scratch,
        ) else {
            break;
        };
        src_ch = ch;
        let frame_buf: &[f32] = if ch <= scratch.stack.len() {
            &scratch.stack[..ch]
        } else {
            &scratch.heap[..ch]
        };
        out_frames.extend_from_slice(frame_buf);
        produced += 1;
    }
    drop_finished_front(&mut voice.queued_buffers);
    (src_ch, produced)
}

pub(crate) fn render_voice_frames(
    voice: &mut SourceVoiceState,
    output_frames: usize,
    mastering_gain: f32,
    mastering_handle: Option<u64>,
    out_stereo: &mut Vec<f32>,
) {
    if output_frames == 0 || voice.queued_buffers.is_empty() {
        return;
    }
    let step_q32 = compute_step_q32_for_rate(
        voice.common.sample_rate,
        voice.frequency_ratio,
        OUTPUT_SAMPLE_RATE_HZ,
    );
    let in_filter = crate::xaudio2_filter::ResolvedFilter::from_parameters(voice.common.filter);
    let voice_gain = if voice.common.volume.is_finite() {
        voice.common.volume
    } else {
        1.0
    };
    let safe_master = if mastering_gain.is_finite() {
        mastering_gain
    } else {
        1.0
    };
    let total_gain = voice_gain * safe_master;
    let matrix_entry = mastering_handle
        .and_then(|h| voice.common.output_matrices.get(&h))
        .or_else(|| voice.common.output_matrices.get(&0))
        .and_then(|(s, d, m)| {
            let src = usize::try_from(*s).ok()?;
            let dst = usize::try_from(*d).ok()?;
            Some((src, dst, m.as_slice()))
        });

    if out_stereo
        .try_reserve_exact(output_frames.saturating_mul(2))
        .is_err()
    {
        return;
    }
    let mut interp_stack = [0.0f32; 8];
    let mut interp_vec = Vec::new();
    let mut scratch = InterpScratch {
        stack: &mut interp_stack,
        heap: &mut interp_vec,
    };
    for _ in 0..output_frames {
        let Some(ch) = step_and_interpolate(
            &mut voice.queued_buffers,
            &mut voice.phase_q32,
            &mut voice.completed_samples,
            &mut voice.common.filter_state,
            step_q32,
            in_filter,
            &mut scratch,
        ) else {
            break;
        };
        let frame_buf: &[f32] = if ch <= scratch.stack.len() {
            &scratch.stack[..ch]
        } else {
            &scratch.heap[..ch]
        };
        let (left, right) = mix_frame_to_stereo(
            frame_buf,
            &voice.common.channel_volumes,
            matrix_entry,
            total_gain,
        );
        out_stereo.push(left);
        out_stereo.push(right);
    }
    drop_finished_front(&mut voice.queued_buffers);
}

pub(crate) fn advance_voice_at(
    voice: &mut SourceVoiceState,
    now: Instant,
    engine_running: bool,
    mastering_gain: f32,
    mastering_handle: Option<u64>,
    out_stereo: &mut Vec<f32>,
) {
    if !voice.started || !engine_running {
        voice.started_at = None;
        return;
    }
    drop_finished_front(&mut voice.queued_buffers);
    if voice.queued_buffers.is_empty() {
        voice.started_at = Some(now);
        return;
    }
    let Some(since) = voice.started_at else {
        voice.started_at = Some(now);
        return;
    };
    let total_out_frames = compute_elapsed_frames(since, now);
    if total_out_frames == 0 {
        return;
    }
    let render_count = usize::try_from(total_out_frames)
        .unwrap_or(MAX_QUANTUM_FRAMES)
        .min(MAX_QUANTUM_FRAMES);
    render_voice_frames(
        voice,
        render_count,
        mastering_gain,
        mastering_handle,
        out_stereo,
    );
    voice.started_at = Some(if voice.queued_buffers.is_empty() {
        now
    } else {
        let rendered_u64 = u64::try_from(render_count).unwrap_or(u64::MAX);
        advance_started_at(since, rendered_u64, now)
    });
}

pub(crate) fn pump_affected_voices(
    tables: &mut XAudio2Tables,
    kind: VoiceKind,
    handle: u64,
    now: Instant,
    out: &mut Vec<(u64, Vec<f32>)>,
) {
    match kind {
        VoiceKind::Source => {
            let Some((engine_handle, has_sends)) = tables
                .source_voices
                .get(&handle)
                .map(|v| (v.common.engine_handle, v.common.sends.is_some()))
            else {
                return;
            };
            if has_sends {
                pump_engine_routed_voices(tables, engine_handle, now, out, None);
                return;
            }
            let engine_running = tables.is_engine_running(engine_handle);
            let (master_handle, master_gain) = tables.mastering_for_engine(engine_handle);
            let Some(voice) = tables.source_voices.get_mut(&handle) else {
                return;
            };
            let mut stereo = Vec::new();
            advance_voice_at(
                voice,
                now,
                engine_running,
                master_gain,
                master_handle,
                &mut stereo,
            );
            if master_handle.is_some() && !stereo.is_empty() {
                out.push((handle, stereo));
            }
        }
        VoiceKind::Submix => {
            let Some(engine_handle) = tables
                .submix_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return;
            };
            pump_engine_routed_voices(tables, engine_handle, now, out, None);
        }
        VoiceKind::Mastering => {
            let Some(engine_handle) = tables
                .mastering_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return;
            };
            if !tables.is_engine_running(engine_handle) {
                return;
            }
            let (master_handle, master_gain) = tables.mastering_for_engine(engine_handle);
            for (&voice_id, voice) in &mut tables.source_voices {
                if voice.common.engine_handle != engine_handle || voice.common.sends.is_some() {
                    continue;
                }
                let mut stereo = Vec::new();
                advance_voice_at(voice, now, true, master_gain, master_handle, &mut stereo);
                if master_handle.is_some() && !stereo.is_empty() {
                    out.push((voice_id, stereo));
                }
            }
            pump_engine_routed_voices(tables, engine_handle, now, out, None);
        }
    }
}

pub(crate) struct MixerThread {
    stop: Arc<AtomicBool>,
    wake: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl MixerThread {
    pub(crate) fn spawn(inner: Weak<XAudio2Inner>) -> Option<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new((Mutex::new(false), Condvar::new()));
        let thread_stop = Arc::clone(&stop);
        let thread_wake = Arc::clone(&wake);
        let handle = thread::Builder::new()
            .name(String::from("uvr-xaudio2-mix"))
            .spawn(move || run_mixer_loop(&inner, &thread_stop, &thread_wake))
            .ok()?;
        Some(Self {
            stop,
            wake,
            handle: Some(handle),
        })
    }

    pub(crate) fn notify(&self) {
        if let Ok(mut pending) = self.wake.0.lock() {
            *pending = true;
            self.wake.1.notify_one();
        }
    }

    pub(crate) fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Ok(mut pending) = self.wake.0.lock() {
            *pending = true;
            self.wake.1.notify_all();
        }
        if let Some(join) = self.handle.take()
            && join.join().is_err()
        {
            eprintln!("uvr-hle-audio: xaudio2 mixer thread panicked");
        }
    }
}

impl Drop for MixerThread {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn run_mixer_loop(
    weak_inner: &Weak<XAudio2Inner>,
    stop: &AtomicBool,
    wake: &(Mutex<bool>, Condvar),
) {
    while !stop.load(Ordering::Acquire) {
        let Some(inner) = weak_inner.upgrade() else {
            break;
        };
        let has_active = inner.pump_active_voices(Instant::now());
        drop(inner);
        let Ok(mut pending) = wake.0.lock() else {
            break;
        };
        if stop.load(Ordering::Acquire) {
            break;
        }
        if *pending {
            *pending = false;
            continue;
        }
        if has_active {
            match wake.1.wait_timeout(pending, MIXER_QUANTUM) {
                Ok((mut guard, _)) => *guard = false,
                Err(_) => break,
            }
        } else {
            match wake.1.wait(pending) {
                Ok(mut guard) => *guard = false,
                Err(_) => break,
            }
        }
    }
}
