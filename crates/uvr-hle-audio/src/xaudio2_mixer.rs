// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use uvr_audio_codec::{downmix_frame_to_stereo, sanitize_pitch_q32};
use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

use crate::xaudio2_abi::{XAUDIO2_END_OF_STREAM, XAUDIO2_LOOP_INFINITE, XAudio2Buffer};
use crate::xaudio2_state::{SourceVoiceState, XAudio2Inner, XAudio2Tables};
use crate::xaudio2_voices::VoiceKind;

const MIXER_QUANTUM: Duration = Duration::from_millis(10);
const Q32_FRAC_MASK: u64 = 0xFFFF_FFFF;

#[derive(Debug, Clone)]
pub(crate) struct QueuedAudioBuffer {
    samples: Vec<f32>,
    channels: usize,
    play_begin: usize,
    play_end: usize,
    loop_begin: usize,
    loop_end: usize,
    pub(crate) loops_remaining: u32,
    cursor: usize,
    pub(crate) context: u64,
    pub(crate) end_of_stream: bool,
}

impl QueuedAudioBuffer {
    pub(crate) fn from_decoded(xbuf: XAudio2Buffer, samples: Vec<f32>, channels: u16) -> Self {
        let ch = usize::from(channels).max(1);
        let total_frames = samples.len() / ch;
        let play_begin = usize::try_from(xbuf.play_begin)
            .unwrap_or(total_frames)
            .min(total_frames);
        let play_end = if xbuf.play_length > 0 {
            play_begin
                .saturating_add(usize::try_from(xbuf.play_length).unwrap_or(0))
                .min(total_frames)
        } else {
            total_frames
        };
        let (loop_begin, loop_end, loops_remaining) =
            if xbuf.loop_count > 0 && play_begin < play_end {
                let lb = usize::try_from(xbuf.loop_begin)
                    .unwrap_or(play_begin)
                    .clamp(play_begin, play_end);
                let le = if xbuf.loop_length > 0 {
                    lb.saturating_add(usize::try_from(xbuf.loop_length).unwrap_or(0))
                        .min(play_end)
                } else {
                    play_end
                };
                if lb < le {
                    (lb, le, xbuf.loop_count)
                } else {
                    (play_begin, play_end, 0)
                }
            } else {
                (play_begin, play_end, 0)
            };
        Self {
            samples,
            channels: ch,
            play_begin,
            play_end,
            loop_begin,
            loop_end,
            loops_remaining,
            cursor: play_begin,
            context: xbuf.context,
            end_of_stream: (xbuf.flags & XAUDIO2_END_OF_STREAM) != 0,
        }
    }

    const fn is_finished(&self) -> bool {
        self.cursor >= self.play_end
    }

    fn frame(&self, frame_idx: usize) -> Option<&[f32]> {
        let start = frame_idx.checked_mul(self.channels)?;
        let end = start.checked_add(self.channels)?;
        self.samples.get(start..end)
    }

    fn current_frame(&self) -> Option<&[f32]> {
        if self.is_finished() {
            return None;
        }
        self.frame(self.cursor)
    }

    fn first_playable_frame(&self) -> Option<&[f32]> {
        if self.play_begin >= self.play_end {
            return None;
        }
        self.frame(self.play_begin)
    }

    fn peek_next_frame(&self) -> Option<&[f32]> {
        let next = self.cursor.saturating_add(1);
        if self.loops_remaining > 0 && next >= self.loop_end {
            return self.frame(self.loop_begin);
        }
        if next < self.play_end {
            return self.frame(next);
        }
        None
    }

    fn advance_one_frame(&mut self) -> bool {
        self.cursor = self.cursor.saturating_add(1);
        if self.loops_remaining > 0 && self.cursor >= self.loop_end {
            if self.loops_remaining != XAUDIO2_LOOP_INFINITE {
                self.loops_remaining -= 1;
            }
            self.cursor = self.loop_begin;
            return false;
        }
        self.cursor >= self.play_end
    }
}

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
        let mut routed_vec = if dst_ch > routed.len() {
            vec![0.0f32; dst_ch]
        } else {
            Vec::new()
        };
        let dst_slice: &mut [f32] = if dst_ch > routed.len() {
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

fn compute_step_q32(sample_rate_hz: u32, frequency_ratio: f32) -> u64 {
    let ratio_q32 = sanitize_pitch_q32(frequency_ratio);
    let step = (u128::from(sample_rate_hz.max(1)) * u128::from(ratio_q32))
        / u128::from(OUTPUT_SAMPLE_RATE_HZ);
    u64::try_from(step).unwrap_or(u64::MAX).max(1)
}

fn drop_finished_front(queue: &mut VecDeque<QueuedAudioBuffer>) {
    while queue.front().is_some_and(QueuedAudioBuffer::is_finished) {
        drop(queue.pop_front());
    }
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
    let step_q32 = compute_step_q32(voice.common.sample_rate, voice.frequency_ratio);
    let in_filter = crate::xaudio2_filter::ResolvedFilter::from_parameters(voice.common.filter);
    let out_filter =
        crate::xaudio2_filter::ResolvedFilter::from_parameters(voice.common.output_filter);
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

    out_stereo.reserve(output_frames.saturating_mul(2));
    let mut interp_stack = [0.0f32; 8];
    let mut interp_vec = Vec::new();

    for _ in 0..output_frames {
        drop_finished_front(&mut voice.queued_buffers);
        let Some(front) = voice.queued_buffers.front() else {
            break;
        };
        let Some(curr) = front.current_frame() else {
            drop(voice.queued_buffers.pop_front());
            continue;
        };
        let next = front
            .peek_next_frame()
            .or_else(|| {
                voice
                    .queued_buffers
                    .get(1)
                    .and_then(QueuedAudioBuffer::first_playable_frame)
            })
            .filter(|n| n.len() == curr.len())
            .unwrap_or(curr);

        let frac_u16 = u16::try_from((voice.phase_q32 >> 16) & 0xFFFF).unwrap_or(0);
        let frac = f32::from(frac_u16) / 65_536.0;
        let ch = curr.len();
        let frame_buf: &mut [f32] = if ch <= interp_stack.len() {
            &mut interp_stack[..ch]
        } else {
            interp_vec.resize(ch, 0.0);
            &mut interp_vec[..ch]
        };
        for c in 0..ch {
            let s0 = curr[c];
            let s1 = next[c];
            frame_buf[c] = s0 + (s1 - s0) * frac;
        }
        voice
            .common
            .filter_state
            .process_frame(in_filter, frame_buf);
        let (left, right) = mix_frame_to_stereo(
            frame_buf,
            &voice.common.channel_volumes,
            matrix_entry,
            total_gain,
        );
        let mut stereo_frame = [left, right];
        voice
            .common
            .output_filter_state
            .process_frame(out_filter, &mut stereo_frame);
        out_stereo.push(stereo_frame[0]);
        out_stereo.push(stereo_frame[1]);

        voice.phase_q32 = voice.phase_q32.saturating_add(step_q32);
        let whole = usize::try_from(voice.phase_q32 >> 32).unwrap_or(0);
        voice.phase_q32 &= Q32_FRAC_MASK;

        for _ in 0..whole {
            let Some(active) = voice.queued_buffers.front_mut() else {
                break;
            };
            voice.completed_samples = voice.completed_samples.saturating_add(1);
            if active.advance_one_frame() {
                drop(voice.queued_buffers.pop_front());
            }
        }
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
    let out_rate = u64::from(OUTPUT_SAMPLE_RATE_HZ);
    let elapsed = now.saturating_duration_since(since);
    let whole_frames = elapsed.as_secs().saturating_mul(out_rate);
    let subsec_frames = u64::from(elapsed.subsec_nanos()).saturating_mul(out_rate) / 1_000_000_000;
    let total_out_frames = whole_frames.saturating_add(subsec_frames);
    if total_out_frames == 0 {
        return;
    }
    let render_count = usize::try_from(total_out_frames).unwrap_or(usize::MAX);
    render_voice_frames(
        voice,
        render_count,
        mastering_gain,
        mastering_handle,
        out_stereo,
    );
    if voice.queued_buffers.is_empty() {
        voice.started_at = Some(now);
    } else {
        let whole_secs = total_out_frames / out_rate;
        let rem_nanos = (total_out_frames % out_rate).saturating_mul(1_000_000_000) / out_rate;
        let step = Duration::from_secs(whole_secs).saturating_add(Duration::from_nanos(rem_nanos));
        voice.started_at = Some(match since.checked_add(step) {
            Some(advanced) => advanced.min(now),
            None => now,
        });
    }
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
            let Some(engine_handle) = tables
                .source_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return;
            };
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
            if !stereo.is_empty() {
                out.push((handle, stereo));
            }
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
                if voice.common.engine_handle != engine_handle {
                    continue;
                }
                let mut stereo = Vec::new();
                advance_voice_at(voice, now, true, master_gain, master_handle, &mut stereo);
                if !stereo.is_empty() {
                    out.push((voice_id, stereo));
                }
            }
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
