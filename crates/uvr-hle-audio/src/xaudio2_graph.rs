// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_audio_codec::{downmix_frame_to_stereo, resample_interleaved_f32};
use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

use crate::error::{HRESULT_E_OUTOFMEMORY, XAUDIO2_E_INVALID_CALL};
use crate::xaudio2_filter::{ResolvedFilter, VoiceFilterState};
use crate::xaudio2_state::{SubmixVoiceState, VoiceCommonState, VoiceSend, XAudio2Tables};

pub(crate) const MAX_QUANTUM_FRAMES: usize = 4_800;

pub(crate) struct MasterBus {
    pub(crate) channels: usize,
    pub(crate) sample_rate: u32,
    pub(crate) volume: f32,
    pub(crate) channel_volumes: Vec<f32>,
    pub(crate) buf: Vec<f32>,
    pub(crate) touched: bool,
}

pub(crate) struct MasterBusTable {
    pub(crate) masters: HashMap<u64, MasterBus>,
    pub(crate) dest_rates: HashMap<u64, (usize, u32)>,
}

pub(crate) fn collect_master_buses(
    tables: &XAudio2Tables,
    engine_handle: u64,
    window_frames: usize,
) -> Option<MasterBusTable> {
    let mut masters = HashMap::new();
    let mut dest_rates = HashMap::new();
    for (&h, m) in &tables.mastering_voices {
        if m.common.engine_handle != engine_handle {
            continue;
        }
        let ch = usize::try_from(m.common.channels).unwrap_or(2).max(1);
        let rate = m.common.sample_rate.max(1);
        let bus_frames = scale_frames(window_frames, OUTPUT_SAMPLE_RATE_HZ, rate);
        let buf = alloc_zeroed_f32(bus_frames.saturating_mul(ch))?;
        if masters.try_reserve(1).is_err() || dest_rates.try_reserve(1).is_err() {
            return None;
        }
        let master = MasterBus {
            channels: ch,
            sample_rate: rate,
            volume: finite_gain(m.common.volume),
            channel_volumes: m.common.channel_volumes.clone(),
            buf,
            touched: false,
        };
        masters.extend(std::iter::once((h, master)));
        dest_rates.extend(std::iter::once((h, (ch, rate))));
    }
    Some(MasterBusTable {
        masters,
        dest_rates,
    })
}

pub(crate) fn emit_master_buses(
    mut master_buses: HashMap<u64, MasterBus>,
    out_chunks: &mut Vec<(u64, Vec<f32>)>,
) {
    let mut master_ids: Vec<u64> = master_buses.keys().copied().collect();
    master_ids.sort_unstable();
    for master_id in master_ids {
        let Some(master) = master_buses.remove(&master_id) else {
            continue;
        };
        if !master.touched {
            continue;
        }
        let m_frames = master.buf.len() / master.channels.max(1);
        let mut stereo = Vec::new();
        if stereo
            .try_reserve_exact(m_frames.saturating_mul(2))
            .is_err()
        {
            continue;
        }
        for f in 0..m_frames {
            let start = f * master.channels;
            let Some(frame) = master.buf.get(start..start + master.channels) else {
                break;
            };
            let (left, right) = downmix_frame_to_stereo(frame, &master.channel_volumes);
            stereo.push(left * master.volume);
            stereo.push(right * master.volume);
        }
        let final_stereo = if master.sample_rate != OUTPUT_SAMPLE_RATE_HZ && !stereo.is_empty() {
            match resample_interleaved_f32(&stereo, 2, master.sample_rate, OUTPUT_SAMPLE_RATE_HZ) {
                Ok(rs) => rs,
                Err(_) => continue,
            }
        } else {
            stereo
        };
        if !final_stereo.is_empty() && final_stereo.iter().any(|&s| s != 0.0) {
            out_chunks.push((master_id, final_stereo));
        }
    }
}

pub(crate) fn finite_gain(value: f32) -> f32 {
    if value.is_finite() { value } else { 1.0 }
}

pub(crate) fn scale_frames(frames: usize, src_rate: u32, dst_rate: u32) -> usize {
    if src_rate == dst_rate || frames == 0 {
        return frames;
    }
    let num = u128::from(u64::try_from(frames).unwrap_or(u64::MAX)) * u128::from(dst_rate.max(1));
    let den = u128::from(src_rate.max(1));
    usize::try_from((num / den).max(1)).unwrap_or(MAX_QUANTUM_FRAMES)
}

pub(crate) fn alloc_zeroed_f32(len: usize) -> Option<Vec<f32>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, 0.0);
    Some(buf)
}

pub(crate) struct RouteSource<'a> {
    pub(crate) frames: &'a [f32],
    pub(crate) channels: usize,
    pub(crate) frame_count: usize,
    pub(crate) dst_offset: usize,
    pub(crate) channel_volumes: &'a [f32],
    pub(crate) output_matrix: Option<(usize, usize, &'a [f32])>,
    pub(crate) gain: f32,
}

pub(crate) fn route_frames_to_dest(
    src: &RouteSource<'_>,
    mut send_filter: Option<(ResolvedFilter, &mut VoiceFilterState)>,
    dst_ch: usize,
    dst_bus: &mut [f32],
) {
    let mut tmp_stack = [0.0f32; 8];
    let mut tmp_vec = Vec::new();
    let max_dst_frames = dst_bus.len() / dst_ch.max(1);
    let end_frame = src
        .dst_offset
        .saturating_add(src.frame_count)
        .min(max_dst_frames);
    let zero_stack = [0.0f32; 8];
    let mut zero_vec = Vec::new();
    for dst_f in src.dst_offset..end_frame {
        let f = dst_f - src.dst_offset;
        let src_start = f * src.channels;
        let dst_start = dst_f * dst_ch;
        let src_frame: &[f32] = match src.frames.get(src_start..src_start + src.channels) {
            Some(slice) => slice,
            None if send_filter.is_some() => {
                if src.channels <= zero_stack.len() {
                    &zero_stack[..src.channels]
                } else {
                    if zero_vec.len() != src.channels {
                        let Some(z) = alloc_zeroed_f32(src.channels) else {
                            break;
                        };
                        zero_vec = z;
                    }
                    &zero_vec[..src.channels]
                }
            }
            None => break,
        };
        let Some(dst_frame) = dst_bus.get_mut(dst_start..dst_start + dst_ch) else {
            break;
        };
        if let Some((resolved, filter_state)) = &mut send_filter {
            let tmp: &mut [f32] = if dst_ch <= tmp_stack.len() {
                tmp_stack[..dst_ch].fill(0.0);
                &mut tmp_stack[..dst_ch]
            } else {
                tmp_vec.clear();
                if tmp_vec.try_reserve_exact(dst_ch).is_err() {
                    break;
                }
                tmp_vec.resize(dst_ch, 0.0);
                &mut tmp_vec[..dst_ch]
            };
            mix_frame_to_channels(
                src_frame,
                src.channel_volumes,
                src.output_matrix,
                src.gain,
                tmp,
            );
            filter_state.process_frame(Some(*resolved), tmp);
            for (dst_slot, &val) in dst_frame.iter_mut().zip(tmp.iter()) {
                *dst_slot += val;
            }
        } else {
            mix_frame_to_channels(
                src_frame,
                src.channel_volumes,
                src.output_matrix,
                src.gain,
                dst_frame,
            );
        }
    }
}

fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

pub(crate) fn submix_has_filter_tail(submix: &SubmixVoiceState) -> bool {
    submix.common.filter_state.has_energy()
        || submix.common.sends.as_deref().is_some_and(|s| {
            s.iter()
                .any(|send| send.use_filter && send.filter_state.has_energy())
        })
}

pub(crate) fn max_destination_voices(tables: &XAudio2Tables, engine_handle: u64) -> usize {
    tables
        .mastering_voices
        .values()
        .filter(|v| v.common.engine_handle == engine_handle)
        .count()
        .saturating_add(
            tables
                .submix_voices
                .values()
                .filter(|v| v.common.engine_handle == engine_handle)
                .count(),
        )
}

pub(crate) fn has_live_sender_to(tables: &XAudio2Tables, dest_handle: u64) -> bool {
    let default_master_engine = tables
        .mastering_voices
        .get(&dest_handle)
        .map(|m| m.common.engine_handle)
        .filter(|&eng| tables.mastering_for_engine(eng).0 == Some(dest_handle));
    let has_sender = |common: &VoiceCommonState| match &common.sends {
        Some(sends) => sends.iter().any(|s| s.dest_handle == dest_handle),
        None => default_master_engine == Some(common.engine_handle),
    };
    tables.source_voices.values().any(|v| has_sender(&v.common))
        || tables.submix_voices.values().any(|v| has_sender(&v.common))
}

pub(crate) fn validate_and_build_sends(
    tables: &XAudio2Tables,
    engine_handle: u64,
    self_handle: Option<u64>,
    self_stage: Option<u32>,
    raw_sends: Option<Vec<(u64, bool)>>,
) -> Result<Option<Vec<VoiceSend>>, u64> {
    let Some(entries) = raw_sends else {
        return Ok(None);
    };
    let mut seen = HashSet::new();
    if seen.try_reserve(entries.len()).is_err() {
        return Err(HRESULT_E_OUTOFMEMORY);
    }
    let mut built = Vec::new();
    if built.try_reserve_exact(entries.len()).is_err() {
        return Err(HRESULT_E_OUTOFMEMORY);
    }
    let mut expected_rate: Option<u32> = None;
    for (dest_handle, use_filter) in entries {
        if self_handle == Some(dest_handle) || !seen.insert(dest_handle) {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        let dest_rate = if let Some(master) = tables.mastering_voices.get(&dest_handle) {
            if master.common.engine_handle != engine_handle {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
            master.common.sample_rate
        } else if let Some(submix) = tables.submix_voices.get(&dest_handle) {
            if submix.common.engine_handle != engine_handle {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
            if let Some(my_stage) = self_stage
                && submix.processing_stage <= my_stage
            {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
            submix.common.sample_rate
        } else {
            return Err(XAUDIO2_E_INVALID_CALL);
        };
        if let Some(rate) = expected_rate
            && rate != dest_rate
        {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        expected_rate = Some(dest_rate);
        built.push(VoiceSend::new(dest_handle, use_filter));
    }
    Ok(Some(built))
}

pub(crate) fn apply_voice_sends(
    common: &mut VoiceCommonState,
    mut built_sends: Option<Vec<VoiceSend>>,
    default_master: Option<u64>,
) {
    if let Some(new_sends) = built_sends.as_mut() {
        if let Some(old_sends) = common.sends.take() {
            for send in new_sends.iter_mut() {
                if send.use_filter
                    && let Some(prev) = old_sends
                        .iter()
                        .find(|s| s.dest_handle == send.dest_handle && s.use_filter)
                {
                    send.filter = prev.filter;
                    send.filter_state = prev.filter_state.clone();
                }
            }
        }
        common
            .output_matrices
            .retain(|&dest, _| new_sends.iter().any(|s| s.dest_handle == dest));
    } else {
        common
            .output_matrices
            .retain(|&dest, _| dest == 0 || default_master == Some(dest));
    }
    common.sends = built_sends;
}

pub(crate) fn mix_frame_to_channels(
    frame: &[f32],
    channel_volumes: &[f32],
    output_matrix: Option<(usize, usize, &[f32])>,
    gain: f32,
    dst: &mut [f32],
) {
    let safe_gain = finite_or_zero(gain);
    if dst.is_empty() || frame.is_empty() {
        return;
    }
    if let Some((src_ch, dst_ch, matrix)) = output_matrix
        && src_ch == frame.len()
        && dst_ch == dst.len()
        && matrix.len() == src_ch.saturating_mul(dst_ch)
    {
        for (d, dst_slot) in dst.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let row = d * src_ch;
            for (s, &raw) in frame.iter().enumerate() {
                let ch_vol = finite_or_zero(channel_volumes.get(s).copied().unwrap_or(1.0));
                let coeff = finite_or_zero(matrix[row + s]);
                sum += finite_or_zero(raw) * ch_vol * coeff;
            }
            *dst_slot += sum * safe_gain;
        }
        return;
    }
    if frame.len() == dst.len() {
        for (c, (&raw, dst_slot)) in frame.iter().zip(dst.iter_mut()).enumerate() {
            let ch_vol = finite_or_zero(channel_volumes.get(c).copied().unwrap_or(1.0));
            *dst_slot += finite_or_zero(raw) * ch_vol * safe_gain;
        }
    } else if dst.len() == 2 {
        let (left, right) = downmix_frame_to_stereo(frame, channel_volumes);
        dst[0] += left * safe_gain;
        dst[1] += right * safe_gain;
    } else if dst.len() == 1 {
        let mut sum = 0.0f32;
        let mut count = 0.0f32;
        for (c, &raw) in frame.iter().enumerate() {
            let ch_vol = finite_or_zero(channel_volumes.get(c).copied().unwrap_or(1.0));
            sum += finite_or_zero(raw) * ch_vol;
            count += 1.0;
        }
        dst[0] += (sum / count) * safe_gain;
    } else if frame.len() == 1 {
        let ch_vol = finite_or_zero(channel_volumes.first().copied().unwrap_or(1.0));
        let mono = finite_or_zero(frame[0]) * ch_vol * safe_gain;
        for dst_slot in dst.iter_mut() {
            *dst_slot += mono;
        }
    } else if frame.len() < dst.len() {
        for (c, &raw) in frame.iter().enumerate() {
            let ch_vol = finite_or_zero(channel_volumes.get(c).copied().unwrap_or(1.0));
            dst[c] += finite_or_zero(raw) * ch_vol * safe_gain;
        }
    } else {
        let dst_len = dst.len();
        for (c, &raw) in frame.iter().enumerate() {
            let ch_vol = finite_or_zero(channel_volumes.get(c).copied().unwrap_or(1.0));
            dst[c % dst_len] += finite_or_zero(raw) * ch_vol * safe_gain;
        }
    }
}

pub(crate) fn lookup_output_matrix(
    matrices: &HashMap<u64, (u32, u32, Vec<f32>)>,
    dest_handle: u64,
) -> Option<(usize, usize, &[f32])> {
    matrices
        .get(&dest_handle)
        .or_else(|| matrices.get(&0))
        .and_then(|(s, d, m)| {
            let src = usize::try_from(*s).ok()?;
            let dst = usize::try_from(*d).ok()?;
            Some((src, dst, m.as_slice()))
        })
}

pub(crate) fn uniform_dest_rate(
    common: &VoiceCommonState,
    dest_rates: &HashMap<u64, (usize, u32)>,
    default_master: Option<u64>,
) -> u32 {
    if let Some(sends) = &common.sends {
        return sends
            .first()
            .and_then(|s| dest_rates.get(&s.dest_handle))
            .map_or(OUTPUT_SAMPLE_RATE_HZ, |&(_, r)| r);
    }
    default_master
        .and_then(|m| dest_rates.get(&m))
        .map_or(OUTPUT_SAMPLE_RATE_HZ, |&(_, r)| r)
}
