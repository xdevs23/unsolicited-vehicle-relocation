// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::time::Instant;

use uvr_audio_codec::resample_interleaved_f32;
use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

use crate::xaudio2_buffer::drop_finished_front;
use crate::xaudio2_filter::ResolvedFilter;
use crate::xaudio2_graph::{
    MAX_QUANTUM_FRAMES, MasterBus, RouteSource, alloc_zeroed_f32, collect_master_buses,
    emit_master_buses, finite_gain, lookup_output_matrix, route_frames_to_dest, scale_frames,
    submix_has_filter_tail, uniform_dest_rate,
};
use crate::xaudio2_mixer::{
    advance_started_at, compute_elapsed_frames, render_source_frames_raw_at_rate,
};
use crate::xaudio2_state::{VoiceCommonState, VoiceSend, XAudio2Tables};

struct BusState {
    channels: usize,
    sample_rate: u32,
    buf: Vec<f32>,
}

struct RouteBuses<'a> {
    window_frames: usize,
    default_master: Option<u64>,
    dest_rates: &'a HashMap<u64, (usize, u32)>,
    submix_buses: &'a mut HashMap<u64, BusState>,
    master_buses: &'a mut HashMap<u64, MasterBus>,
}

struct SendPayload<'a> {
    frames: &'a [f32],
    channels: usize,
    frame_count: usize,
    dst_offset: usize,
    tail_frames: usize,
    channel_volumes: &'a [f32],
    output_matrices: &'a HashMap<u64, (u32, u32, Vec<f32>)>,
    gain: f32,
}

fn route_single_send(send: &mut VoiceSend, payload: &SendPayload<'_>, buses: &mut RouteBuses<'_>) {
    let has_tail = send.use_filter && send.filter_state.has_energy();
    let effective_count = if payload.frame_count > 0 {
        payload.frame_count
    } else if has_tail {
        payload.tail_frames
    } else {
        return;
    };
    let dest = send.dest_handle;
    let src = RouteSource {
        frames: payload.frames,
        channels: payload.channels,
        frame_count: effective_count,
        dst_offset: if payload.frame_count > 0 {
            payload.dst_offset
        } else {
            0
        },
        channel_volumes: payload.channel_volumes,
        output_matrix: lookup_output_matrix(payload.output_matrices, dest),
        gain: payload.gain,
    };
    let send_filter = if send.use_filter {
        send.filter
            .and_then(ResolvedFilter::from_parameters)
            .map(|r| (r, &mut send.filter_state))
    } else {
        None
    };
    if let Some(master) = buses.master_buses.get_mut(&dest) {
        route_frames_to_dest(&src, send_filter, master.channels, &mut master.buf);
        master.touched = true;
    } else if let Some(&(dst_ch, bus_rate)) = buses.dest_rates.get(&dest) {
        let bus_len = scale_frames(buses.window_frames, OUTPUT_SAMPLE_RATE_HZ, bus_rate)
            .saturating_mul(dst_ch);
        if !buses.submix_buses.contains_key(&dest) {
            let Some(buf) = alloc_zeroed_f32(bus_len) else {
                return;
            };
            if buses.submix_buses.try_reserve(1).is_err() {
                return;
            }
            let entry = BusState {
                channels: dst_ch,
                sample_rate: bus_rate,
                buf,
            };
            buses.submix_buses.extend(std::iter::once((dest, entry)));
        }
        if let Some(bus) = buses.submix_buses.get_mut(&dest) {
            route_frames_to_dest(&src, send_filter, bus.channels, &mut bus.buf);
        }
    }
    if send.use_filter && !send.filter_state.has_energy() {
        send.filter_state.reset();
    }
}

fn route_voice_sends(
    common: &mut VoiceCommonState,
    src_frames: &[f32],
    src_ch: usize,
    src_rate: u32,
    frame_count: usize,
    dst_offset: usize,
    buses: &mut RouteBuses<'_>,
) {
    if src_ch == 0 {
        return;
    }
    let gain = finite_gain(common.volume);
    let Some(mut sends) = common.sends.take() else {
        if frame_count == 0 {
            return;
        }
        let Some(master_id) = buses.default_master else {
            return;
        };
        let Some(master) = buses.master_buses.get_mut(&master_id) else {
            return;
        };
        let src = RouteSource {
            frames: src_frames,
            channels: src_ch,
            frame_count,
            dst_offset,
            channel_volumes: &common.channel_volumes,
            output_matrix: lookup_output_matrix(&common.output_matrices, master_id),
            gain,
        };
        route_frames_to_dest(&src, None, master.channels, &mut master.buf);
        master.touched = true;
        return;
    };
    let dst_rate = sends
        .first()
        .and_then(|s| buses.dest_rates.get(&s.dest_handle))
        .map_or(src_rate, |&(_, r)| r);
    let resampled_buf;
    let (active_frames, active_count) = if src_rate != dst_rate && !src_frames.is_empty() {
        let Ok(ch_u16) = u16::try_from(src_ch) else {
            common.sends = Some(sends);
            return;
        };
        let Ok(rs) = resample_interleaved_f32(src_frames, ch_u16, src_rate, dst_rate) else {
            common.sends = Some(sends);
            return;
        };
        let count = rs.len() / src_ch;
        resampled_buf = rs;
        (resampled_buf.as_slice(), count)
    } else {
        (src_frames, frame_count)
    };
    let payload = SendPayload {
        frames: active_frames,
        channels: src_ch,
        frame_count: active_count,
        dst_offset,
        tail_frames: scale_frames(buses.window_frames, OUTPUT_SAMPLE_RATE_HZ, dst_rate),
        channel_volumes: &common.channel_volumes,
        output_matrices: &common.output_matrices,
        gain,
    };
    for send in &mut sends {
        route_single_send(send, &payload, buses);
    }
    common.sends = Some(sends);
}

fn process_submix_buses(
    tables: &mut XAudio2Tables,
    submix_order: &[(u32, u64)],
    buses: &mut RouteBuses<'_>,
    now: Instant,
) -> bool {
    let mut any_submix_tail = false;
    for &(_, submix_id) in submix_order {
        let Some(submix) = tables.submix_voices.get_mut(&submix_id) else {
            continue;
        };
        let sub_ch = usize::try_from(submix.common.channels).unwrap_or(2).max(1);
        let sub_rate = submix.common.sample_rate.max(1);
        let hot = submix_has_filter_tail(submix);
        let mut bus = match buses.submix_buses.remove(&submix_id) {
            Some(existing) => existing,
            None if hot => {
                let len = scale_frames(buses.window_frames, OUTPUT_SAMPLE_RATE_HZ, sub_rate)
                    .saturating_mul(sub_ch);
                let Some(buf) = alloc_zeroed_f32(len) else {
                    continue;
                };
                BusState {
                    channels: sub_ch,
                    sample_rate: sub_rate,
                    buf,
                }
            }
            None => continue,
        };
        let sub_frames = bus.buf.len() / bus.channels.max(1);
        let in_filter = ResolvedFilter::from_parameters(submix.common.filter);
        for f in 0..sub_frames {
            let start = f * bus.channels;
            if let Some(frame) = bus.buf.get_mut(start..start + bus.channels) {
                submix.common.filter_state.process_frame(in_filter, frame);
            }
        }
        if !submix.common.filter_state.has_energy() {
            submix.common.filter_state.reset();
        }
        route_voice_sends(
            &mut submix.common,
            &bus.buf,
            bus.channels,
            bus.sample_rate,
            sub_frames,
            0,
            buses,
        );
        let still_hot = submix_has_filter_tail(submix);
        submix.last_pumped_at = still_hot.then_some(now);
        any_submix_tail |= still_hot;
    }
    any_submix_tail
}

fn render_graph_for_sources(
    tables: &mut XAudio2Tables,
    engine_handle: u64,
    source_entries: &[(u64, usize, usize)],
    window_frames: usize,
    now: Instant,
    out_chunks: &mut Vec<(u64, Vec<f32>)>,
) -> bool {
    if window_frames == 0 {
        return false;
    }
    let default_master = tables.mastering_for_engine(engine_handle).0;
    let Some(mut table) = collect_master_buses(tables, engine_handle, window_frames) else {
        return false;
    };
    let mut submix_order: Vec<(u32, u64)> = Vec::new();
    for (&id, submix) in &tables.submix_voices {
        if submix.common.engine_handle == engine_handle {
            let ch = usize::try_from(submix.common.channels).unwrap_or(2).max(1);
            let rate = submix.common.sample_rate.max(1);
            if table.dest_rates.try_reserve(1).is_err() || submix_order.try_reserve(1).is_err() {
                return false;
            }
            submix_order.push((submix.processing_stage, id));
            table.dest_rates.extend(std::iter::once((id, (ch, rate))));
        }
    }
    submix_order.sort_unstable();

    let mut submix_buses = HashMap::new();
    let mut buses = RouteBuses {
        window_frames,
        default_master,
        dest_rates: &table.dest_rates,
        submix_buses: &mut submix_buses,
        master_buses: &mut table.masters,
    };
    let mut src_buf = Vec::new();
    for &(voice_id, offset_out, req_out) in source_entries {
        let Some(voice) = tables.source_voices.get_mut(&voice_id) else {
            continue;
        };
        if req_out == 0 || voice.queued_buffers.is_empty() {
            continue;
        }
        let dst_rate = uniform_dest_rate(&voice.common, buses.dest_rates, buses.default_master);
        let dst_req = scale_frames(req_out, OUTPUT_SAMPLE_RATE_HZ, dst_rate);
        let dst_offset = scale_frames(offset_out, OUTPUT_SAMPLE_RATE_HZ, dst_rate);
        src_buf.clear();
        let (src_ch, produced) =
            render_source_frames_raw_at_rate(voice, dst_req, dst_rate, &mut src_buf);
        route_voice_sends(
            &mut voice.common,
            &src_buf,
            src_ch,
            dst_rate,
            produced,
            dst_offset,
            &mut buses,
        );
    }

    let any_submix_tail = process_submix_buses(tables, &submix_order, &mut buses, now);
    if default_master.is_some() {
        emit_master_buses(table.masters, out_chunks);
    }
    any_submix_tail
}

pub(crate) fn pump_engine_routed_voices(
    tables: &mut XAudio2Tables,
    engine_handle: u64,
    now: Instant,
    out_chunks: &mut Vec<(u64, Vec<f32>)>,
    has_active_out: Option<&mut bool>,
) {
    let engine_running = tables.is_engine_running(engine_handle);
    let mut source_ids: Vec<u64> = tables
        .source_voices
        .iter()
        .filter(|(_, v)| v.common.engine_handle == engine_handle && v.common.sends.is_some())
        .map(|(&id, _)| id)
        .collect();
    source_ids.sort_unstable();

    let mut pending = Vec::new();
    let mut max_req: usize = 0;
    let mut has_active = false;
    for voice_id in source_ids {
        let Some(voice) = tables.source_voices.get_mut(&voice_id) else {
            continue;
        };
        if !voice.started || !engine_running {
            voice.started_at = None;
            continue;
        }
        drop_finished_front(&mut voice.queued_buffers);
        if voice.queued_buffers.is_empty() {
            voice.started_at = Some(now);
            continue;
        }
        let Some(since) = voice.started_at else {
            voice.started_at = Some(now);
            has_active = true;
            continue;
        };
        let elapsed_frames = compute_elapsed_frames(since, now);
        if elapsed_frames == 0 {
            has_active = true;
            continue;
        }
        let req = usize::try_from(elapsed_frames).unwrap_or(MAX_QUANTUM_FRAMES);
        max_req = max_req.max(req);
        pending.push((voice_id, since, req));
    }

    let mut window_frames = max_req.min(MAX_QUANTUM_FRAMES);
    if window_frames == 0 && engine_running {
        for submix in tables.submix_voices.values_mut() {
            if submix.common.engine_handle != engine_handle {
                continue;
            }
            if !submix_has_filter_tail(submix) {
                submix.last_pumped_at = None;
                continue;
            }
            if let Some(since) = submix.last_pumped_at {
                let elapsed = usize::try_from(compute_elapsed_frames(since, now))
                    .unwrap_or(MAX_QUANTUM_FRAMES);
                window_frames = window_frames.max(elapsed.min(MAX_QUANTUM_FRAMES));
            } else {
                submix.last_pumped_at = Some(now);
            }
            has_active = true;
        }
    }

    let mut source_entries = Vec::new();
    let mut snapshots = Vec::new();
    for (voice_id, since, req) in pending {
        let start_in_total = max_req.saturating_sub(req);
        if start_in_total >= window_frames {
            has_active = true;
            continue;
        }
        let frames_for_src = window_frames.saturating_sub(start_in_total).min(req);
        source_entries.push((voice_id, start_in_total, frames_for_src));
        snapshots.push((voice_id, since, frames_for_src));
    }

    has_active |= render_graph_for_sources(
        tables,
        engine_handle,
        &source_entries,
        window_frames,
        now,
        out_chunks,
    );

    for (voice_id, since, consumed) in snapshots {
        if let Some(voice) = tables.source_voices.get_mut(&voice_id) {
            if voice.queued_buffers.is_empty() {
                voice.started_at = Some(now);
            } else {
                let consumed_u64 = u64::try_from(consumed).unwrap_or(u64::MAX);
                voice.started_at = Some(advance_started_at(since, consumed_u64, now));
                if voice.started {
                    has_active = true;
                }
            }
        }
    }
    if let Some(flag) = has_active_out {
        *flag |= has_active;
    }
}
