// SPDX-License-Identifier: MIT

use std::ops::Range;

use uvr_audio_codec::{OpusStreamDecoder, PitchResampler};
use uvr_guest_mem::{read_bytes, read_slice, write_slice};
use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

use crate::error::HRESULT_E_INVALIDARG;
use crate::xapu::XApuConnection;
use crate::xapu_abi::{
    XAPU_ACTIVATE_WIRE_SIZE, XAPU_CMD_ACTIVATE, XAPU_CMD_DEACTIVATE, XAPU_CMD_NOTIFY,
    XAPU_CMD_OPT_FLUSH, XAPU_CMD_OPT_RESET_DECODER, XAPU_CMD_PROCESS, XAPU_CMD_RESET,
    XAPU_CONN_OPT_DEINTERLEAVED_INPUT, XAPU_CONN_OPT_DEINTERLEAVED_OUTPUT, XAPU_E_ALREADY_ACTIVE,
    XAPU_E_BAD_PACKET, XAPU_E_INVALID_COMMAND, XAPU_E_INVALID_STREAM, XAPU_PROCESS_CONVERT_PCM,
    XAPU_PROCESS_DECODE_CONVERT_OPUS, XAPU_PROCESS_DECODE_OPUS, XAPU_PROCESS_WIRE_SIZE,
    XAPU_STATE_MORE_OUTPUT_AVAILABLE, XAPU_STATE_NEED_MORE_INPUT, XAPU_STATE_OUTPUT_READY,
    XApuActivateCommand, XApuCommandId, XApuProcessCommand, XApuResult,
};

const MAX_XAPU_PACKET_BYTES: usize = 4 * 1024 * 1024;

pub(crate) struct XApuStream {
    channels: usize,
    decoder: Option<OpusStreamDecoder>,
    converter: Option<PitchResampler>,
}

impl XApuStream {
    pub(crate) fn new(process: u32, channels: u32, start_pitch: f32) -> Option<Self> {
        let ch_u16 = u16::try_from(channels).ok()?;
        let decoder = match process {
            XAPU_PROCESS_DECODE_OPUS | XAPU_PROCESS_DECODE_CONVERT_OPUS => {
                Some(OpusStreamDecoder::new(OUTPUT_SAMPLE_RATE_HZ, ch_u16).ok()?)
            }
            XAPU_PROCESS_CONVERT_PCM => None,
            _ => return None,
        };
        let converter = match process {
            XAPU_PROCESS_DECODE_CONVERT_OPUS | XAPU_PROCESS_CONVERT_PCM => {
                Some(PitchResampler::new(ch_u16, start_pitch).ok()?)
            }
            XAPU_PROCESS_DECODE_OPUS => None,
            _ => return None,
        };
        Some(Self {
            channels: usize::from(ch_u16),
            decoder,
            converter,
        })
    }

    fn reset(&mut self, decoder_only: bool) {
        if let Some(decoder) = &mut self.decoder
            && let Err(err) = decoder.reset()
        {
            eprintln!("uvr-hle-audio: xapu opus decoder reset failed: {err}");
        }
        if !decoder_only && let Some(converter) = &mut self.converter {
            converter.reset();
        }
    }
}

fn hresult_code(code: u64) -> u32 {
    u32::try_from(code).unwrap_or(u32::MAX)
}

pub(crate) fn execute_xapu_command(
    conn: &mut XApuConnection,
    cmd_ptr: u64,
    cmd_id: XApuCommandId,
    stream_idx: usize,
) -> Result<XApuResult, u64> {
    let mut result = XApuResult::empty_for(cmd_id);
    match cmd_id.kind {
        XAPU_CMD_ACTIVATE => {
            // SAFETY: `cmd_ptr` is non-null; `read_bytes::<56>` checks non-null and non-overflowing
            // bounds, and the caller guarantees readable `XApuActivateCommand` storage.
            let raw = unsafe { read_bytes::<XAPU_ACTIVATE_WIRE_SIZE>(cmd_ptr) }
                .map_err(|_| HRESULT_E_INVALIDARG)?;
            let activate = XApuActivateCommand::from_le_bytes(raw);
            let slot = &mut conn.streams[stream_idx];
            if slot.is_some() {
                result.error = hresult_code(XAPU_E_ALREADY_ACTIVE);
            } else if let Some(stream) =
                XApuStream::new(conn.process, activate.channels, activate.start_pitch)
            {
                *slot = Some(stream);
            } else {
                result.error = hresult_code(HRESULT_E_INVALIDARG);
            }
        }
        XAPU_CMD_DEACTIVATE => {
            conn.streams[stream_idx] = None;
        }
        XAPU_CMD_RESET => {
            if let Some(stream) = &mut conn.streams[stream_idx] {
                stream.reset((cmd_id.options & XAPU_CMD_OPT_RESET_DECODER) != 0);
            }
        }
        XAPU_CMD_NOTIFY => {}
        XAPU_CMD_PROCESS => {
            // SAFETY: `cmd_ptr` is non-null; `read_bytes::<64>` checks non-null and non-overflowing
            // bounds, and the caller guarantees readable `XApuProcessCommand` storage.
            let raw = unsafe { read_bytes::<XAPU_PROCESS_WIRE_SIZE>(cmd_ptr) }
                .map_err(|_| HRESULT_E_INVALIDARG)?;
            let proc_cmd = XApuProcessCommand::from_le_bytes(raw);
            process_xapu_stream(conn, stream_idx, proc_cmd, &mut result);
        }
        _ => return Err(XAPU_E_INVALID_COMMAND),
    }
    Ok(result)
}

enum ProcessOutput {
    Direct {
        start: usize,
        end: usize,
        channels: usize,
    },
    Converted {
        produced: usize,
        channels: usize,
        more_ready: bool,
        pending: usize,
    },
    NeedMoreInput,
}

fn read_xapu_input_bytes(conn: &XApuConnection, cmd: XApuProcessCommand) -> Result<Vec<u8>, u32> {
    let bad_packet = hresult_code(XAPU_E_BAD_PACKET);
    let in_len = usize::try_from(cmd.input_length).unwrap_or(usize::MAX);
    if in_len > MAX_XAPU_PACKET_BYTES {
        return Err(bad_packet);
    }
    if in_len == 0 {
        return Ok(Vec::new());
    }
    if !conn.contains_memory_range(cmd.input_ptr, u64::from(cmd.input_length)) {
        return Err(bad_packet);
    }
    // SAFETY: `[cmd.input_ptr, cmd.input_ptr + in_len)` was verified inside the connection's
    // live `MappedApuRegion` above.
    unsafe { read_slice(cmd.input_ptr, in_len) }.map_err(|_| bad_packet)
}

fn frame_sample_range(
    sample_len: usize,
    channels: usize,
    cmd: XApuProcessCommand,
) -> Result<Range<usize>, u32> {
    let bad_packet = hresult_code(XAPU_E_BAD_PACKET);
    let total_frames = sample_len / channels;
    let first = usize::try_from(cmd.first_frame).map_err(|_| bad_packet)?;
    if first > total_frames {
        return Err(bad_packet);
    }
    let want = if cmd.frame_count > 0 {
        let count = usize::try_from(cmd.frame_count).map_err(|_| bad_packet)?;
        let end = first.checked_add(count).ok_or(bad_packet)?;
        if end > total_frames {
            return Err(bad_packet);
        }
        count
    } else {
        total_frames - first
    };
    let start = first.checked_mul(channels).ok_or(bad_packet)?;
    let end = (first + want).checked_mul(channels).ok_or(bad_packet)?;
    Ok(start..end)
}

fn has_more_output(
    converter: &PitchResampler,
    max_frames: usize,
    flush: bool,
    pitch_ramp: f32,
    target_pitch: f32,
) -> bool {
    if max_frames == 0 {
        return false;
    }
    if flush {
        converter.pending_frames() > 0
    } else {
        converter.can_produce(max_frames, pitch_ramp, target_pitch)
    }
}

fn run_stream_stage(
    conn: &mut XApuConnection,
    stream_idx: usize,
    cmd: XApuProcessCommand,
    input_bytes: &[u8],
    result: &mut XApuResult,
) -> Option<ProcessOutput> {
    let options = conn.options;
    let chunk_frames = conn.chunk_frames;
    let Some(stream) = conn.streams[stream_idx].as_mut() else {
        result.error = hresult_code(XAPU_E_INVALID_STREAM);
        return None;
    };
    let ch = stream.channels;
    if let Some(decoder) = &mut stream.decoder {
        if !input_bytes.is_empty() {
            if decoder
                .decode_f32_into(input_bytes, &mut conn.pcm_scratch)
                .is_err()
            {
                result.error = hresult_code(XAPU_E_BAD_PACKET);
                return None;
            }
            let range = match frame_sample_range(conn.pcm_scratch.len(), ch, cmd) {
                Ok(range) => range,
                Err(code) => {
                    result.error = code;
                    return None;
                }
            };
            if let Some(converter) = &mut stream.converter {
                converter.push_interleaved(&conn.pcm_scratch[range]);
            } else {
                return Some(ProcessOutput::Direct {
                    start: range.start,
                    end: range.end,
                    channels: ch,
                });
            }
        } else if stream.converter.is_none() {
            return Some(ProcessOutput::NeedMoreInput);
        }
    } else if let Some(converter) = &mut stream.converter {
        if !input_bytes.len().is_multiple_of(4 * ch) {
            result.error = hresult_code(XAPU_E_BAD_PACKET);
            return None;
        }
        let pcm = decode_xapu_float_input(
            input_bytes,
            ch,
            (options & XAPU_CONN_OPT_DEINTERLEAVED_INPUT) != 0,
        );
        let range = match frame_sample_range(pcm.len(), ch, cmd) {
            Ok(range) => range,
            Err(code) => {
                result.error = code;
                return None;
            }
        };
        if !range.is_empty() {
            converter.push_interleaved(&pcm[range]);
        }
    }

    let converter = stream.converter.as_mut()?;
    let flush = (cmd.id.options & XAPU_CMD_OPT_FLUSH) != 0;
    let max_output_frames = usize::try_from(cmd.output_length).unwrap_or(0) / (ch * 4);
    let max_frames = if chunk_frames > 0 {
        chunk_frames.min(max_output_frames)
    } else {
        max_output_frames
    };
    let produced = converter.produce(
        max_frames,
        cmd.pitch_ramp,
        cmd.target_pitch,
        flush,
        &mut conn.convert_scratch,
    );
    result.pitch = converter.current_pitch();
    let more_ready = has_more_output(
        converter,
        max_frames,
        flush,
        cmd.pitch_ramp,
        cmd.target_pitch,
    );
    Some(ProcessOutput::Converted {
        produced,
        channels: ch,
        more_ready,
        pending: converter.pending_frames(),
    })
}

fn process_xapu_stream(
    conn: &mut XApuConnection,
    stream_idx: usize,
    cmd: XApuProcessCommand,
    result: &mut XApuResult,
) {
    result.input_ptr = cmd.input_ptr;
    result.input_length = cmd.input_length;
    result.output_ptr = cmd.output_ptr;
    if conn.streams[stream_idx].is_none() {
        result.error = hresult_code(XAPU_E_INVALID_STREAM);
        return;
    }
    if cmd.output_length > 0
        && !conn.contains_memory_range(cmd.output_ptr, u64::from(cmd.output_length))
    {
        result.error = hresult_code(HRESULT_E_INVALIDARG);
        return;
    }
    let input_bytes = match read_xapu_input_bytes(conn, cmd) {
        Ok(bytes) => bytes,
        Err(code) => {
            result.error = code;
            return;
        }
    };
    let Some(output) = run_stream_stage(conn, stream_idx, cmd, &input_bytes, result) else {
        return;
    };
    let deinterleaved = (conn.options & XAPU_CONN_OPT_DEINTERLEAVED_OUTPUT) != 0;
    match output {
        ProcessOutput::NeedMoreInput => {
            result.state = XAPU_STATE_NEED_MORE_INPUT;
            result.state_data = 0;
        }
        ProcessOutput::Direct {
            start,
            end,
            channels,
        } => {
            write_xapu_pcm_output(
                &conn.pcm_scratch[start..end],
                OutputLayout {
                    channels,
                    chunk_frames: 0,
                    deinterleaved,
                },
                cmd.output_ptr,
                cmd.output_length,
                result,
            );
            if result.error == 0 {
                result.state = if result.frames > 0 {
                    XAPU_STATE_OUTPUT_READY | XAPU_STATE_NEED_MORE_INPUT
                } else {
                    XAPU_STATE_NEED_MORE_INPUT
                };
                result.state_data = 0;
            }
        }
        ProcessOutput::Converted {
            produced,
            channels,
            more_ready,
            pending,
        } => {
            if produced > 0 {
                write_xapu_pcm_output(
                    &conn.convert_scratch,
                    OutputLayout {
                        channels,
                        chunk_frames: conn.chunk_frames,
                        deinterleaved,
                    },
                    cmd.output_ptr,
                    cmd.output_length,
                    result,
                );
            }
            if result.error == 0 {
                let mut state = 0u32;
                if result.frames > 0 {
                    state |= XAPU_STATE_OUTPUT_READY;
                }
                if more_ready {
                    state |= XAPU_STATE_MORE_OUTPUT_AVAILABLE;
                } else {
                    state |= XAPU_STATE_NEED_MORE_INPUT;
                }
                result.state = state;
                result.state_data = u64::try_from(pending).unwrap_or(u64::MAX);
            }
        }
    }
}

fn decode_xapu_float_input(raw: &[u8], channels: usize, deinterleaved: bool) -> Vec<f32> {
    let floats: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| {
            let s = f32::from_le_bytes(chunk);
            if s.is_finite() { s } else { 0.0 }
        })
        .collect();
    if !deinterleaved || channels <= 1 {
        return floats;
    }
    let frames = floats.len() / channels;
    let mut interleaved = Vec::with_capacity(frames * channels);
    for f in 0..frames {
        for c in 0..channels {
            interleaved.push(floats[c * frames + f]);
        }
    }
    interleaved
}

#[derive(Clone, Copy)]
struct OutputLayout {
    channels: usize,
    chunk_frames: usize,
    deinterleaved: bool,
}

fn write_xapu_pcm_output(
    interleaved: &[f32],
    layout: OutputLayout,
    output_ptr: u64,
    output_length: u32,
    result: &mut XApuResult,
) {
    if output_length == 0 {
        return;
    }
    let channels = layout.channels;
    let capacity_bytes = usize::try_from(output_length).unwrap_or(0);
    let max_frames = capacity_bytes / (channels * 4);
    let frames = (interleaved.len() / channels).min(max_frames);
    if frames == 0 {
        return;
    }
    let out_bytes = if layout.deinterleaved && channels > 1 {
        let plane_stride = if layout.chunk_frames > 0 {
            layout.chunk_frames.min(max_frames)
        } else {
            frames
        };
        let copy_frames = frames.min(plane_stride);
        let mut buf = vec![0u8; plane_stride * channels * 4];
        for c in 0..channels {
            for f in 0..copy_frames {
                let sample_bytes = interleaved[f * channels + c].to_le_bytes();
                let byte_off = (c * plane_stride + f) * 4;
                buf[byte_off..byte_off + 4].copy_from_slice(&sample_bytes);
            }
        }
        buf
    } else {
        let mut buf = Vec::with_capacity(frames * channels * 4);
        for &sample in &interleaved[..frames * channels] {
            buf.extend_from_slice(&sample.to_le_bytes());
        }
        buf
    };
    // SAFETY: `[output_ptr, output_ptr + output_length)` was verified inside the connection's
    // live writable `MappedApuRegion` in `process_xapu_stream`, and `out_bytes.len() <= output_length`.
    if unsafe { write_slice(output_ptr, &out_bytes) }.is_err() {
        result.error = hresult_code(HRESULT_E_INVALIDARG);
        return;
    }
    result.frames = u32::try_from(frames).unwrap_or(u32::MAX);
    result.output_length = u32::try_from(out_bytes.len()).unwrap_or(u32::MAX);
}

#[cfg(test)]
mod tests {
    use uvr_audio_codec::{AudioCodecError, PitchResampler};

    use super::has_more_output;

    #[test]
    fn readiness_matches_actual_required_frames_and_pitch_ramp() -> Result<(), AudioCodecError> {
        let mut resampler = PitchResampler::new(1, 1.0)?;
        let samples = vec![0.25f32; 50];
        resampler.push_interleaved(&samples);
        assert!(!has_more_output(&resampler, 100, false, 0.0, 1.0));
        assert!(has_more_output(&resampler, 100, true, 0.0, 1.0));
        assert!(!has_more_output(&resampler, 0, true, 0.0, 1.0));
        assert!(has_more_output(&resampler, 25, false, 0.0, 1.0));
        assert!(!has_more_output(&resampler, 30, false, 0.0, 2.0));
        assert!(has_more_output(&resampler, 30, false, 0.001, 2.0));
        Ok(())
    }
}
