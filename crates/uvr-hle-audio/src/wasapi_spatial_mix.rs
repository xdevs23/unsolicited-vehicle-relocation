// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashMap;

use uvr_audio_codec::{AudioCodecError, decode_pcm_to_f32};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_FAIL};
use crate::wasapi_abi::WaveSampleEncoding;
use crate::wasapi_constants::SPTLAUDCLNT_E_OUT_OF_ORDER;
use crate::wasapi_io::{com_error, com_hresult};
use crate::wasapi_pacer::{OwnedEventHandle, QuantumPacer};
use crate::wasapi_spatial_abi::{AudioObjectType, StereoGains};
use crate::wasapi_spatial_object::SpatialObjectInner;

use std::sync::Arc;

pub(crate) struct SpatialStreamInner {
    pub(crate) voice_id: u64,
    pub(crate) ref_count: usize,
    pub(crate) static_mask: u32,
    pub(crate) max_dynamic: u32,
    pub(crate) encoding: WaveSampleEncoding,
    pub(crate) quantum_frames: u32,
    pub(crate) started: bool,
    pub(crate) updating: bool,
    pub(crate) pacer: Option<Arc<QuantumPacer>>,
    pub(crate) event_handle: Option<Arc<OwnedEventHandle>>,
    pub(crate) object_handles: Vec<u64>,
}

pub(crate) fn begin_spatial_update_pass(
    stream: &mut SpatialStreamInner,
    objects: &mut HashMap<u64, SpatialObjectInner>,
) -> Result<(u32, u32), ComCallOutcome> {
    if stream.updating {
        return Err(com_hresult(SPTLAUDCLNT_E_OUT_OF_ORDER));
    }
    let Ok(qframes_usize) = usize::try_from(stream.quantum_frames) else {
        return Err(com_error(&AudioError::Overflow));
    };
    let Some(bytes_len) = qframes_usize.checked_mul(stream.encoding.bytes_per_sample()) else {
        return Err(com_error(&AudioError::Overflow));
    };
    let zeros = vec![0u8; bytes_len];
    let mut active_dyn = 0u32;
    stream.object_handles.retain(|handle| {
        let Some(obj) = objects.get_mut(handle) else {
            return false;
        };
        if obj.active {
            if !obj.buffer.write_at(0, &zeros) {
                eprintln!("uvr-hle-audio: failed to zero spatial audio object buffer");
            }
            obj.end_of_stream_frames = None;
            if obj.object_type == AudioObjectType::Dynamic {
                active_dyn = active_dyn.saturating_add(1);
            }
        }
        true
    });
    stream.updating = true;
    Ok((
        stream.max_dynamic.saturating_sub(active_dyn),
        stream.quantum_frames,
    ))
}

pub(crate) fn end_spatial_update_pass(
    stream: &mut SpatialStreamInner,
    objects: &mut HashMap<u64, SpatialObjectInner>,
) -> Result<Vec<f32>, ComCallOutcome> {
    if !stream.updating {
        return Err(com_hresult(SPTLAUDCLNT_E_OUT_OF_ORDER));
    }
    stream.updating = false;
    let Ok(quantum) = usize::try_from(stream.quantum_frames) else {
        return Err(com_error(&AudioError::Overflow));
    };
    let Some(stereo_len) = quantum.checked_mul(2) else {
        return Err(com_error(&AudioError::Overflow));
    };
    let mut mix = vec![0.0f32; stereo_len];
    let mut mix_err: Option<ComCallOutcome> = None;
    stream.object_handles.retain(|handle| {
        let Some(obj) = objects.get_mut(handle) else {
            return false;
        };
        if mix_err.is_some() || !obj.active {
            return true;
        }
        let frames = match obj.end_of_stream_frames {
            Some(eos_frames) => {
                if let Ok(f) = usize::try_from(eos_frames) {
                    f.min(quantum)
                } else {
                    mix_err = Some(com_error(&AudioError::Overflow));
                    return true;
                }
            }
            None => quantum,
        };
        let Some(byte_len) = frames.checked_mul(obj.encoding.bytes_per_sample()) else {
            mix_err = Some(com_error(&AudioError::Overflow));
            return true;
        };
        if let Some(raw) = obj.buffer.read_at(0, byte_len) {
            let target_gains = obj.object_type.downmix_gains(obj.position, obj.volume);
            let start_gains = obj.last_gains.unwrap_or(target_gains);
            if let Err(err) = mix_spatial_object(
                &raw,
                obj.encoding,
                start_gains,
                target_gains,
                quantum,
                &mut mix,
            ) {
                eprintln!("uvr-hle-audio: spatial object PCM decode failed: {err}");
                mix_err = Some(com_hresult(HRESULT_E_FAIL));
                return true;
            }
            obj.last_gains = Some(target_gains);
        }
        if obj.end_of_stream_frames.is_some() {
            obj.active = false;
        }
        true
    });
    if let Some(err_outcome) = mix_err {
        return Err(err_outcome);
    }
    Ok(mix)
}

pub(crate) fn count_active_dynamic(
    object_handles: &mut Vec<u64>,
    objects: &HashMap<u64, SpatialObjectInner>,
) -> Result<u32, AudioError> {
    let mut count = 0usize;
    object_handles.retain(|handle| {
        let Some(obj) = objects.get(handle) else {
            return false;
        };
        if obj.active && obj.object_type == AudioObjectType::Dynamic {
            count = count.saturating_add(1);
        }
        true
    });
    u32::try_from(count).map_err(|_| AudioError::Overflow)
}

pub(crate) fn has_active_static(
    object_handles: &mut Vec<u64>,
    objects: &HashMap<u64, SpatialObjectInner>,
    obj_type: AudioObjectType,
) -> bool {
    let mut found = false;
    object_handles.retain(|handle| {
        let Some(obj) = objects.get(handle) else {
            return false;
        };
        if obj.active && obj.object_type == obj_type {
            found = true;
        }
        true
    });
    found
}

#[must_use]
fn ramp_progress(idx: usize, quantum: usize) -> f32 {
    let Some(last) = quantum.checked_sub(1).filter(|&n| n > 0) else {
        return 1.0;
    };
    let clamped = idx.min(last);
    if let (Ok(num), Ok(den)) = (u16::try_from(clamped), u16::try_from(last)) {
        return f32::from(num) / f32::from(den);
    }
    1.0
}

fn mix_spatial_object(
    raw: &[u8],
    encoding: WaveSampleEncoding,
    start_gains: StereoGains,
    target_gains: StereoGains,
    quantum: usize,
    mix: &mut [f32],
) -> Result<(), AudioCodecError> {
    let samples = decode_pcm_to_f32(raw, encoding.pcm_format(), 1)?;
    let constant_gains = start_gains.is_close_to(target_gains);
    for (idx, &sample) in samples.iter().enumerate() {
        let Some(dst_left) = idx.checked_mul(2) else {
            break;
        };
        let Some(dst_right) = dst_left.checked_add(1) else {
            break;
        };
        if dst_right >= mix.len() {
            break;
        }
        let gains = if constant_gains {
            target_gains
        } else {
            StereoGains::ramp_equal_power(start_gains, target_gains, ramp_progress(idx, quantum))
        };
        mix[dst_left] += sample * gains.left;
        mix[dst_right] += sample * gains.right;
    }
    Ok(())
}
