// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

use uvr_guest_mem::Guid;
use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

use crate::wasapi_abi::{
    WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, WAVEFORMATEX_WIRE_SIZE,
    WaveFormatWire, WaveSampleEncoding,
};
use crate::wasapi_guids::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StereoGains {
    pub(crate) left: f32,
    pub(crate) right: f32,
}

impl StereoGains {
    pub(crate) const ZERO: Self = Self {
        left: 0.0,
        right: 0.0,
    };

    #[must_use]
    pub(crate) const fn new(left: f32, right: f32) -> Self {
        Self { left, right }
    }

    #[must_use]
    pub(crate) fn scale(self, factor: f32) -> Self {
        Self {
            left: self.left * factor,
            right: self.right * factor,
        }
    }

    #[must_use]
    pub(crate) fn equal_power_pan(pan: f32) -> Self {
        let angle = (pan.clamp(-1.0, 1.0) + 1.0) * FRAC_PI_4;
        Self {
            left: angle.cos().max(0.0),
            right: angle.sin().max(0.0),
        }
    }

    #[must_use]
    pub(crate) fn is_close_to(self, other: Self) -> bool {
        (self.left - other.left).abs() <= f32::EPSILON
            && (self.right - other.right).abs() <= f32::EPSILON
    }

    #[must_use]
    pub(crate) fn ramp_equal_power(start: Self, target: Self, progress: f32) -> Self {
        let t = progress.clamp(0.0, 1.0);
        if t == 0.0 {
            return start;
        }
        if t >= 1.0 {
            return target;
        }
        let r0 = start.left.hypot(start.right);
        let r1 = target.left.hypot(target.right);
        let radius = r0 + (r1 - r0) * t;
        if radius == 0.0 {
            return Self::ZERO;
        }
        let theta0 = if r0 > 0.0 {
            start.right.atan2(start.left)
        } else {
            target.right.atan2(target.left)
        };
        let theta1 = if r1 > 0.0 {
            target.right.atan2(target.left)
        } else {
            theta0
        };
        let theta = theta0 + (theta1 - theta0) * t;
        Self {
            left: (radius * theta.cos()).max(0.0),
            right: (radius * theta.sin()).max(0.0),
        }
    }
}

#[must_use]
fn dynamic_downmix_gains(pos: (f32, f32, f32)) -> StereoGains {
    let (pos_x, pos_y, pos_z) = pos;
    let dist = pos_x.hypot(pos_z).hypot(pos_y);
    if !dist.is_finite() || dist == 0.0 {
        return StereoGains::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    }
    StereoGains::equal_power_pan(pos_x / dist)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum AudioObjectType {
    Dynamic = 0x0000_0001,
    FrontLeft = 0x0000_0002,
    FrontRight = 0x0000_0004,
    FrontCenter = 0x0000_0008,
    LowFrequency = 0x0000_0010,
    SideLeft = 0x0000_0020,
    SideRight = 0x0000_0040,
    BackLeft = 0x0000_0080,
    BackRight = 0x0000_0100,
    TopFrontLeft = 0x0000_0200,
    TopFrontRight = 0x0000_0400,
    TopBackLeft = 0x0000_0800,
    TopBackRight = 0x0000_1000,
    BottomFrontLeft = 0x0000_2000,
    BottomFrontRight = 0x0000_4000,
    BottomBackLeft = 0x0000_8000,
    BottomBackRight = 0x0001_0000,
    BackCenter = 0x0002_0000,
}

impl AudioObjectType {
    #[must_use]
    pub(crate) const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0x0000_0001 => Some(Self::Dynamic),
            0x0000_0002 => Some(Self::FrontLeft),
            0x0000_0004 => Some(Self::FrontRight),
            0x0000_0008 => Some(Self::FrontCenter),
            0x0000_0010 => Some(Self::LowFrequency),
            0x0000_0020 => Some(Self::SideLeft),
            0x0000_0040 => Some(Self::SideRight),
            0x0000_0080 => Some(Self::BackLeft),
            0x0000_0100 => Some(Self::BackRight),
            0x0000_0200 => Some(Self::TopFrontLeft),
            0x0000_0400 => Some(Self::TopFrontRight),
            0x0000_0800 => Some(Self::TopBackLeft),
            0x0000_1000 => Some(Self::TopBackRight),
            0x0000_2000 => Some(Self::BottomFrontLeft),
            0x0000_4000 => Some(Self::BottomFrontRight),
            0x0000_8000 => Some(Self::BottomBackLeft),
            0x0001_0000 => Some(Self::BottomBackRight),
            0x0002_0000 => Some(Self::BackCenter),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn as_u32(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub(crate) const fn static_position(self) -> Option<(f32, f32, f32)> {
        match self {
            Self::Dynamic => None,
            Self::FrontLeft => Some((-FRAC_1_SQRT_2, 0.0, -FRAC_1_SQRT_2)),
            Self::FrontRight => Some((FRAC_1_SQRT_2, 0.0, -FRAC_1_SQRT_2)),
            Self::FrontCenter => Some((0.0, 0.0, -1.0)),
            Self::LowFrequency => Some((0.0, 0.0, 0.0)),
            Self::SideLeft => Some((-1.0, 0.0, 0.0)),
            Self::SideRight => Some((1.0, 0.0, 0.0)),
            Self::BackLeft => Some((-FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2)),
            Self::BackRight => Some((FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2)),
            Self::TopFrontLeft => Some((-0.5, FRAC_1_SQRT_2, -0.5)),
            Self::TopFrontRight => Some((0.5, FRAC_1_SQRT_2, -0.5)),
            Self::TopBackLeft => Some((-0.5, FRAC_1_SQRT_2, 0.5)),
            Self::TopBackRight => Some((0.5, FRAC_1_SQRT_2, 0.5)),
            Self::BottomFrontLeft => Some((-0.5, -FRAC_1_SQRT_2, -0.5)),
            Self::BottomFrontRight => Some((0.5, -FRAC_1_SQRT_2, -0.5)),
            Self::BottomBackLeft => Some((-0.5, -FRAC_1_SQRT_2, 0.5)),
            Self::BottomBackRight => Some((0.5, -FRAC_1_SQRT_2, 0.5)),
            Self::BackCenter => Some((0.0, 0.0, 1.0)),
        }
    }

    #[must_use]
    pub(crate) const fn default_position(self) -> (f32, f32, f32) {
        match self.static_position() {
            Some(pos) => pos,
            None => (0.0, 0.0, 0.0),
        }
    }

    #[must_use]
    pub(crate) fn downmix_gains(self, pos: (f32, f32, f32), volume: f32) -> StereoGains {
        let gain = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let base = match self {
            Self::Dynamic => dynamic_downmix_gains(pos),
            Self::FrontLeft => StereoGains::new(1.0, 0.0),
            Self::FrontRight => StereoGains::new(0.0, 1.0),
            Self::FrontCenter | Self::LowFrequency => {
                StereoGains::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2)
            }
            Self::SideLeft
            | Self::BackLeft
            | Self::TopFrontLeft
            | Self::TopBackLeft
            | Self::BottomFrontLeft
            | Self::BottomBackLeft => StereoGains::new(FRAC_1_SQRT_2, 0.0),
            Self::SideRight
            | Self::BackRight
            | Self::TopFrontRight
            | Self::TopBackRight
            | Self::BottomFrontRight
            | Self::BottomBackRight => StereoGains::new(0.0, FRAC_1_SQRT_2),
            Self::BackCenter => StereoGains::new(0.5, 0.5),
        };
        base.scale(gain)
    }
}

pub(crate) const STATIC_MASK_STEREO: u32 =
    AudioObjectType::FrontLeft.as_u32() | AudioObjectType::FrontRight.as_u32();
pub(crate) const STATIC_MASK_SUPPORTED: u32 = AudioObjectType::FrontLeft.as_u32()
    | AudioObjectType::FrontRight.as_u32()
    | AudioObjectType::FrontCenter.as_u32()
    | AudioObjectType::LowFrequency.as_u32()
    | AudioObjectType::SideLeft.as_u32()
    | AudioObjectType::SideRight.as_u32()
    | AudioObjectType::BackLeft.as_u32()
    | AudioObjectType::BackRight.as_u32()
    | AudioObjectType::TopFrontLeft.as_u32()
    | AudioObjectType::TopFrontRight.as_u32()
    | AudioObjectType::TopBackLeft.as_u32()
    | AudioObjectType::TopBackRight.as_u32()
    | AudioObjectType::BottomFrontLeft.as_u32()
    | AudioObjectType::BottomFrontRight.as_u32()
    | AudioObjectType::BottomBackLeft.as_u32()
    | AudioObjectType::BottomBackRight.as_u32()
    | AudioObjectType::BackCenter.as_u32();

pub(crate) const SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE: usize = 40;
pub(crate) const SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE_U32: u32 = 40;

const _: () = {
    assert!(
        SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE == SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE_U32 as usize
    );
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpatialActivationParams {
    pub(crate) object_format_ptr: u64,
    pub(crate) static_object_type_mask: u32,
    pub(crate) min_dynamic_object_count: u32,
    pub(crate) max_dynamic_object_count: u32,
    pub(crate) category: u32,
    pub(crate) event_handle: u64,
    pub(crate) notify_object_ptr: u64,
}

impl SpatialActivationParams {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE]) -> Self {
        Self {
            object_format_ptr: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            static_object_type_mask: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            min_dynamic_object_count: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            max_dynamic_object_count: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            category: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            event_handle: u64::from_le_bytes([
                b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31],
            ]),
            notify_object_ptr: u64::from_le_bytes([
                b[32], b[33], b[34], b[35], b[36], b[37], b[38], b[39],
            ]),
        }
    }
}

#[must_use]
pub(crate) fn spatial_mono_48k_f32_bytes() -> [u8; WAVEFORMATEX_WIRE_SIZE] {
    WaveFormatWire {
        format_tag: WAVE_FORMAT_IEEE_FLOAT,
        channels: 1,
        samples_per_sec: OUTPUT_SAMPLE_RATE_HZ,
        avg_bytes_per_sec: OUTPUT_SAMPLE_RATE_HZ * 4,
        block_align: 4,
        bits_per_sample: 32,
        cb_size: 0,
    }
    .to_le_bytes()
}

#[must_use]
pub(crate) fn parse_spatial_encoding(
    wfx: WaveFormatWire,
    subformat: Option<Guid>,
) -> Option<WaveSampleEncoding> {
    if wfx.channels != 1 || wfx.samples_per_sec != OUTPUT_SAMPLE_RATE_HZ {
        return None;
    }
    match wfx.format_tag {
        WAVE_FORMAT_IEEE_FLOAT if wfx.bits_per_sample == 32 && wfx.block_align == 4 => {
            Some(WaveSampleEncoding::F32)
        }
        WAVE_FORMAT_PCM if wfx.bits_per_sample == 16 && wfx.block_align == 2 => {
            Some(WaveSampleEncoding::I16)
        }
        WAVE_FORMAT_EXTENSIBLE => match subformat {
            Some(guid)
                if guid == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
                    && wfx.bits_per_sample == 32
                    && wfx.block_align == 4 =>
            {
                Some(WaveSampleEncoding::F32)
            }
            Some(guid)
                if guid == KSDATAFORMAT_SUBTYPE_PCM
                    && wfx.bits_per_sample == 16
                    && wfx.block_align == 2 =>
            {
                Some(WaveSampleEncoding::I16)
            }
            _ => None,
        },
        _ => None,
    }
}
