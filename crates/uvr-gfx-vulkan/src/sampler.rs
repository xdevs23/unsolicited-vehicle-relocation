// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use ash::vk;
use uvr_gfx_core::{
    GfxError, GfxOperation, GpuFeatureFlags, SamplerAddressMode, SamplerBorderColor, SamplerDesc,
    SamplerFilter,
};

use crate::error::VulkanError;
use crate::pipeline_formats::map_compare_op;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDeviceCaps {
    pub anisotropy_enabled: bool,
    pub max_sampler_anisotropy: f32,
    pub max_sampler_lod_bias: f32,
    pub mirror_clamp_to_edge_enabled: bool,
}

impl Default for SamplerDeviceCaps {
    fn default() -> Self {
        Self {
            anisotropy_enabled: false,
            max_sampler_anisotropy: 1.0,
            max_sampler_lod_bias: 0.0,
            mirror_clamp_to_edge_enabled: false,
        }
    }
}

fn canonical_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

fn floor_clamp_anisotropy_u8(value: f32) -> u8 {
    if !value.is_finite() || value < 1.0 {
        return 1;
    }
    if value >= f32::from(u8::MAX) {
        return u8::MAX;
    }
    let bits = value.to_bits();
    let exp = ((bits >> 23) & 0xFF).saturating_sub(127);
    let significand = (bits & 0x7F_FFFF) | 0x80_0000;
    let shift = 23u32.saturating_sub(exp);
    u8::try_from(significand >> shift).unwrap_or(u8::MAX)
}

const fn map_filter(filter: SamplerFilter) -> vk::Filter {
    match filter {
        SamplerFilter::Nearest => vk::Filter::NEAREST,
        SamplerFilter::Linear => vk::Filter::LINEAR,
    }
}

const fn map_mipmap_mode(filter: SamplerFilter) -> vk::SamplerMipmapMode {
    match filter {
        SamplerFilter::Nearest => vk::SamplerMipmapMode::NEAREST,
        SamplerFilter::Linear => vk::SamplerMipmapMode::LINEAR,
    }
}

fn validate_address_mode(
    mode: SamplerAddressMode,
    mirror_clamp_to_edge_enabled: bool,
) -> Result<SamplerAddressMode, GfxError> {
    match mode {
        SamplerAddressMode::MirrorClampToEdge if !mirror_clamp_to_edge_enabled => {
            Err(GfxError::UnsupportedFeature {
                missing: GpuFeatureFlags::SAMPLER_MIRROR_CLAMP_TO_EDGE,
            })
        }
        other => Ok(other),
    }
}

const fn map_address_mode(mode: SamplerAddressMode) -> vk::SamplerAddressMode {
    match mode {
        SamplerAddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        SamplerAddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        SamplerAddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        SamplerAddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        SamplerAddressMode::MirrorClampToEdge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
    }
}

const fn map_border_color(color: SamplerBorderColor) -> vk::BorderColor {
    match color {
        SamplerBorderColor::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        SamplerBorderColor::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        SamplerBorderColor::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
    }
}

fn clamp_lod_bias(bits: u32, max_bias: f32) -> f32 {
    let limit = if max_bias.is_finite() && max_bias >= 0.0 {
        max_bias
    } else {
        0.0
    };
    let raw = f32::from_bits(bits);
    if raw.is_finite() {
        canonical_zero(raw.clamp(-limit, limit))
    } else {
        0.0
    }
}

fn clamp_lod_range(min_bits: u32, max_bits: u32) -> (f32, f32) {
    let raw_min = f32::from_bits(min_bits);
    let min_lod = if raw_min.is_finite() {
        canonical_zero(raw_min.clamp(0.0, vk::LOD_CLAMP_NONE))
    } else {
        0.0
    };
    let raw_max = f32::from_bits(max_bits);
    let max_lod = if raw_max.is_finite() {
        canonical_zero(raw_max.clamp(min_lod, vk::LOD_CLAMP_NONE))
    } else if raw_max.is_infinite() && raw_max.is_sign_positive() {
        vk::LOD_CLAMP_NONE
    } else {
        min_lod
    };
    (min_lod, max_lod)
}

pub fn canonicalize_sampler_desc(
    caps: SamplerDeviceCaps,
    desc: SamplerDesc,
) -> Result<SamplerDesc, GfxError> {
    let address_u = validate_address_mode(desc.address_u, caps.mirror_clamp_to_edge_enabled)?;
    let address_v = validate_address_mode(desc.address_v, caps.mirror_clamp_to_edge_enabled)?;
    let address_w = validate_address_mode(desc.address_w, caps.mirror_clamp_to_edge_enabled)?;
    let lod_bias = clamp_lod_bias(desc.mip_lod_bias_bits, caps.max_sampler_lod_bias);
    let (min_lod, max_lod) = clamp_lod_range(desc.min_lod_bits, desc.max_lod_bits);
    let max_hw_aniso = if caps.max_sampler_anisotropy.is_finite() {
        caps.max_sampler_anisotropy
    } else {
        1.0
    };
    let anisotropy_enable = desc.anisotropy_enable && caps.anisotropy_enabled && max_hw_aniso > 1.0;
    let max_anisotropy = if anisotropy_enable {
        desc.max_anisotropy
            .clamp(1, floor_clamp_anisotropy_u8(max_hw_aniso))
    } else {
        1
    };
    Ok(SamplerDesc {
        mag_filter: desc.mag_filter,
        min_filter: desc.min_filter,
        mipmap_mode: desc.mipmap_mode,
        address_u,
        address_v,
        address_w,
        mip_lod_bias_bits: lod_bias.to_bits(),
        anisotropy_enable,
        max_anisotropy,
        compare_op: desc.compare_op,
        min_lod_bits: min_lod.to_bits(),
        max_lod_bits: max_lod.to_bits(),
        border_color: desc.border_color,
    })
}

fn sampler_create_info_from_canonical(norm: SamplerDesc) -> vk::SamplerCreateInfo<'static> {
    vk::SamplerCreateInfo::default()
        .mag_filter(map_filter(norm.mag_filter))
        .min_filter(map_filter(norm.min_filter))
        .mipmap_mode(map_mipmap_mode(norm.mipmap_mode))
        .address_mode_u(map_address_mode(norm.address_u))
        .address_mode_v(map_address_mode(norm.address_v))
        .address_mode_w(map_address_mode(norm.address_w))
        .mip_lod_bias(f32::from_bits(norm.mip_lod_bias_bits))
        .anisotropy_enable(norm.anisotropy_enable)
        .max_anisotropy(f32::from(norm.max_anisotropy))
        .compare_enable(norm.compare_op.is_some())
        .compare_op(norm.compare_op.map_or(vk::CompareOp::NEVER, map_compare_op))
        .min_lod(f32::from_bits(norm.min_lod_bits))
        .max_lod(f32::from_bits(norm.max_lod_bits))
        .border_color(map_border_color(norm.border_color))
}

pub struct SamplerCache {
    entries: HashMap<SamplerDesc, vk::Sampler>,
}

impl SamplerCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    pub(crate) fn get_or_insert_with<E>(
        &mut self,
        caps: SamplerDeviceCaps,
        desc: SamplerDesc,
        create: impl FnOnce(&vk::SamplerCreateInfo<'static>) -> Result<vk::Sampler, E>,
    ) -> Result<vk::Sampler, E>
    where
        E: From<GfxError>,
    {
        let key = canonicalize_sampler_desc(caps, desc).map_err(E::from)?;
        if let Some(&sampler) = self.entries.get(&key) {
            return Ok(sampler);
        }
        let info = sampler_create_info_from_canonical(key);
        let sampler = create(&info)?;
        self.entries.extend([(key, sampler)]);
        Ok(sampler)
    }

    pub fn get_or_create(
        &mut self,
        device: &ash::Device,
        caps: SamplerDeviceCaps,
        desc: SamplerDesc,
    ) -> Result<vk::Sampler, VulkanError> {
        self.get_or_insert_with(caps, desc, |info| {
            // SAFETY: `device` is a live logical device and `info` has no borrowed pointers.
            unsafe { device.create_sampler(info, None) }
                .map_err(|err| VulkanError::driver(GfxOperation::CreateSampler, err))
        })
    }

    pub fn destroy_all(&mut self, device: &ash::Device) {
        for (_, sampler) in self.entries.drain() {
            // SAFETY: Device is idle during shutdown before destroying cached samplers.
            unsafe { device.destroy_sampler(sampler, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::{self, Handle};
    use uvr_gfx_core::{
        CompareOp, GfxError, GpuFeatureFlags, SamplerAddressMode, SamplerBorderColor, SamplerDesc,
        SamplerFilter,
    };

    use crate::sampler::{
        SamplerCache, SamplerDeviceCaps, canonicalize_sampler_desc, floor_clamp_anisotropy_u8,
        sampler_create_info_from_canonical,
    };

    #[test]
    fn floors_and_clamps_hardware_anisotropy_in_constant_time() {
        for n in 1u8..=u8::MAX {
            assert_eq!(floor_clamp_anisotropy_u8(f32::from(n)), n);
        }
        assert_eq!(floor_clamp_anisotropy_u8(1.999), 1);
        assert_eq!(floor_clamp_anisotropy_u8(7.5), 7);
        assert_eq!(floor_clamp_anisotropy_u8(15.999), 15);
        assert_eq!(floor_clamp_anisotropy_u8(254.999), 254);
        assert_eq!(floor_clamp_anisotropy_u8(512.0), u8::MAX);
        assert_eq!(floor_clamp_anisotropy_u8(0.0), 1);
        assert_eq!(floor_clamp_anisotropy_u8(-4.0), 1);
        assert_eq!(floor_clamp_anisotropy_u8(f32::NAN), 1);
        assert_eq!(floor_clamp_anisotropy_u8(f32::INFINITY), 1);
    }

    #[test]
    fn sampler_create_info_honors_mirror_clamp_feature_and_sanitizes_lods() {
        let restricted = SamplerDeviceCaps {
            anisotropy_enabled: false,
            max_sampler_anisotropy: 1.0,
            max_sampler_lod_bias: 4.0,
            mirror_clamp_to_edge_enabled: false,
        };
        let mirror_desc = SamplerDesc {
            mag_filter: SamplerFilter::Nearest,
            min_filter: SamplerFilter::Linear,
            mipmap_mode: SamplerFilter::Nearest,
            address_u: SamplerAddressMode::MirrorClampToEdge,
            address_v: SamplerAddressMode::ClampToBorder,
            address_w: SamplerAddressMode::Repeat,
            mip_lod_bias_bits: f32::NAN.to_bits(),
            anisotropy_enable: true,
            max_anisotropy: 16,
            compare_op: Some(CompareOp::LessOrEqual),
            min_lod_bits: (-3.0f32).to_bits(),
            max_lod_bits: f32::INFINITY.to_bits(),
            border_color: SamplerBorderColor::OpaqueWhite,
        };
        assert_eq!(
            canonicalize_sampler_desc(restricted, mirror_desc).err(),
            Some(GfxError::UnsupportedFeature {
                missing: GpuFeatureFlags::SAMPLER_MIRROR_CLAMP_TO_EDGE,
            })
        );

        let clamped_desc = SamplerDesc {
            address_u: SamplerAddressMode::ClampToEdge,
            ..mirror_desc
        };
        let Ok(canon) = canonicalize_sampler_desc(restricted, clamped_desc) else {
            panic!("expected valid clamped sampler description");
        };
        let info = sampler_create_info_from_canonical(canon);
        assert_eq!(info.mag_filter, vk::Filter::NEAREST);
        assert_eq!(info.min_filter, vk::Filter::LINEAR);
        assert_eq!(info.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
        assert_eq!(info.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(info.address_mode_v, vk::SamplerAddressMode::CLAMP_TO_BORDER);
        assert_eq!(info.address_mode_w, vk::SamplerAddressMode::REPEAT);
        assert_eq!(info.mip_lod_bias.to_bits(), 0.0f32.to_bits());
        assert_eq!(info.anisotropy_enable, vk::FALSE);
        assert_eq!(info.max_anisotropy.to_bits(), 1.0f32.to_bits());
        assert_eq!(info.compare_enable, vk::TRUE);
        assert_eq!(info.compare_op, vk::CompareOp::LESS_OR_EQUAL);
        assert_eq!(info.min_lod.to_bits(), 0.0f32.to_bits());
        assert_eq!(info.max_lod.to_bits(), vk::LOD_CLAMP_NONE.to_bits());
        assert_eq!(info.border_color, vk::BorderColor::FLOAT_OPAQUE_WHITE);

        let capable = SamplerDeviceCaps {
            anisotropy_enabled: true,
            max_sampler_anisotropy: 8.0,
            max_sampler_lod_bias: 2.0,
            mirror_clamp_to_edge_enabled: true,
        };
        let biased = SamplerDesc {
            mip_lod_bias_bits: 10.0f32.to_bits(),
            min_lod_bits: 4.0f32.to_bits(),
            max_lod_bits: 2.0f32.to_bits(),
            ..mirror_desc
        };
        let Ok(cap_canon) = canonicalize_sampler_desc(capable, biased) else {
            panic!("expected mirror_clamp_to_edge sampler to succeed when supported");
        };
        let cap_info = sampler_create_info_from_canonical(cap_canon);
        assert_eq!(
            cap_info.address_mode_u,
            vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
        );
        assert_eq!(cap_info.anisotropy_enable, vk::TRUE);
        assert_eq!(cap_info.max_anisotropy.to_bits(), 8.0f32.to_bits());
        assert_eq!(cap_info.mip_lod_bias.to_bits(), 2.0f32.to_bits());
        assert_eq!(cap_info.min_lod.to_bits(), 4.0f32.to_bits());
        assert_eq!(cap_info.max_lod.to_bits(), 4.0f32.to_bits());
    }

    fn default_sampler_desc() -> SamplerDesc {
        SamplerDesc {
            mag_filter: SamplerFilter::Linear,
            min_filter: SamplerFilter::Linear,
            mipmap_mode: SamplerFilter::Linear,
            address_u: SamplerAddressMode::ClampToEdge,
            address_v: SamplerAddressMode::ClampToEdge,
            address_w: SamplerAddressMode::ClampToEdge,
            mip_lod_bias_bits: 0.0f32.to_bits(),
            anisotropy_enable: false,
            max_anisotropy: 1,
            compare_op: None,
            min_lod_bits: 0.0f32.to_bits(),
            max_lod_bits: f32::MAX.to_bits(),
            border_color: SamplerBorderColor::TransparentBlack,
        }
    }

    #[test]
    fn sampler_cache_deduplicates_canonical_equivalents_without_downgrading_mirror_clamp() {
        let capable = SamplerDeviceCaps {
            anisotropy_enabled: true,
            max_sampler_anisotropy: 8.0,
            max_sampler_lod_bias: 15.0,
            mirror_clamp_to_edge_enabled: true,
        };
        let mut cache = SamplerCache::new();
        let mut created = 0u64;

        let first = SamplerDesc {
            address_u: SamplerAddressMode::MirrorClampToEdge,
            anisotropy_enable: true,
            max_anisotropy: 16,
            mip_lod_bias_bits: (-0.0f32).to_bits(),
            ..default_sampler_desc()
        };
        let equivalent = SamplerDesc {
            address_u: SamplerAddressMode::MirrorClampToEdge,
            anisotropy_enable: true,
            max_anisotropy: 8,
            mip_lod_bias_bits: 0.0f32.to_bits(),
            ..default_sampler_desc()
        };
        let clamp_to_edge = SamplerDesc {
            address_u: SamplerAddressMode::ClampToEdge,
            ..equivalent
        };

        let s1: Result<vk::Sampler, GfxError> = cache.get_or_insert_with(capable, first, |_| {
            created += 1;
            Ok(vk::Sampler::from_raw(created))
        });
        let s2: Result<vk::Sampler, GfxError> =
            cache.get_or_insert_with(capable, equivalent, |_| {
                created += 1;
                Ok(vk::Sampler::from_raw(created))
            });
        let s3: Result<vk::Sampler, GfxError> =
            cache.get_or_insert_with(capable, clamp_to_edge, |_| {
                created += 1;
                Ok(vk::Sampler::from_raw(created))
            });

        assert_eq!(created, 2);
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);

        let unsupported = SamplerDeviceCaps {
            mirror_clamp_to_edge_enabled: false,
            ..capable
        };
        let err: Result<vk::Sampler, GfxError> =
            cache.get_or_insert_with(unsupported, first, |_| {
                created += 1;
                Ok(vk::Sampler::from_raw(created))
            });
        assert_eq!(
            err,
            Err(GfxError::UnsupportedFeature {
                missing: GpuFeatureFlags::SAMPLER_MIRROR_CLAMP_TO_EDGE,
            })
        );
        assert_eq!(created, 2);
    }
}
