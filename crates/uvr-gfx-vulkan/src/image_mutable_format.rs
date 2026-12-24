// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{ImageComponentType, PixelFormat};

use crate::pixel_format::map_pixel_format;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MutableViewPolicy {
    None,
    SrgbSibling(vk::Format),
    AtomicUint64Only,
    BitCompatibleFamily([vk::Format; 3]),
    BitCompatibleWithAtomicUint64([vk::Format; 4]),
    BitCompatibleWithSrgb([vk::Format; 4]),
    BitCompatibleList {
        formats: [vk::Format; 6],
        len: u8,
        atomic_u64: bool,
    },
}

impl MutableViewPolicy {
    #[must_use]
    pub(crate) fn allows_format(self, format: vk::Format) -> bool {
        match self {
            Self::None => false,
            Self::SrgbSibling(alt) => format == alt,
            Self::AtomicUint64Only => format == vk::Format::R64_UINT,
            Self::BitCompatibleFamily(family) => family.contains(&format),
            Self::BitCompatibleWithAtomicUint64(family) | Self::BitCompatibleWithSrgb(family) => {
                family.contains(&format)
            }
            Self::BitCompatibleList { formats, len, .. } => {
                formats[..usize::from(len)].contains(&format)
            }
        }
    }

    #[must_use]
    pub(crate) const fn reinterpret_component(
        self,
        expected: ImageComponentType,
    ) -> Option<vk::Format> {
        match self {
            Self::BitCompatibleFamily([float_fmt, uint_fmt, sint_fmt])
            | Self::BitCompatibleWithSrgb([float_fmt, _, uint_fmt, sint_fmt]) => match expected {
                ImageComponentType::Float => Some(float_fmt),
                ImageComponentType::Uint | ImageComponentType::AtomicUint => Some(uint_fmt),
                ImageComponentType::Sint => Some(sint_fmt),
                ImageComponentType::DepthCompare | ImageComponentType::AtomicUint64 => None,
            },
            Self::BitCompatibleWithAtomicUint64([float_fmt, uint_fmt, sint_fmt, atomic64_fmt]) => {
                match expected {
                    ImageComponentType::Float => Some(float_fmt),
                    ImageComponentType::Uint | ImageComponentType::AtomicUint => Some(uint_fmt),
                    ImageComponentType::Sint => Some(sint_fmt),
                    ImageComponentType::AtomicUint64 => Some(atomic64_fmt),
                    ImageComponentType::DepthCompare => None,
                }
            }
            Self::BitCompatibleList {
                formats: [float_fmt, uint_fmt, sint_fmt, ..],
                atomic_u64,
                ..
            } => match expected {
                ImageComponentType::Float => Some(float_fmt),
                ImageComponentType::Uint | ImageComponentType::AtomicUint => Some(uint_fmt),
                ImageComponentType::Sint => Some(sint_fmt),
                ImageComponentType::AtomicUint64 if atomic_u64 => Some(vk::Format::R64_UINT),
                ImageComponentType::DepthCompare | ImageComponentType::AtomicUint64 => None,
            },
            Self::AtomicUint64Only => match expected {
                ImageComponentType::AtomicUint64 => Some(vk::Format::R64_UINT),
                ImageComponentType::Float
                | ImageComponentType::Uint
                | ImageComponentType::Sint
                | ImageComponentType::DepthCompare
                | ImageComponentType::AtomicUint => None,
            },
            Self::None | Self::SrgbSibling(_) => None,
        }
    }

    #[must_use]
    pub(crate) fn format_list_slice<'a>(
        &'a self,
        primary: vk::Format,
        pair_scratch: &'a mut [vk::Format; 2],
    ) -> &'a [vk::Format] {
        match self {
            Self::None => &[],
            Self::SrgbSibling(alt) => {
                *pair_scratch = [primary, *alt];
                pair_scratch
            }
            Self::AtomicUint64Only => {
                *pair_scratch = [primary, vk::Format::R64_UINT];
                pair_scratch
            }
            Self::BitCompatibleFamily(family) => family,
            Self::BitCompatibleWithAtomicUint64(family) | Self::BitCompatibleWithSrgb(family) => {
                family
            }
            Self::BitCompatibleList { formats, len, .. } => &formats[..usize::from(*len)],
        }
    }
}

const fn is_64bit_texel_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R32G32_SFLOAT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::R16G16B16A16_SNORM
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
    )
}

#[must_use]
pub(crate) const fn bit_compatible_format_family(format: vk::Format) -> Option<[vk::Format; 3]> {
    match format {
        vk::Format::R8_UNORM | vk::Format::R8_SNORM | vk::Format::R8_UINT | vk::Format::R8_SINT => {
            Some([
                vk::Format::R8_UNORM,
                vk::Format::R8_UINT,
                vk::Format::R8_SINT,
            ])
        }
        vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT => Some([
            vk::Format::R16_SFLOAT,
            vk::Format::R16_UINT,
            vk::Format::R16_SINT,
        ]),
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT => Some([
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8_UINT,
            vk::Format::R8G8_SINT,
        ]),
        vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT => Some([
            vk::Format::R32_SFLOAT,
            vk::Format::R32_UINT,
            vk::Format::R32_SINT,
        ]),
        vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT => Some([
            vk::Format::R16G16_SFLOAT,
            vk::Format::R16G16_UINT,
            vk::Format::R16G16_SINT,
        ]),
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT => Some([
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_UINT,
            vk::Format::R8G8B8A8_SINT,
        ]),
        vk::Format::R32G32_SFLOAT | vk::Format::R32G32_UINT | vk::Format::R32G32_SINT => Some([
            vk::Format::R32G32_SFLOAT,
            vk::Format::R32G32_UINT,
            vk::Format::R32G32_SINT,
        ]),
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT => Some([
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16B16A16_UINT,
            vk::Format::R16G16B16A16_SINT,
        ]),
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => Some([
            vk::Format::R32G32B32A32_SFLOAT,
            vk::Format::R32G32B32A32_UINT,
            vk::Format::R32G32B32A32_SINT,
        ]),
        _ => None,
    }
}

const fn extra_normalized_siblings(format: vk::Format) -> &'static [vk::Format] {
    match format {
        vk::Format::R8_UNORM | vk::Format::R8_SNORM | vk::Format::R8_UINT | vk::Format::R8_SINT => {
            &[vk::Format::R8_SNORM]
        }
        vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT => &[vk::Format::R16_UNORM, vk::Format::R16_SNORM],
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT => &[vk::Format::R8G8_SNORM],
        vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT => &[vk::Format::R16G16_UNORM, vk::Format::R16G16_SNORM],
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT => &[vk::Format::R8G8B8A8_SNORM],
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT => &[
            vk::Format::R16G16B16A16_UNORM,
            vk::Format::R16G16B16A16_SNORM,
        ],
        _ => &[],
    }
}

#[must_use]
pub(crate) const fn is_sampled_only_format(format: vk::Format) -> bool {
    matches!(format, vk::Format::E5B9G9R9_UFLOAT_PACK32)
}

fn sampled_only_sibling(
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
    query_features: &mut impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Option<vk::Format> {
    let sibling = match primary {
        vk::Format::R32_UINT => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        _ => return None,
    };
    (usage.contains(vk::ImageUsageFlags::SAMPLED)
        && query_features(sibling).contains(vk::FormatFeatureFlags::SAMPLED_IMAGE))
    .then_some(sibling)
}

fn required_mutable_features(usage: vk::ImageUsageFlags) -> vk::FormatFeatureFlags {
    let mut required_features = vk::FormatFeatureFlags::empty();
    if usage.contains(vk::ImageUsageFlags::SAMPLED) {
        required_features |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
    }
    if usage.contains(vk::ImageUsageFlags::STORAGE) {
        required_features |= vk::FormatFeatureFlags::STORAGE_IMAGE;
    }
    required_features
}

pub(crate) fn select_bit_compatible_mutable_family(
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
    mut query_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Option<[vk::Format; 3]> {
    let required_features = required_mutable_features(usage);
    if required_features.is_empty() {
        return None;
    }
    let family = bit_compatible_format_family(primary)?;
    let supported = family
        .into_iter()
        .all(|fmt| fmt == primary || query_features(fmt).contains(required_features));
    supported.then_some(family)
}

fn find_srgb_sibling_format(
    requested: PixelFormat,
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
    required_usage: vk::ImageUsageFlags,
    required_feature: vk::FormatFeatureFlags,
    query_features: &mut impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Option<vk::Format> {
    if !usage.contains(required_usage) {
        return None;
    }
    let sibling = requested.srgb_unorm_sibling()?;
    let sibling_vk = map_pixel_format(sibling);
    if sibling_vk == vk::Format::UNDEFINED || sibling_vk == primary {
        return None;
    }
    query_features(sibling_vk)
        .contains(required_feature)
        .then_some(sibling_vk)
}

fn build_bit_compatible_list(
    family: [vk::Format; 3],
    extras: impl IntoIterator<Item = vk::Format>,
    atomic_u64: bool,
) -> MutableViewPolicy {
    let mut formats = [vk::Format::UNDEFINED; 6];
    formats[..3].copy_from_slice(&family);
    let mut len = 3usize;
    for fmt in extras {
        if !formats[..len].contains(&fmt) && len < formats.len() {
            formats[len] = fmt;
            len += 1;
        }
    }
    if atomic_u64 && !formats[..len].contains(&vk::Format::R64_UINT) && len < formats.len() {
        formats[len] = vk::Format::R64_UINT;
        len += 1;
    }
    MutableViewPolicy::BitCompatibleList {
        formats,
        len: u8::try_from(len).unwrap_or(6),
        atomic_u64,
    }
}

pub(crate) fn select_mutable_view_policy(
    requested: PixelFormat,
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
    shader_image_int64_atomics: bool,
    mut query_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> (Option<vk::Format>, MutableViewPolicy) {
    let alt_color_format = find_srgb_sibling_format(
        requested,
        primary,
        usage,
        vk::ImageUsageFlags::COLOR_ATTACHMENT,
        vk::FormatFeatureFlags::COLOR_ATTACHMENT,
        &mut query_features,
    );
    let srgb_sibling = alt_color_format.or_else(|| {
        find_srgb_sibling_format(
            requested,
            primary,
            usage,
            vk::ImageUsageFlags::SAMPLED,
            vk::FormatFeatureFlags::SAMPLED_IMAGE,
            &mut query_features,
        )
    });
    let supports_atomic_u64 = shader_image_int64_atomics
        && usage.contains(vk::ImageUsageFlags::STORAGE)
        && is_64bit_texel_format(primary)
        && query_features(vk::Format::R64_UINT).contains(
            vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC,
        );
    let family = select_bit_compatible_mutable_family(primary, usage, &mut query_features);
    let required_features = required_mutable_features(usage);
    let mut extra_siblings: Vec<vk::Format> = if required_features.is_empty() {
        Vec::new()
    } else {
        extra_normalized_siblings(primary)
            .iter()
            .copied()
            .filter(|&fmt| fmt == primary || query_features(fmt).contains(required_features))
            .collect()
    };
    extra_siblings.extend(sampled_only_sibling(primary, usage, &mut query_features));
    let policy = match (srgb_sibling, family, supports_atomic_u64) {
        (Some(srgb), Some(family), _) => {
            let srgb_entry = if family.contains(&srgb) {
                primary
            } else {
                srgb
            };
            if extra_siblings.is_empty() {
                MutableViewPolicy::BitCompatibleWithSrgb([
                    family[0], srgb_entry, family[1], family[2],
                ])
            } else {
                build_bit_compatible_list(
                    family,
                    std::iter::once(srgb_entry).chain(extra_siblings),
                    false,
                )
            }
        }
        (Some(srgb), None, _) => MutableViewPolicy::SrgbSibling(srgb),
        (None, Some(family), atomic_u64) => {
            if extra_siblings.is_empty() {
                if atomic_u64 {
                    MutableViewPolicy::BitCompatibleWithAtomicUint64([
                        family[0],
                        family[1],
                        family[2],
                        vk::Format::R64_UINT,
                    ])
                } else {
                    MutableViewPolicy::BitCompatibleFamily(family)
                }
            } else {
                build_bit_compatible_list(family, extra_siblings, atomic_u64)
            }
        }
        (None, None, true) => MutableViewPolicy::AtomicUint64Only,
        (None, None, false) => MutableViewPolicy::None,
    };
    (alt_color_format, policy)
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "image_mutable_format_tests.rs"]
mod tests;
