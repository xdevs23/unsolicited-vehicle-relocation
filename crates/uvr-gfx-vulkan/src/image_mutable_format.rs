// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{ImageComponentType, PixelFormat};

use crate::pixel_format::map_pixel_format;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MutableViewPolicy {
    None,
    SrgbSibling(vk::Format),
    BitCompatibleFamily([vk::Format; 3]),
    BitCompatibleWithSrgb([vk::Format; 4]),
}

impl MutableViewPolicy {
    #[must_use]
    pub(crate) fn allows_format(self, format: vk::Format) -> bool {
        match self {
            Self::None => false,
            Self::SrgbSibling(alt) => format == alt,
            Self::BitCompatibleFamily(family) => family.contains(&format),
            Self::BitCompatibleWithSrgb(family) => family.contains(&format),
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
                ImageComponentType::DepthCompare => None,
            },
            Self::None | Self::SrgbSibling(_) => None,
        }
    }

    #[must_use]
    pub(crate) fn format_list_slice<'a>(
        &'a self,
        primary: vk::Format,
        srgb_pair: &'a mut [vk::Format; 2],
    ) -> &'a [vk::Format] {
        match self {
            Self::None => &[],
            Self::SrgbSibling(alt) => {
                *srgb_pair = [primary, *alt];
                srgb_pair
            }
            Self::BitCompatibleFamily(family) => family,
            Self::BitCompatibleWithSrgb(family) => family,
        }
    }
}

#[must_use]
pub(crate) const fn bit_compatible_format_family(format: vk::Format) -> Option<[vk::Format; 3]> {
    match format {
        vk::Format::R8_UNORM | vk::Format::R8_UINT | vk::Format::R8_SINT => Some([
            vk::Format::R8_UNORM,
            vk::Format::R8_UINT,
            vk::Format::R8_SINT,
        ]),
        vk::Format::R16_SFLOAT | vk::Format::R16_UINT | vk::Format::R16_SINT => Some([
            vk::Format::R16_SFLOAT,
            vk::Format::R16_UINT,
            vk::Format::R16_SINT,
        ]),
        vk::Format::R8G8_UNORM | vk::Format::R8G8_UINT | vk::Format::R8G8_SINT => Some([
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8_UINT,
            vk::Format::R8G8_SINT,
        ]),
        vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT => Some([
            vk::Format::R32_SFLOAT,
            vk::Format::R32_UINT,
            vk::Format::R32_SINT,
        ]),
        vk::Format::R16G16_SFLOAT | vk::Format::R16G16_UINT | vk::Format::R16G16_SINT => Some([
            vk::Format::R16G16_SFLOAT,
            vk::Format::R16G16_UINT,
            vk::Format::R16G16_SINT,
        ]),
        vk::Format::R8G8B8A8_UNORM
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

pub(crate) fn select_bit_compatible_mutable_family(
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
    mut query_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Option<[vk::Format; 3]> {
    let mut required_features = vk::FormatFeatureFlags::empty();
    if usage.contains(vk::ImageUsageFlags::SAMPLED) {
        required_features |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
    }
    if usage.contains(vk::ImageUsageFlags::STORAGE) {
        required_features |= vk::FormatFeatureFlags::STORAGE_IMAGE;
    }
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

pub(crate) fn select_mutable_view_policy(
    requested: PixelFormat,
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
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
    let family = select_bit_compatible_mutable_family(primary, usage, query_features);
    let policy = match (srgb_sibling, family) {
        (Some(srgb), Some([float_fmt, uint_fmt, sint_fmt])) => {
            let srgb_entry = if [float_fmt, uint_fmt, sint_fmt].contains(&srgb) {
                primary
            } else {
                srgb
            };
            MutableViewPolicy::BitCompatibleWithSrgb([float_fmt, srgb_entry, uint_fmt, sint_fmt])
        }
        (Some(srgb), None) => MutableViewPolicy::SrgbSibling(srgb),
        (None, Some(fam)) => MutableViewPolicy::BitCompatibleFamily(fam),
        (None, None) => MutableViewPolicy::None,
    };
    (alt_color_format, policy)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use ash::vk::{self, Handle};
    use uvr_gfx_core::{
        ComponentSwizzle, ImageComponentType, ImageHandle, ImageViewKind, ImageViewSpec,
        PixelFormat,
    };

    use crate::image_mutable_format::{MutableViewPolicy, select_mutable_view_policy};
    use crate::image_views_custom::{
        CustomViewSource, ImageViewPlan, plan_custom_sampled_view, plan_custom_storage_view,
    };

    fn rgba8_features(fmt: vk::Format) -> vk::FormatFeatureFlags {
        match fmt {
            vk::Format::R8G8B8A8_SRGB => {
                vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT
            }
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_UINT | vk::Format::R8G8B8A8_SINT => {
                vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::STORAGE_IMAGE
                    | vk::FormatFeatureFlags::COLOR_ATTACHMENT
            }
            _ => vk::FormatFeatureFlags::empty(),
        }
    }

    #[test]
    fn rgba8_selects_combined_srgb_and_bit_compatible_policy() {
        let expected_family = [
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::R8G8B8A8_UINT,
            vk::Format::R8G8B8A8_SINT,
        ];
        let (alt_color, policy) = select_mutable_view_policy(
            PixelFormat::Rgba8Unorm,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            rgba8_features,
        );
        assert_eq!(alt_color, Some(vk::Format::R8G8B8A8_SRGB));
        assert_eq!(
            policy,
            MutableViewPolicy::BitCompatibleWithSrgb(expected_family)
        );
        for fmt in expected_family {
            assert!(policy.allows_format(fmt));
        }
        assert_eq!(
            policy.reinterpret_component(ImageComponentType::Float),
            Some(vk::Format::R8G8B8A8_UNORM)
        );
        assert_eq!(
            policy.reinterpret_component(ImageComponentType::Uint),
            Some(vk::Format::R8G8B8A8_UINT)
        );
        assert_eq!(
            policy.reinterpret_component(ImageComponentType::Sint),
            Some(vk::Format::R8G8B8A8_SINT)
        );
        let mut scratch = [vk::Format::UNDEFINED; 2];
        assert_eq!(
            policy.format_list_slice(vk::Format::R8G8B8A8_UNORM, &mut scratch),
            &expected_family
        );

        let (srgb_alt, srgb_policy) = select_mutable_view_policy(
            PixelFormat::Rgba8UnormSrgb,
            vk::Format::R8G8B8A8_SRGB,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            rgba8_features,
        );
        assert_eq!(srgb_alt, Some(vk::Format::R8G8B8A8_UNORM));
        assert_eq!(
            srgb_policy,
            MutableViewPolicy::BitCompatibleWithSrgb(expected_family)
        );
    }

    #[test]
    fn rgba8_plans_srgb_and_integer_reinterpreted_views() {
        let (alt_color, policy) = select_mutable_view_policy(
            PixelFormat::Rgba8Unorm,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            rgba8_features,
        );
        let src = CustomViewSource {
            handle: ImageHandle::new(NonZeroU64::MIN),
            image: vk::Image::from_raw(7),
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            create_flags: vk::ImageCreateFlags::MUTABLE_FORMAT
                | vk::ImageCreateFlags::EXTENDED_USAGE,
            samples: vk::SampleCountFlags::TYPE_1,
            pixel_format: PixelFormat::Rgba8Unorm,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            alt_color_format: alt_color,
            mutable_view_policy: policy,
            aspect: vk::ImageAspectFlags::COLOR,
            sampling_swizzle: None,
            mip_levels: 1,
            array_layers: 1,
            usage: vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        };
        let srgb_spec = ImageViewSpec {
            format: PixelFormat::Rgba8UnormSrgb,
            swizzle: [ComponentSwizzle::Identity; 4],
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        };
        let srgb_plan = plan_custom_sampled_view(
            &src,
            Some(srgb_spec),
            Some(ImageComponentType::Float),
            Some(ImageViewKind::Dim2D),
        );
        let Ok(ImageViewPlan::Custom(srgb_key)) = srgb_plan else {
            panic!("expected custom sRGB view, got {srgb_plan:?}");
        };
        assert_eq!(srgb_key.format, vk::Format::R8G8B8A8_SRGB);

        let uint_plan = plan_custom_storage_view(
            &src,
            None,
            Some(ImageComponentType::Uint),
            Some(ImageViewKind::Dim2D),
        );
        let Ok(ImageViewPlan::Custom(uint_key)) = uint_plan else {
            panic!("expected custom UINT storage view, got {uint_plan:?}");
        };
        assert_eq!(uint_key.format, vk::Format::R8G8B8A8_UINT);

        let sint_plan = plan_custom_sampled_view(
            &src,
            None,
            Some(ImageComponentType::Sint),
            Some(ImageViewKind::Dim2D),
        );
        let Ok(ImageViewPlan::Custom(sint_key)) = sint_plan else {
            panic!("expected custom SINT sampled view, got {sint_plan:?}");
        };
        assert_eq!(sint_key.format, vk::Format::R8G8B8A8_SINT);
    }
}
