// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{ImageComponentType, ImageSubresourceRange, ImageViewKind};

use crate::image_view_compat::{
    matches_expected_component, resolve_expected_view_type, vk_format_component_type,
};

fn range(mips: u32, layers: u32) -> ImageSubresourceRange {
    ImageSubresourceRange {
        base_mip: 0,
        mip_count: mips,
        base_layer: 0,
        layer_count: layers,
    }
}

#[test]
fn classifies_color_depth_and_stencil_component_types() {
    let color = vk::ImageAspectFlags::COLOR;
    assert_eq!(
        vk_format_component_type(vk::Format::R8_UINT, color),
        Some(ImageComponentType::Uint)
    );
    assert_eq!(
        vk_format_component_type(vk::Format::R8_UNORM, color),
        Some(ImageComponentType::Float)
    );
    assert_eq!(
        vk_format_component_type(vk::Format::R8_SINT, color),
        Some(ImageComponentType::Sint)
    );
    assert_eq!(
        vk_format_component_type(vk::Format::BC7_UNORM_BLOCK, color),
        Some(ImageComponentType::Float)
    );
    assert_eq!(
        vk_format_component_type(vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::DEPTH),
        Some(ImageComponentType::Float)
    );
    assert_eq!(
        vk_format_component_type(
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::ImageAspectFlags::STENCIL
        ),
        Some(ImageComponentType::Uint)
    );
    assert!(matches_expected_component(
        vk::Format::D24_UNORM_S8_UINT,
        vk::ImageAspectFlags::DEPTH,
        Some(ImageComponentType::Float),
    ));
    assert!(matches_expected_component(
        vk::Format::D24_UNORM_S8_UINT,
        vk::ImageAspectFlags::STENCIL,
        Some(ImageComponentType::Uint),
    ));
    assert!(!matches_expected_component(
        vk::Format::R8_UINT,
        color,
        Some(ImageComponentType::Float),
    ));
    assert!(!matches_expected_component(
        vk::Format::UNDEFINED,
        color,
        Some(ImageComponentType::Float),
    ));
    assert!(matches_expected_component(
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::ImageAspectFlags::DEPTH,
        Some(ImageComponentType::DepthCompare),
    ));
    assert!(!matches_expected_component(
        vk::Format::R32_SFLOAT,
        color,
        Some(ImageComponentType::DepthCompare),
    ));
    assert!(matches_expected_component(
        vk::Format::R32_UINT,
        color,
        Some(ImageComponentType::AtomicUint),
    ));
    assert!(!matches_expected_component(
        vk::Format::R8_UINT,
        color,
        Some(ImageComponentType::AtomicUint),
    ));
    assert!(matches_expected_component(
        vk::Format::R64_UINT,
        color,
        Some(ImageComponentType::AtomicUint64),
    ));
    assert!(!matches_expected_component(
        vk::Format::R32G32_UINT,
        color,
        Some(ImageComponentType::AtomicUint64),
    ));
    assert!(!matches_expected_component(
        vk::Format::R32_UINT,
        color,
        Some(ImageComponentType::AtomicUint64),
    ));
}

#[test]
fn resolves_compatible_view_types_and_rejects_mismatched_dimensions() {
    let no_flags = vk::ImageCreateFlags::empty();
    let s1 = vk::SampleCountFlags::TYPE_1;
    assert_eq!(
        resolve_expected_view_type(
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            no_flags,
            s1,
            range(1, 1),
            Some(ImageViewKind::Dim2DArray),
        ),
        Some((vk::ImageViewType::TYPE_2D_ARRAY, range(1, 1)))
    );
    assert_eq!(
        resolve_expected_view_type(
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D_ARRAY,
            no_flags,
            s1,
            range(3, 4),
            Some(ImageViewKind::Dim2D),
        ),
        Some((vk::ImageViewType::TYPE_2D, range(3, 1)))
    );
    for bad_3d_kind in [ImageViewKind::Dim2D, ImageViewKind::Dim2DArray] {
        assert_eq!(
            resolve_expected_view_type(
                vk::ImageType::TYPE_3D,
                vk::ImageViewType::TYPE_3D,
                vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE,
                s1,
                range(1, 1),
                Some(bad_3d_kind),
            ),
            None
        );
    }
    assert_eq!(
        resolve_expected_view_type(
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D_ARRAY,
            no_flags,
            s1,
            range(1, 6),
            Some(ImageViewKind::Cube),
        ),
        None
    );
    assert_eq!(
        resolve_expected_view_type(
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
            s1,
            range(1, 12),
            Some(ImageViewKind::Cube),
        ),
        Some((vk::ImageViewType::CUBE, range(1, 6)))
    );
}

#[test]
fn enforces_sample_count_matching_for_msaa_view_kinds() {
    let no_flags = vk::ImageCreateFlags::empty();
    let s1 = vk::SampleCountFlags::TYPE_1;
    let s4 = vk::SampleCountFlags::TYPE_4;
    assert_eq!(
        resolve_expected_view_type(
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            no_flags,
            s4,
            range(1, 4),
            Some(ImageViewKind::Dim2DMs),
        ),
        Some((vk::ImageViewType::TYPE_2D, range(1, 1)))
    );
    assert_eq!(
        resolve_expected_view_type(
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D_ARRAY,
            no_flags,
            s4,
            range(1, 4),
            Some(ImageViewKind::Dim2DArrayMs),
        ),
        Some((vk::ImageViewType::TYPE_2D_ARRAY, range(1, 4)))
    );
    assert_eq!(
        resolve_expected_view_type(
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            no_flags,
            s1,
            range(1, 1),
            Some(ImageViewKind::Dim2DMs),
        ),
        None
    );
    assert_eq!(
        resolve_expected_view_type(
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            no_flags,
            s4,
            range(1, 1),
            Some(ImageViewKind::Dim2D),
        ),
        None
    );
}
