// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, BufferImageCopyOp, GfxError, ImageCopyOp, ImageHandle, PixelFormat,
};

use crate::command_transfer::{
    ImageCopyTarget, block_extent_for_format, check_image_copy_overlap, copy_ranges_overlap,
    image_boxes_overlap, validate_buffer_image_bounds, validate_image_copy_bounds,
};

#[test]
fn copy_ranges_overlap_detects_aliasing_and_allows_adjacent() {
    assert!(!copy_ranges_overlap(0, 0, 0));
    assert!(!copy_ranges_overlap(0, 64, 64));
    assert!(!copy_ranges_overlap(64, 0, 64));
    assert!(copy_ranges_overlap(0, 0, 64));
    assert!(copy_ranges_overlap(0, 32, 64));
    assert!(copy_ranges_overlap(32, 0, 64));
}

#[test]
fn validates_image_copy_bounds_and_rejects_overflowing_offsets() {
    let handle = ImageHandle::new(NonZeroU64::MIN);
    let target = ImageCopyTarget {
        handle,
        extent: vk::Extent3D {
            width: 64,
            height: 64,
            depth: 4,
        },
        mip_levels: 3,
        array_layers: 2,
        block_extent: (1, 1),
    };
    assert_eq!(
        validate_image_copy_bounds(target, 1, 1, [8, 12, 1], [16, 16, 1]).ok(),
        Some((
            vk::Offset3D { x: 8, y: 12, z: 1 },
            vk::Extent3D {
                width: 16,
                height: 16,
                depth: 1,
            },
        ))
    );
    let oob_extent = validate_image_copy_bounds(target, 1, 0, [20, 0, 0], [16, 16, 1]);
    assert_eq!(
        oob_extent.map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle })
    );
    let huge = ImageCopyTarget {
        handle,
        extent: vk::Extent3D {
            width: u32::MAX,
            height: 64,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        block_extent: (1, 1),
    };
    let oob_offset = validate_image_copy_bounds(huge, 0, 0, [u32::MAX - 4, 0, 0], [1, 1, 1]);
    assert_eq!(
        oob_offset.map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle })
    );
}

#[test]
fn rejects_unsupported_format_or_aspect_block_extents() {
    assert_eq!(
        block_extent_for_format(PixelFormat::Unknown, vk::ImageAspectFlags::COLOR)
            .map_err(GfxError::from),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Unknown,
        })
    );
    assert_eq!(
        block_extent_for_format(PixelFormat::Rgba8Unorm, vk::ImageAspectFlags::DEPTH)
            .map_err(GfxError::from),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Rgba8Unorm,
        })
    );
}

#[test]
fn validates_block_compressed_alignment_and_clamps_tail_mip_block_extents() {
    let handle = ImageHandle::new(NonZeroU64::MIN);
    let Ok(block_extent) =
        block_extent_for_format(PixelFormat::Bc1Unorm, vk::ImageAspectFlags::COLOR)
    else {
        panic!("expected BC1 block extent");
    };
    assert_eq!(block_extent, (4, 4));
    let bc_target = ImageCopyTarget {
        handle,
        extent: vk::Extent3D {
            width: 8,
            height: 8,
            depth: 1,
        },
        mip_levels: 4,
        array_layers: 1,
        block_extent,
    };
    assert_eq!(
        validate_image_copy_bounds(bc_target, 2, 0, [0, 0, 0], [4, 4, 1]).ok(),
        Some((
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Extent3D {
                width: 2,
                height: 2,
                depth: 1,
            },
        ))
    );
    assert_eq!(
        validate_image_copy_bounds(bc_target, 3, 0, [0, 0, 0], [4, 4, 1]).ok(),
        Some((
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
        ))
    );
    assert_eq!(
        validate_image_copy_bounds(bc_target, 2, 0, [0, 0, 0], [8, 4, 1]).map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle })
    );

    let non_multiple = ImageCopyTarget {
        handle,
        extent: vk::Extent3D {
            width: 16,
            height: 16,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        block_extent,
    };
    assert_eq!(
        validate_image_copy_bounds(non_multiple, 0, 0, [2, 0, 0], [4, 4, 1])
            .map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle })
    );
    assert_eq!(
        validate_image_copy_bounds(non_multiple, 0, 0, [0, 0, 0], [2, 4, 1])
            .map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle })
    );

    let odd_mip = ImageCopyTarget {
        handle,
        extent: vk::Extent3D {
            width: 6,
            height: 6,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        block_extent,
    };
    assert_eq!(
        validate_image_copy_bounds(odd_mip, 0, 0, [4, 4, 0], [4, 4, 1]).ok(),
        Some((
            vk::Offset3D { x: 4, y: 4, z: 0 },
            vk::Extent3D {
                width: 2,
                height: 2,
                depth: 1,
            },
        ))
    );
}

#[test]
fn overlapping_same_subresource_copy_returns_dedicated_error_variant() {
    let img = ImageHandle::new(NonZeroU64::MIN);
    let overlapping = ImageCopyOp {
        src: img,
        src_mip: 1,
        src_layer: 2,
        src_offset: [0, 0, 0],
        dst: img,
        dst_mip: 1,
        dst_layer: 2,
        dst_offset: [8, 8, 0],
        extent: [16, 16, 1],
    };
    assert_eq!(
        check_image_copy_overlap(true, overlapping, overlapping.extent).map_err(GfxError::from),
        Err(GfxError::OverlappingImageCopy {
            handle: img,
            mip_level: 1,
            array_layer: 2,
        })
    );
    assert!(check_image_copy_overlap(false, overlapping, overlapping.extent).is_ok());

    let diff_mip = ImageCopyOp {
        dst_mip: 0,
        ..overlapping
    };
    assert!(check_image_copy_overlap(true, diff_mip, diff_mip.extent).is_ok());

    let disjoint = ImageCopyOp {
        dst_offset: [16, 0, 0],
        ..overlapping
    };
    assert!(check_image_copy_overlap(true, disjoint, disjoint.extent).is_ok());
}

#[test]
fn detects_overlapping_3d_image_boxes_and_validates_buffer_image_bounds() {
    assert!(!image_boxes_overlap([0, 0, 0], [16, 0, 0], [16, 16, 1]));
    assert!(!image_boxes_overlap([0, 0, 0], [0, 0, 1], [16, 16, 1]));
    assert!(image_boxes_overlap([0, 0, 0], [8, 8, 0], [16, 16, 1]));

    let buf = BufferHandle::new(NonZeroU64::MIN);
    let img = ImageHandle::new(NonZeroU64::MIN);
    let op = BufferImageCopyOp {
        buffer: buf,
        buffer_offset: 64,
        row_length_texels: 16,
        image_height_texels: 4,
        image: img,
        mip_level: 0,
        array_layer: 0,
        image_offset: [0, 0, 0],
        image_extent: [8, 4, 1],
    };
    let exact_needed = 3 * (16 * 4) + 8 * 4;
    assert!(
        validate_buffer_image_bounds(
            op,
            64 + exact_needed,
            PixelFormat::Rgba8Unorm,
            vk::ImageAspectFlags::COLOR,
        )
        .is_ok()
    );
    assert_eq!(
        validate_buffer_image_bounds(
            op,
            64 + exact_needed - 1,
            PixelFormat::Rgba8Unorm,
            vk::ImageAspectFlags::COLOR,
        )
        .map_err(GfxError::from),
        Err(GfxError::UploadOutOfBounds {
            offset: 64,
            len: exact_needed,
            buffer_size: 64 + exact_needed - 1,
        })
    );
    assert_eq!(
        validate_buffer_image_bounds(op, 4096, PixelFormat::Unknown, vk::ImageAspectFlags::COLOR,)
            .map_err(GfxError::from),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Unknown,
        })
    );
    assert_eq!(
        validate_buffer_image_bounds(
            op,
            4096,
            PixelFormat::Rgba8Unorm,
            vk::ImageAspectFlags::DEPTH,
        )
        .map_err(GfxError::from),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Rgba8Unorm,
        })
    );
    let misaligned_bc = BufferImageCopyOp {
        row_length_texels: 10,
        image_extent: [8, 4, 1],
        ..op
    };
    assert_eq!(
        validate_buffer_image_bounds(
            misaligned_bc,
            4096,
            PixelFormat::Bc1Unorm,
            vk::ImageAspectFlags::COLOR,
        )
        .map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle: img })
    );
}
