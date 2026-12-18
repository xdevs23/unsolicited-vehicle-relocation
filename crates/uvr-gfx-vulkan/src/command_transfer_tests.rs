// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, BufferImageCopyOp, GfxError, ImageCopyOp, ImageHandle, PixelFormat,
};

use crate::command_transfer_validate::{
    ImageCopyTarget, block_layout_for_vk_format, check_image_copy_overlap, copy_ranges_overlap,
    image_boxes_overlap, plan_image_copy_region, validate_buffer_image_bounds,
    validate_image_copy_bounds,
};
use crate::pixel_format::map_pixel_format;

fn img_handle(id: u64) -> ImageHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("test image id must be non-zero");
    };
    ImageHandle::new(nz)
}

fn base_copy_op(src: ImageHandle, dst: ImageHandle, extent: [u32; 3]) -> ImageCopyOp {
    ImageCopyOp {
        src,
        src_mip: 0,
        src_layer: 0,
        src_offset: [0, 0, 0],
        dst,
        dst_mip: 0,
        dst_layer: 0,
        dst_offset: [0, 0, 0],
        extent,
    }
}

fn target_for_vk_format(
    handle: ImageHandle,
    pixel_format: PixelFormat,
    vk_format: vk::Format,
    extent: [u32; 3],
    mip_levels: u32,
    array_layers: u32,
) -> ImageCopyTarget {
    let Ok((block_bytes, block_extent)) =
        block_layout_for_vk_format(pixel_format, vk_format, vk::ImageAspectFlags::COLOR)
    else {
        panic!("expected valid color block layout for {pixel_format:?} ({vk_format:?})");
    };
    ImageCopyTarget {
        handle,
        pixel_format,
        extent: vk::Extent3D {
            width: extent[0],
            height: extent[1],
            depth: extent[2],
        },
        mip_levels,
        array_layers,
        block_bytes,
        block_extent,
    }
}

fn target_for_format(
    handle: ImageHandle,
    format: PixelFormat,
    extent: [u32; 3],
    mip_levels: u32,
    array_layers: u32,
) -> ImageCopyTarget {
    target_for_vk_format(
        handle,
        format,
        map_pixel_format(format),
        extent,
        mip_levels,
        array_layers,
    )
}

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
    let target = target_for_format(handle, PixelFormat::Rgba8Unorm, [64, 64, 4], 3, 2);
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
    let huge = target_for_format(handle, PixelFormat::Rgba8Unorm, [u32::MAX, 64, 1], 1, 1);
    let oob_offset = validate_image_copy_bounds(huge, 0, 0, [u32::MAX - 4, 0, 0], [1, 1, 1]);
    assert_eq!(
        oob_offset.map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle })
    );
}

#[test]
fn rejects_unsupported_format_or_aspect_block_extents() {
    assert_eq!(
        block_layout_for_vk_format(
            PixelFormat::Unknown,
            vk::Format::UNDEFINED,
            vk::ImageAspectFlags::COLOR,
        )
        .map_err(GfxError::from),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Unknown,
        })
    );
    assert_eq!(
        block_layout_for_vk_format(
            PixelFormat::Rgba8Unorm,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::DEPTH,
        )
        .map_err(GfxError::from),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Rgba8Unorm,
        })
    );
}

#[test]
fn validates_block_compressed_alignment_and_clamps_tail_mip_block_extents() {
    let handle = ImageHandle::new(NonZeroU64::MIN);
    let bc_target = target_for_format(handle, PixelFormat::Bc1Unorm, [8, 8, 1], 4, 1);
    assert_eq!((bc_target.block_bytes, bc_target.block_extent), (8, (4, 4)));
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

    let non_multiple = target_for_format(handle, PixelFormat::Bc1Unorm, [16, 16, 1], 1, 1);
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

    let odd_mip = target_for_format(handle, PixelFormat::Bc1Unorm, [6, 6, 1], 1, 1);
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
fn plans_compressed_and_uncompressed_image_copies_in_source_texels() {
    let h_src = img_handle(1);
    let h_dst = img_handle(2);
    let color = vk::ImageAspectFlags::COLOR;

    let rgba32 = target_for_format(h_src, PixelFormat::Rgba32Uint, [32, 32, 1], 6, 1);
    let bc7 = target_for_format(h_dst, PixelFormat::Bc7Unorm, [128, 128, 1], 8, 1);

    let uncomp_to_bc7 = base_copy_op(h_src, h_dst, [32, 32, 1]);
    let Ok(region) = plan_image_copy_region(rgba32, bc7, uncomp_to_bc7, color, color, false) else {
        panic!("R32G32B32A32_UINT 32x32 -> BC7 128x128 copy must succeed");
    };
    assert_eq!(
        region.extent,
        vk::Extent3D {
            width: 32,
            height: 32,
            depth: 1,
        }
    );

    let bc7_src = target_for_format(h_src, PixelFormat::Bc7Unorm, [128, 128, 1], 8, 1);
    let rgba32_dst = target_for_format(h_dst, PixelFormat::Rgba32Uint, [32, 32, 1], 6, 1);
    let bc7_to_uncomp = ImageCopyOp {
        extent: [128, 128, 1],
        ..uncomp_to_bc7
    };
    let Ok(rev_region) =
        plan_image_copy_region(bc7_src, rgba32_dst, bc7_to_uncomp, color, color, false)
    else {
        panic!("BC7 128x128 -> R32G32B32A32_UINT 32x32 copy must succeed");
    };
    assert_eq!(
        rev_region.extent,
        vk::Extent3D {
            width: 128,
            height: 128,
            depth: 1,
        }
    );

    let tail_uncomp_to_bc7 = ImageCopyOp {
        src_mip: 5,
        dst_mip: 6,
        extent: [1, 1, 1],
        ..uncomp_to_bc7
    };
    let Ok(tail_region) =
        plan_image_copy_region(rgba32, bc7, tail_uncomp_to_bc7, color, color, false)
    else {
        panic!("R32G32B32A32_UINT 1x1 -> BC7 2x2 tail mip copy must succeed");
    };
    assert_eq!(
        tail_region.extent,
        vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        }
    );

    let tail_bc7_to_uncomp = ImageCopyOp {
        src_mip: 6,
        dst_mip: 5,
        extent: [2, 2, 1],
        ..uncomp_to_bc7
    };
    let Ok(rev_tail_region) =
        plan_image_copy_region(bc7_src, rgba32_dst, tail_bc7_to_uncomp, color, color, false)
    else {
        panic!("BC7 2x2 tail mip -> R32G32B32A32_UINT 1x1 copy must succeed");
    };
    assert_eq!(
        rev_tail_region.extent,
        vk::Extent3D {
            width: 2,
            height: 2,
            depth: 1,
        }
    );
}

#[test]
fn rejects_mismatched_block_bytes_and_oob_compressed_copies() {
    let h_src = img_handle(1);
    let h_dst = img_handle(2);
    let color = vk::ImageAspectFlags::COLOR;

    let rgba32 = target_for_format(h_src, PixelFormat::Rgba32Uint, [32, 32, 1], 6, 1);
    let bc7 = target_for_format(h_dst, PixelFormat::Bc7Unorm, [128, 128, 1], 8, 1);
    let base_copy = base_copy_op(h_src, h_dst, [32, 32, 1]);

    let r32_src = target_for_format(h_src, PixelFormat::R32Uint, [32, 32, 1], 1, 1);
    assert_eq!(
        plan_image_copy_region(r32_src, bc7, base_copy, color, color, false)
            .map(|r| r.extent)
            .map_err(GfxError::from),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Bc7Unorm,
        })
    );

    let small_bc7 = target_for_format(h_dst, PixelFormat::Bc7Unorm, [64, 64, 1], 1, 1);
    assert_eq!(
        plan_image_copy_region(rgba32, small_bc7, base_copy, color, color, false)
            .map(|r| r.extent)
            .map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle: h_dst })
    );

    let misaligned_dst = ImageCopyOp {
        dst_offset: [2, 0, 0],
        extent: [1, 1, 1],
        ..base_copy
    };
    assert_eq!(
        plan_image_copy_region(rgba32, bc7, misaligned_dst, color, color, false)
            .map(|r| r.extent)
            .map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle: h_dst })
    );
}

#[test]
fn validates_copy_block_bytes_using_actual_vk_format_for_fallback_images() {
    let h_src = img_handle(1);
    let h_dst = img_handle(2);
    let color = vk::ImageAspectFlags::COLOR;
    let copy = base_copy_op(h_src, h_dst, [16, 16, 1]);

    let b5g6r5_fallback = target_for_vk_format(
        h_dst,
        PixelFormat::B5G6R5Unorm,
        vk::Format::R8G8B8A8_UNORM,
        [16, 16, 1],
        1,
        1,
    );
    let r16_src = target_for_format(h_src, PixelFormat::R16Uint, [16, 16, 1], 1, 1);
    let rgba8_src = target_for_format(h_src, PixelFormat::Rgba8Unorm, [16, 16, 1], 1, 1);
    assert_eq!(b5g6r5_fallback.block_bytes, 4);
    assert_eq!(
        plan_image_copy_region(r16_src, b5g6r5_fallback, copy, color, color, false)
            .map(|r| r.extent)
            .map_err(GfxError::from),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::B5G6R5Unorm,
        })
    );
    assert!(plan_image_copy_region(rgba8_src, b5g6r5_fallback, copy, color, color, false).is_ok());

    let b5g6r5_native = target_for_format(h_dst, PixelFormat::B5G6R5Unorm, [16, 16, 1], 1, 1);
    assert_eq!(b5g6r5_native.block_bytes, 2);
    assert!(plan_image_copy_region(r16_src, b5g6r5_native, copy, color, color, false).is_ok());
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
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::COLOR,
        )
        .is_ok()
    );
    assert_eq!(
        validate_buffer_image_bounds(
            op,
            64 + exact_needed - 1,
            PixelFormat::Rgba8Unorm,
            vk::Format::R8G8B8A8_UNORM,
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
        validate_buffer_image_bounds(
            op,
            4096,
            PixelFormat::Unknown,
            vk::Format::UNDEFINED,
            vk::ImageAspectFlags::COLOR,
        )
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
            vk::Format::R8G8B8A8_UNORM,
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
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::ImageAspectFlags::COLOR,
        )
        .map_err(GfxError::from),
        Err(GfxError::ImageCopyOutOfBounds { handle: img })
    );
}
