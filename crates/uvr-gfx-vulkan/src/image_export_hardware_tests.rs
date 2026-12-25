// SPDX-License-Identifier: MIT

#[path = "compare_sampling_hardware_tests.rs"]
mod compare_sampling;
#[path = "compare_sampling_audit_tests.rs"]
mod compare_sampling_audit;
#[path = "compare_sampling_audit_shaders.rs"]
mod compare_sampling_audit_shaders;
#[path = "compare_sampling_regression_tests.rs"]
mod compare_sampling_regressions;
#[path = "compare_sampling_writer_shaders.rs"]
mod compare_sampling_writer_shaders;
#[path = "compare_sampling_writers_tests.rs"]
mod compare_sampling_writers;
#[path = "image_reinterpret_hardware_tests.rs"]
mod reinterpret;
#[path = "image_export_hardware_rig.rs"]
mod rig;
#[path = "image_export_hardware_shaders.rs"]
mod shaders;

use uvr_gfx_core::{
    CompareOp, DepthStencilFlags, ImageDesc, ImageUsageFlags, MemoryRole, PixelFormat,
    RecordedGpuOp, ScissorOp,
};

use self::rig::{
    COLOR_USAGE, FULL_SCISSOR, ID_COUNT, SIDE, STENCIL, classifier_ops, clear_color,
    clear_depth_stencil, copy_region, create_buffer, create_image, depth_bits, depth_draw_ops,
    depth_draw_pipeline, export, image_desc, index, nz, read_words, run, unorm16_depth,
    unorm16_texels, write_bytes,
};
use super::{GatedDevice, must};

#[test]
#[ignore = "requires a Vulkan device"]
fn equal_depth_draws_shade_only_texels_classified_by_an_aliased_unorm16_storage_image() {
    let mut rig = GatedDevice::open();
    let classes = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::R16Unorm));
    let depth = create_image(
        &mut rig,
        &image_desc(SIDE, 1, 1, PixelFormat::D16UnormS8Uint),
    );
    let color = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba8Unorm));
    let pipeline = depth_draw_pipeline(
        &rig,
        CompareOp::Equal,
        DepthStencilFlags::DEPTH_ENABLE | DepthStencilFlags::STENCIL_ENABLE,
    );
    run(&mut rig, &[clear_depth_stencil(depth, 1.0, STENCIL)]);
    let mut classify = classifier_ops(&rig, classes);
    classify.push(export(classes, depth));
    run(&mut rig, &classify);

    let shaded = create_buffer(&mut rig, index(SIDE * SIDE) * 4, MemoryRole::Readback);
    for target_id in [0, 1, 42, 180] {
        let mut ops = vec![clear_color(color)];
        ops.extend(depth_draw_ops(
            pipeline,
            color,
            depth,
            &[(unorm16_depth(target_id), FULL_SCISSOR)],
        ));
        ops.push(RecordedGpuOp::CopyImageToBuffer(copy_region(
            color, shaded, SIDE, 0, 0,
        )));
        run(&mut rig, &ops);
        for (texel, rgba) in (0u32..).zip(read_words::<4>(&rig, shaded, SIDE * SIDE)) {
            let expected = if texel % ID_COUNT == target_id {
                [0xFF; 4]
            } else {
                [0; 4]
            };
            assert_eq!(rgba, expected, "texel {texel} for id {target_id}");
        }
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn rasterized_depth_exports_exact_texels_into_an_aliased_unorm16_image() {
    let mut rig = GatedDevice::open();
    let classes = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::R16Unorm));
    let depth = create_image(
        &mut rig,
        &image_desc(SIDE, 1, 1, PixelFormat::D16UnormS8Uint),
    );
    let color = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba8Unorm));
    let pipeline = depth_draw_pipeline(
        &rig,
        CompareOp::Always,
        DepthStencilFlags::DEPTH_ENABLE | DepthStencilFlags::DEPTH_WRITE_ALL,
    );
    let row_ids: Vec<u32> = (0..SIDE).map(|row| row * 1040).collect();
    let quads: Vec<(f32, ScissorOp)> = (0i32..)
        .zip(&row_ids)
        .map(|(y, &id)| {
            (
                f32::from(must(u16::try_from(id), "row id")) / 65_535.0,
                ScissorOp {
                    y,
                    height: 1,
                    ..FULL_SCISSOR
                },
            )
        })
        .collect();
    let mut ops = vec![clear_depth_stencil(depth, 1.0, STENCIL), clear_color(color)];
    ops.extend(depth_draw_ops(pipeline, color, depth, &quads));
    ops.push(export(depth, classes));
    run(&mut rig, &ops);

    let texels = unorm16_texels(&mut rig, classes, SIDE, 0, 0);
    let expected: Vec<u16> = row_ids
        .iter()
        .flat_map(|&id| [must(u16::try_from(id), "row id"); 64])
        .collect();
    assert_eq!(texels, expected);
}

#[test]
#[ignore = "requires a Vulkan device"]
fn every_unorm16_value_round_trips_through_depth_for_unorm_and_uint_images() {
    let side = 256;
    let values: Vec<u16> = (0..=u16::MAX).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let expected_depth: Vec<u32> = values
        .iter()
        .map(|&v| (f32::from(v) / 65_535.0).to_bits())
        .collect();
    let mut rig = GatedDevice::open();
    let staging = create_buffer(&mut rig, bytes.len(), MemoryRole::Upload);
    write_bytes(&rig, staging, &bytes);
    for color_format in [PixelFormat::R16Unorm, PixelFormat::R16Uint] {
        for depth_format in [PixelFormat::D16Unorm, PixelFormat::D16UnormS8Uint] {
            let source = create_image(&mut rig, &image_desc(side, 1, 1, color_format));
            let depth = create_image(&mut rig, &image_desc(side, 1, 1, depth_format));
            let returned = create_image(&mut rig, &image_desc(side, 1, 1, color_format));
            run(
                &mut rig,
                &[
                    RecordedGpuOp::CopyBufferToImage(copy_region(source, staging, side, 0, 0)),
                    export(source, depth),
                    export(depth, returned),
                ],
            );
            assert_eq!(
                depth_bits(&mut rig, depth, side, 0, 0),
                expected_depth,
                "{color_format:?} into {depth_format:?}"
            );
            assert_eq!(
                unorm16_texels(&mut rig, returned, side, 0, 0),
                values,
                "{depth_format:?} into {color_format:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn every_mip_and_layer_of_float32_aliases_exports_its_own_depth() {
    let (layers, mips) = (3, 3);
    let depth_of = |mip: u32, layer: u32| unorm16_depth(1 + mip * layers + layer);
    let mut rig = GatedDevice::open();
    for color_format in [PixelFormat::R32Float, PixelFormat::R32Uint] {
        for depth_format in [PixelFormat::D32Float, PixelFormat::D32FloatS8X24Uint] {
            let source = create_image(&mut rig, &image_desc(SIDE, layers, mips, color_format));
            let depth = create_image(&mut rig, &image_desc(SIDE, layers, mips, depth_format));
            let returned = create_image(&mut rig, &image_desc(SIDE, layers, mips, color_format));
            for mip in 0..mips {
                for layer in 0..layers {
                    let side = SIDE >> mip;
                    let bytes = depth_of(mip, layer)
                        .to_le_bytes()
                        .repeat(index(side * side));
                    let staging = create_buffer(&mut rig, bytes.len(), MemoryRole::Upload);
                    write_bytes(&rig, staging, &bytes);
                    run(
                        &mut rig,
                        &[RecordedGpuOp::CopyBufferToImage(copy_region(
                            source, staging, side, mip, layer,
                        ))],
                    );
                }
            }
            run(&mut rig, &[export(source, depth), export(depth, returned)]);
            for mip in 0..mips {
                for layer in 0..layers {
                    let side = SIDE >> mip;
                    let expected = vec![depth_of(mip, layer).to_bits(); index(side * side)];
                    for image in [depth, returned] {
                        assert_eq!(
                            depth_bits(&mut rig, image, side, mip, layer),
                            expected,
                            "{color_format:?}/{depth_format:?} mip {mip} layer {layer}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn multisampled_and_unrenderable_exports_are_skipped_without_touching_the_target() {
    let mut rig = GatedDevice::open();
    let depth = create_image(
        &mut rig,
        &image_desc(SIDE, 1, 1, PixelFormat::D16UnormS8Uint),
    );
    let multisampled = create_image(
        &mut rig,
        &ImageDesc {
            sample_count: nz(4),
            usage: COLOR_USAGE.difference(ImageUsageFlags::STORAGE),
            ..image_desc(SIDE, 1, 1, PixelFormat::R16Unorm)
        },
    );
    let unrelated = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba8Unorm));
    run(
        &mut rig,
        &[
            clear_depth_stencil(depth, 0.25, STENCIL),
            export(multisampled, depth),
            export(unrelated, depth),
            export(depth, depth),
        ],
    );
    assert!(
        depth_bits(&mut rig, depth, SIDE, 0, 0)
            .into_iter()
            .all(|bits| (f32::from_bits(bits) - 0.25).abs() < 1.0 / 65_535.0)
    );
}

#[test]
#[ignore = "requires a Vulkan device"]
fn non_unorm16_depth_values_pass_equal_without_quantization_round_trip() {
    let mut rig = GatedDevice::open();
    let depth = create_image(
        &mut rig,
        &image_desc(SIDE, 1, 1, PixelFormat::D16UnormS8Uint),
    );
    let color = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba8Unorm));
    let write_pipe = depth_draw_pipeline(
        &rig,
        CompareOp::Always,
        DepthStencilFlags::DEPTH_ENABLE | DepthStencilFlags::DEPTH_WRITE_ALL,
    );
    let equal_pipe = depth_draw_pipeline(&rig, CompareOp::Equal, DepthStencilFlags::DEPTH_ENABLE);
    let shaded = create_buffer(&mut rig, index(SIDE * SIDE) * 4, MemoryRole::Readback);
    for z in [0.3_f32, 0.7_f32, 0.123_456_f32] {
        let mut ops = vec![clear_depth_stencil(depth, 1.0, STENCIL), clear_color(color)];
        ops.extend(depth_draw_ops(
            write_pipe,
            color,
            depth,
            &[(z, FULL_SCISSOR)],
        ));
        ops.push(clear_color(color));
        ops.extend(depth_draw_ops(
            equal_pipe,
            color,
            depth,
            &[(z, FULL_SCISSOR)],
        ));
        ops.push(RecordedGpuOp::CopyImageToBuffer(copy_region(
            color, shaded, SIDE, 0, 0,
        )));
        run(&mut rig, &ops);
        let passed = read_words::<4>(&rig, shaded, SIDE * SIDE)
            .into_iter()
            .filter(|&rgba| rgba == [0xFF; 4])
            .count();
        assert_eq!(passed, index(SIDE * SIDE), "depth Equal failed for z={z}");
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn stencil_round_trips_bit_exact_between_d16s8_and_r8uint_while_preserving_depth() {
    let mut rig = GatedDevice::open();
    let (layers, mips) = (2u32, 3u32);
    let depth = create_image(
        &mut rig,
        &image_desc(SIDE, layers, mips, PixelFormat::D16UnormS8Uint),
    );
    let stencil_src = create_image(
        &mut rig,
        &image_desc(SIDE, layers, mips, PixelFormat::R8Uint),
    );
    let stencil_dst = create_image(
        &mut rig,
        &image_desc(SIDE, layers, mips, PixelFormat::R8Uint),
    );

    run(&mut rig, &[clear_depth_stencil(depth, 0.375, 0x55)]);
    run(&mut rig, &[export(depth, stencil_dst)]);
    let cleared_buf = create_buffer(&mut rig, index(SIDE * SIDE), MemoryRole::Readback);
    run(
        &mut rig,
        &[RecordedGpuOp::CopyImageToBuffer(copy_region(
            stencil_dst,
            cleared_buf,
            SIDE,
            0,
            0,
        ))],
    );
    let cleared_vals: Vec<u8> = read_words::<1>(&rig, cleared_buf, SIDE * SIDE)
        .into_iter()
        .map(|[v]| v)
        .collect();
    assert_eq!(cleared_vals, vec![0x55; index(SIDE * SIDE)]);

    let mut expected_subs = Vec::new();
    for mip in 0..mips {
        let side = SIDE >> mip;
        for layer in 0..layers {
            let len = index(side * side);
            let pattern: Vec<u8> = (0..len)
                .map(|i| {
                    u8::try_from((i + usize::try_from(mip * 37 + layer * 101).unwrap_or(0)) & 0xFF)
                        .unwrap_or(0)
                })
                .collect();
            let staging = create_buffer(&mut rig, len, MemoryRole::Upload);
            write_bytes(&rig, staging, &pattern);
            run(
                &mut rig,
                &[RecordedGpuOp::CopyBufferToImage(copy_region(
                    stencil_src,
                    staging,
                    side,
                    mip,
                    layer,
                ))],
            );
            expected_subs.push((mip, layer, side, pattern));
        }
    }

    run(
        &mut rig,
        &[export(stencil_src, depth), export(depth, stencil_dst)],
    );
    for (mip, layer, side, expected) in expected_subs {
        let readback = create_buffer(&mut rig, index(side * side), MemoryRole::Readback);
        run(
            &mut rig,
            &[RecordedGpuOp::CopyImageToBuffer(copy_region(
                stencil_dst,
                readback,
                side,
                mip,
                layer,
            ))],
        );
        let actual: Vec<u8> = read_words::<1>(&rig, readback, side * side)
            .into_iter()
            .map(|[v]| v)
            .collect();
        assert_eq!(
            actual, expected,
            "stencil mismatch at mip {mip} layer {layer}"
        );
    }
    assert!(
        depth_bits(&mut rig, depth, SIDE, 0, 0)
            .into_iter()
            .all(|bits| (f32::from_bits(bits) - 0.375).abs() < 1.0 / 65_535.0),
        "stencil export must preserve D16S8 depth aspect"
    );
}
