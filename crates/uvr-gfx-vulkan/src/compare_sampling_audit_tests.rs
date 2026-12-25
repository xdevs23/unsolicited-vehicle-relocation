// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    BindDescriptorsOp, BufferImageCopyOp, ClearColorOp, CompareOp, ComponentSwizzle,
    DescriptorBindingWrite, DescriptorResourceRef, DispatchOp, ImageDesc, ImageDimension,
    ImageViewKind, ImageViewSpec, MemoryRole, PixelFormat, PushConstantsOp, RecordedGpuOp,
};

use super::super::{GatedDevice, must};
use super::compare_sampling::{lit, mip_view, nearest_sampler};
use super::compare_sampling_audit_shaders::{
    compare_2d_push_shader, compare_pipeline, cube_compare_shader, encode_f16, run_compare_2d,
};
use super::rig::{
    COLOR_USAGE, copy_region, create_buffer, create_image, image_desc, nz, read_words, run,
    write_bytes,
};

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_sampling_preserves_unclamped_float_values_outside_unit_range() {
    let values = [5.0_f32, 2.0, -2.0, -0.5];
    let mut rig = GatedDevice::open();
    let pipeline = compare_pipeline(&rig, ImageViewKind::Dim2D, 12, &compare_2d_push_shader());
    for format in [PixelFormat::R32Float, PixelFormat::R16Float] {
        let source = create_image(&mut rig, &image_desc(4, 1, 1, format));
        let bytes: Vec<u8> = (0..16)
            .flat_map(|i| {
                let v = values[i % 4];
                match format {
                    PixelFormat::R32Float => v.to_le_bytes().to_vec(),
                    PixelFormat::R16Float => encode_f16(v).to_le_bytes().to_vec(),
                    _ => unreachable!(),
                }
            })
            .collect();
        let staging = create_buffer(&mut rig, bytes.len(), MemoryRole::Upload);
        write_bytes(&rig, staging, &bytes);
        run(
            &mut rig,
            &[RecordedGpuOp::CopyBufferToImage(copy_region(
                source, staging, 4, 0, 0,
            ))],
        );
        let hi = run_compare_2d(
            &mut rig,
            pipeline,
            (source, mip_view(format, 0)),
            nearest_sampler(Some(CompareOp::LessOrEqual)),
            4,
            4,
            3.0,
        );
        let expected_hi: Vec<[u32; 4]> = (0..16).map(|i| lit(3.0 <= values[i % 4])).collect();
        assert_eq!(hi, expected_hi, "{format:?} ref=3.0");

        let lo = run_compare_2d(
            &mut rig,
            pipeline,
            (source, mip_view(format, 0)),
            nearest_sampler(Some(CompareOp::LessOrEqual)),
            4,
            4,
            -1.0,
        );
        let expected_lo: Vec<[u32; 4]> = (0..16).map(|i| lit(-1.0 <= values[i % 4])).collect();
        assert_eq!(lo, expected_lo, "{format:?} ref=-1.0");
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_sampling_clamps_reference_on_unorm_formats_and_handles_odd_widths() {
    let mut rig = GatedDevice::open();
    let pipeline = compare_pipeline(&rig, ImageViewKind::Dim2D, 12, &compare_2d_push_shader());
    for format in [
        PixelFormat::Rgba8Unorm,
        PixelFormat::R8Unorm,
        PixelFormat::Rg16Unorm,
        PixelFormat::Rgba16Unorm,
    ] {
        let source = create_image(&mut rig, &image_desc(4, 1, 1, format));
        run(
            &mut rig,
            &[RecordedGpuOp::ClearColorImage(ClearColorOp {
                image: source,
                view_format: format,
                color: [1.0, 0.25, 0.5, 1.0],
                rects: Vec::new(),
            })],
        );
        let high = run_compare_2d(
            &mut rig,
            pipeline,
            (source, mip_view(format, 0)),
            nearest_sampler(Some(CompareOp::LessOrEqual)),
            4,
            4,
            1.5,
        );
        assert_eq!(high, vec![lit(true); 16], "{format:?} ref=1.5");

        run(
            &mut rig,
            &[RecordedGpuOp::ClearColorImage(ClearColorOp {
                image: source,
                view_format: format,
                color: [0.0, 0.75, 0.5, 1.0],
                rects: Vec::new(),
            })],
        );
        let low = run_compare_2d(
            &mut rig,
            pipeline,
            (source, mip_view(format, 0)),
            nearest_sampler(Some(CompareOp::GreaterOrEqual)),
            4,
            4,
            -0.5,
        );
        assert_eq!(low, vec![lit(true); 16], "{format:?} ref=-0.5");
    }

    let odd = create_image(&mut rig, &image_desc(5, 1, 1, PixelFormat::R8Unorm));
    let pattern: Vec<u8> = (0..25)
        .map(|i| if (i % 5) % 2 == 1 { 0xFF } else { 0x00 })
        .collect();
    let staging = create_buffer(&mut rig, pattern.len(), MemoryRole::Upload);
    write_bytes(&rig, staging, &pattern);
    run(
        &mut rig,
        &[RecordedGpuOp::CopyBufferToImage(copy_region(
            odd, staging, 5, 0, 0,
        ))],
    );
    let odd_out = run_compare_2d(
        &mut rig,
        pipeline,
        (odd, mip_view(PixelFormat::R8Unorm, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        5,
        5,
        0.5,
    );
    let odd_expected: Vec<[u32; 4]> = (0..25).map(|i| lit((i % 5) % 2 == 1)).collect();
    assert_eq!(odd_out, odd_expected, "5x5 odd-width R8Unorm");
}

fn upload_cube_faces(rig: &mut GatedDevice, format: PixelFormat) -> uvr_gfx_core::ImageHandle {
    let cube = create_image(rig, &image_desc(8, 6, 1, format));
    for face in 0..6u32 {
        let val = if face % 2 == 1 { 0.8_f32 } else { 0.2_f32 };
        let bytes: Vec<u8> = match format {
            PixelFormat::R32Float => val.to_le_bytes().repeat(64),
            PixelFormat::Rgba8Unorm => {
                let red = if face % 2 == 1 { 0xCC } else { 0x33 };
                [red, 0, 0, 0xFF].repeat(64)
            }
            _ => unreachable!(),
        };
        let staging = create_buffer(rig, bytes.len(), MemoryRole::Upload);
        write_bytes(rig, staging, &bytes);
        run(
            rig,
            &[RecordedGpuOp::CopyBufferToImage(copy_region(
                cube, staging, 8, 0, face,
            ))],
        );
    }
    cube
}

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_sampling_cube_map_color_images_reads_every_face() {
    let mut rig = GatedDevice::open();
    let pipeline = compare_pipeline(&rig, ImageViewKind::Cube, 4, &cube_compare_shader());
    for format in [PixelFormat::R32Float, PixelFormat::Rgba8Unorm] {
        let cube = upload_cube_faces(&mut rig, format);
        let target = create_image(
            &mut rig,
            &ImageDesc {
                dimension: ImageDimension::Tex2D,
                width: nz(6),
                height: nz(1),
                depth_or_layers: nz(1),
                mip_levels: nz(1),
                format: PixelFormat::Rgba32Float,
                sample_count: nz(1),
                usage: COLOR_USAGE,
            },
        );
        let cube_view = ImageViewSpec {
            format,
            swizzle: [ComponentSwizzle::Identity; 4],
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 6,
            view_kind: Some(ImageViewKind::Cube),
        };
        run(
            &mut rig,
            &[
                RecordedGpuOp::BindComputePipeline(pipeline),
                RecordedGpuOp::PushConstants(PushConstantsOp {
                    pipeline,
                    offset: 0,
                    data: 0.5_f32.to_le_bytes().to_vec(),
                }),
                RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
                    pipeline,
                    is_compute: true,
                    writes: vec![
                        DescriptorBindingWrite {
                            set: 0,
                            binding: 0,
                            resource: DescriptorResourceRef::Image {
                                image: cube,
                                view: Some(cube_view),
                            },
                        },
                        DescriptorBindingWrite {
                            set: 0,
                            binding: 1,
                            resource: DescriptorResourceRef::Sampler(nearest_sampler(Some(
                                CompareOp::LessOrEqual,
                            ))),
                        },
                        DescriptorBindingWrite {
                            set: 0,
                            binding: 2,
                            resource: DescriptorResourceRef::Image {
                                image: target,
                                view: None,
                            },
                        },
                    ],
                    sampler_heap: None,
                    resource_heap: None,
                }),
                RecordedGpuOp::Dispatch(DispatchOp {
                    group_x: 1,
                    group_y: 1,
                    group_z: 1,
                }),
            ],
        );
        let readback = create_buffer(&mut rig, 6 * 16, MemoryRole::Readback);
        run(
            &mut rig,
            &[RecordedGpuOp::CopyImageToBuffer(BufferImageCopyOp {
                buffer: readback,
                buffer_offset: 0,
                row_length_texels: 0,
                image_height_texels: 0,
                image: target,
                mip_level: 0,
                array_layer: 0,
                image_offset: [0; 3],
                image_extent: [6, 1, 1],
            })],
        );
        let out: Vec<[u32; 4]> = read_words::<16>(&rig, readback, 6)
            .into_iter()
            .map(|raw| {
                let words = raw.as_chunks::<4>().0;
                [words[0], words[1], words[2], words[3]].map(u32::from_le_bytes)
            })
            .collect();
        let expected: Vec<[u32; 4]> = (0..6).map(|face| lit(face % 2 == 1)).collect();
        assert_eq!(out, expected, "cube {format:?}");
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_sampling_skips_redundant_mirror_refresh_when_source_is_unchanged() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::R32Float;
    let pipeline = compare_pipeline(&rig, ImageViewKind::Dim2D, 12, &compare_2d_push_shader());
    let source = create_image(&mut rig, &image_desc(4, 1, 1, format));
    run(
        &mut rig,
        &[RecordedGpuOp::ClearColorImage(ClearColorOp {
            image: source,
            view_format: format,
            color: [0.8, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        })],
    );
    let initial = run_compare_2d(
        &mut rig,
        pipeline,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        4,
        4,
        0.5,
    );
    assert_eq!(initial, vec![lit(true); 16]);

    let Some(mirror) = must(rig.memory.images.get(source), "source").compare_mirror_handle() else {
        panic!("mirror must exist after compare sampling");
    };
    let sentinel = 0.1_f32.to_le_bytes().repeat(16);
    let staging = create_buffer(&mut rig, sentinel.len(), MemoryRole::Upload);
    write_bytes(&rig, staging, &sentinel);
    run(
        &mut rig,
        &[RecordedGpuOp::CopyBufferToImage(copy_region(
            mirror, staging, 4, 0, 0,
        ))],
    );

    let cached = run_compare_2d(
        &mut rig,
        pipeline,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        4,
        4,
        0.5,
    );
    assert_eq!(
        cached,
        vec![lit(false); 16],
        "unchanged source must skip mirror refresh"
    );

    run(
        &mut rig,
        &[RecordedGpuOp::ClearColorImage(ClearColorOp {
            image: source,
            view_format: format,
            color: [0.9, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        })],
    );
    let refreshed = run_compare_2d(
        &mut rig,
        pipeline,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        4,
        4,
        0.5,
    );
    assert_eq!(
        refreshed,
        vec![lit(true); 16],
        "modified source must refresh mirror"
    );
}
