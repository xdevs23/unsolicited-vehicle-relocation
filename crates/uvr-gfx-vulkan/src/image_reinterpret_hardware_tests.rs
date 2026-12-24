// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use uvr_gfx_core::{
    BindDescriptorsOp, ClearColorOp, CompiledShaderStage, ComponentSwizzle, DescriptorBindingKind,
    DescriptorBindingShape, DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef,
    DispatchOp, ImageComponentType, ImageHandle, ImageViewKind, ImageViewSpec, MemoryRole,
    PipelineLayoutDesc, PipelineStageMask, PixelFormat, RecordedGpuOp, ShaderStage,
};

use super::super::{GatedDevice, must};
use super::rig::{
    STENCIL, clear_depth_stencil, copy_region, create_buffer, create_image, create_layout,
    image_desc, index, read_words, run, write_bytes,
};
use super::shaders::{shader_builder, stage};

const TEXELS_PER_SIDE: u32 = 8;
const IDENTITY: [ComponentSwizzle; 4] = [ComponentSwizzle::Identity; 4];

fn texel_fetch_copy(component: ImageComponentType) -> CompiledShaderStage {
    let mut b = shader_builder();
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let u32_ty = b.type_int(32, 0);
    let texel_ty = if component == ImageComponentType::Uint {
        u32_ty
    } else {
        b.type_float(32, None)
    };
    let uvec2_ty = b.type_vector(u32_ty, 2);
    let uvec3_ty = b.type_vector(u32_ty, 3);
    let rgba_ty = b.type_vector(texel_ty, 4);
    let [source_ty, target_ty] = [1, 2].map(|sampled| {
        b.type_image(
            texel_ty,
            spirv::Dim::Dim2D,
            0,
            0,
            0,
            sampled,
            spirv::ImageFormat::Unknown,
            None,
        )
    });
    let source_ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, source_ty);
    let target_ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, target_ty);
    let input_ptr = b.type_pointer(None, spirv::StorageClass::Input, uvec3_ty);
    let zero = b.constant_bit32(u32_ty, 0);
    let source = b.variable(source_ptr, None, spirv::StorageClass::UniformConstant, None);
    let target = b.variable(target_ptr, None, spirv::StorageClass::UniformConstant, None);
    for (binding, variable) in (0u32..).zip([source, target]) {
        b.decorate(
            variable,
            spirv::Decoration::DescriptorSet,
            [Operand::LiteralBit32(0)],
        );
        b.decorate(
            variable,
            spirv::Decoration::Binding,
            [Operand::LiteralBit32(binding)],
        );
    }
    b.decorate(target, spirv::Decoration::NonReadable, []);
    let invocation = b.variable(input_ptr, None, spirv::StorageClass::Input, None);
    b.decorate(
        invocation,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "fetch entry",
    );
    must(b.begin_block(None).map(drop), "fetch block");
    let gid = must(b.load(uvec3_ty, None, invocation, None, []), "gid");
    let coord = must(
        b.vector_shuffle(uvec2_ty, None, gid, gid, [0, 1]),
        "texel coordinate",
    );
    let source_image = must(b.load(source_ty, None, source, None, []), "source");
    let texel = must(
        b.image_fetch(
            rgba_ty,
            None,
            source_image,
            coord,
            Some(spirv::ImageOperands::LOD),
            [Operand::IdRef(zero)],
        ),
        "fetch",
    );
    let target_image = must(b.load(target_ty, None, target, None, []), "target");
    must(b.image_write(target_image, coord, texel, None, []), "write");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        entry,
        "main",
        [source, target, invocation],
    );
    b.execution_mode(entry, spirv::ExecutionMode::LocalSize, [8, 8, 1]);
    stage(ShaderStage::Compute, b)
}

const fn typed_view(format: PixelFormat, swizzle: [ComponentSwizzle; 4]) -> ImageViewSpec {
    ImageViewSpec {
        format,
        swizzle,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
        view_kind: Some(ImageViewKind::Dim2D),
    }
}

fn fetch_texels(
    rig: &mut GatedDevice,
    image: ImageHandle,
    view: ImageViewSpec,
    component: ImageComponentType,
) -> Vec<[u32; 4]> {
    let target_format = if component == ImageComponentType::Uint {
        PixelFormat::Rgba32Uint
    } else {
        PixelFormat::Rgba32Float
    };
    let target = create_image(rig, &image_desc(TEXELS_PER_SIDE, 1, 1, target_format));
    let binding = |binding, kind| DescriptorBindingSpec {
        set: 0,
        binding,
        kind,
        count: 1,
        stages: PipelineStageMask::COMPUTE,
        shape: DescriptorBindingShape::Fixed,
        image_component_type: Some(component),
        image_view_kind: Some(ImageViewKind::Dim2D),
    };
    let layout = create_layout(
        rig,
        &PipelineLayoutDesc {
            bindings: vec![
                binding(0, DescriptorBindingKind::SampledTexture),
                binding(1, DescriptorBindingKind::StorageTexture),
            ],
            push_constant_bytes: 0,
        },
    );
    let pipeline = must(
        rig.pipelines.create_compute_pipeline(
            &rig.ctx.device,
            &rig.ctx.capabilities,
            &texel_fetch_copy(component),
            layout,
        ),
        "create fetch pipeline",
    )
    .handle;
    let bound = |binding, image, view| DescriptorBindingWrite {
        set: 0,
        binding,
        resource: DescriptorResourceRef::Image { image, view },
    };
    let texels = TEXELS_PER_SIDE * TEXELS_PER_SIDE;
    let readback = create_buffer(rig, index(texels) * 16, MemoryRole::Readback);
    run(
        rig,
        &[
            RecordedGpuOp::BindComputePipeline(pipeline),
            RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
                pipeline,
                is_compute: true,
                writes: vec![bound(0, image, Some(view)), bound(1, target, None)],
                sampler_heap: None,
                resource_heap: None,
            }),
            RecordedGpuOp::Dispatch(DispatchOp {
                group_x: 1,
                group_y: 1,
                group_z: 1,
            }),
            RecordedGpuOp::CopyImageToBuffer(copy_region(target, readback, TEXELS_PER_SIDE, 0, 0)),
        ],
    );
    read_words::<16>(rig, readback, texels)
        .into_iter()
        .map(|raw| {
            let words = raw.as_chunks::<4>().0;
            [words[0], words[1], words[2], words[3]].map(u32::from_le_bytes)
        })
        .collect()
}

fn decode_shared_exponent(word: u32) -> [u32; 4] {
    let exponent = must(i32::try_from(word >> 27), "exponent") - 15 - 9;
    let scale = 2.0f32.powi(exponent);
    let channel = |shift: u32| {
        let mantissa = must(u16::try_from((word >> shift) & 0x1FF), "mantissa");
        (f32::from(mantissa) * scale).to_bits()
    };
    [channel(0), channel(9), channel(18), 1.0f32.to_bits()]
}

#[test]
#[ignore = "requires a Vulkan device"]
fn shared_exponent_view_decodes_words_uploaded_and_cleared_into_a_uint_storage_image() {
    let mut rig = GatedDevice::open();
    let texels = TEXELS_PER_SIDE * TEXELS_PER_SIDE;
    let words: Vec<u32> = (0..texels)
        .map(|i| ((i % 32) << 27) | ((511 - i) << 18) | ((i * 5) << 9) | (i * 7))
        .collect();
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let staging = create_buffer(&mut rig, bytes.len(), MemoryRole::Upload);
    write_bytes(&rig, staging, &bytes);
    let image = create_image(
        &mut rig,
        &image_desc(TEXELS_PER_SIDE, 1, 1, PixelFormat::R32Uint),
    );
    let view = typed_view(PixelFormat::Rgb9E5Ufloat, IDENTITY);

    run(
        &mut rig,
        &[RecordedGpuOp::CopyBufferToImage(copy_region(
            image,
            staging,
            TEXELS_PER_SIDE,
            0,
            0,
        ))],
    );
    let expected: Vec<[u32; 4]> = words.iter().copied().map(decode_shared_exponent).collect();
    assert_eq!(
        fetch_texels(&mut rig, image, view, ImageComponentType::Float),
        expected
    );

    let word = (16 << 27) | (256 << 18) | (128 << 9) | 64;
    run(
        &mut rig,
        &[RecordedGpuOp::ClearColorImage(ClearColorOp {
            image,
            view_format: PixelFormat::R32Uint,
            color: [f32::from_bits(word); 4],
            rects: Vec::new(),
        })],
    );
    assert_eq!(
        fetch_texels(&mut rig, image, view, ImageComponentType::Float),
        vec![decode_shared_exponent(word); index(texels)]
    );
}

#[test]
#[ignore = "requires a Vulkan device"]
fn stencil_reads_in_green_from_the_stencil_aspect_and_from_a_uint_companion() {
    let mut rig = GatedDevice::open();
    let expected = vec![[0, u32::from(STENCIL), 0, 1]; index(TEXELS_PER_SIDE * TEXELS_PER_SIDE)];
    let depth = create_image(
        &mut rig,
        &image_desc(TEXELS_PER_SIDE, 1, 1, PixelFormat::D16UnormS8Uint),
    );
    run(&mut rig, &[clear_depth_stencil(depth, 0.5, STENCIL)]);
    assert_eq!(
        fetch_texels(
            &mut rig,
            depth,
            typed_view(PixelFormat::X16TypelessG8Uint, IDENTITY),
            ImageComponentType::Uint,
        ),
        expected
    );

    let companion = create_image(
        &mut rig,
        &image_desc(TEXELS_PER_SIDE, 1, 1, PixelFormat::R8Uint),
    );
    run(
        &mut rig,
        &[RecordedGpuOp::ClearColorImage(ClearColorOp {
            image: companion,
            view_format: PixelFormat::R8Uint,
            color: [f32::from_bits(u32::from(STENCIL)); 4],
            rects: Vec::new(),
        })],
    );
    let stencil_in_green = [
        ComponentSwizzle::Zero,
        ComponentSwizzle::R,
        ComponentSwizzle::Zero,
        ComponentSwizzle::One,
    ];
    assert_eq!(
        fetch_texels(
            &mut rig,
            companion,
            typed_view(PixelFormat::R8Uint, stencil_in_green),
            ImageComponentType::Uint,
        ),
        expected
    );
}
