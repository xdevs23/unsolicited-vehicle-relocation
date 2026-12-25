// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use uvr_gfx_core::{
    BindDescriptorsOp, ClearColorOp, CompareOp, CompiledShaderStage, ComponentSwizzle,
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, DescriptorBindingWrite,
    DescriptorResourceRef, DispatchOp, ImageComponentType, ImageHandle, ImageViewKind,
    ImageViewSpec, MemoryRole, PipelineHandle, PipelineLayoutDesc, PipelineStageMask, PixelFormat,
    RecordedGpuOp, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter, ShaderStage,
};

use super::super::{GatedDevice, must};
use super::rig::{
    STENCIL, clear_depth_stencil, copy_region, create_buffer, create_image, create_layout,
    image_desc, index, read_words, run, write_bytes,
};
use super::shaders::{shader_builder, stage};

const SIDE: u32 = 8;
const TEXELS: u32 = SIDE * SIDE;
const REFERENCE: f32 = 0.5;
const GREEN: u32 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Fetch {
    Compare,
    GatherStencil,
}

impl Fetch {
    const fn component(self) -> ImageComponentType {
        match self {
            Self::Compare => ImageComponentType::DepthCompare,
            Self::GatherStencil => ImageComponentType::Uint,
        }
    }

    const fn target_format(self) -> PixelFormat {
        match self {
            Self::Compare => PixelFormat::Rgba32Float,
            Self::GatherStencil => PixelFormat::Rgba32Uint,
        }
    }
}

struct SamplingTypes {
    word: u32,
    float: u32,
    coordinate: u32,
    lane: u32,
    texel: u32,
}

impl SamplingTypes {
    fn declare(b: &mut Builder, fetch: Fetch) -> Self {
        let (word, float) = (b.type_int(32, 0), b.type_float(32, None));
        let lane = match fetch {
            Fetch::Compare => float,
            Fetch::GatherStencil => word,
        };
        Self {
            word,
            float,
            coordinate: b.type_vector(float, 2),
            lane,
            texel: b.type_vector(lane, 4),
        }
    }

    fn image(&self, b: &mut Builder, sampled: u32, depth: u32) -> u32 {
        b.type_image(
            self.lane,
            spirv::Dim::Dim2D,
            depth,
            0,
            0,
            sampled,
            spirv::ImageFormat::Unknown,
            None,
        )
    }
}

fn declare_binding(b: &mut Builder, binding: u32, ty: u32) -> u32 {
    let pointer = b.type_pointer(None, spirv::StorageClass::UniformConstant, ty);
    let variable = b.variable(pointer, None, spirv::StorageClass::UniformConstant, None);
    for (decoration, value) in [
        (spirv::Decoration::DescriptorSet, 0),
        (spirv::Decoration::Binding, binding),
    ] {
        b.decorate(variable, decoration, [Operand::LiteralBit32(value)]);
    }
    variable
}

fn emit_fetch(
    b: &mut Builder,
    types: &SamplingTypes,
    fetch: Fetch,
    combined: u32,
    coordinate: u32,
) -> u32 {
    match fetch {
        Fetch::Compare => {
            let [level, reference] =
                [0.0, REFERENCE].map(|value: f32| b.constant_bit32(types.float, value.to_bits()));
            let lit = must(
                b.image_sample_dref_explicit_lod(
                    types.float,
                    None,
                    combined,
                    coordinate,
                    reference,
                    spirv::ImageOperands::LOD,
                    [Operand::IdRef(level)],
                ),
                "compare",
            );
            must(b.composite_construct(types.texel, None, [lit; 4]), "splat")
        }
        Fetch::GatherStencil => {
            let green = b.constant_bit32(types.word, GREEN);
            must(
                b.image_gather(types.texel, None, combined, coordinate, green, None, []),
                "gather",
            )
        }
    }
}

fn sampling_shader(fetch: Fetch) -> CompiledShaderStage {
    let mut b = shader_builder();
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    let void_ty = b.type_void();
    let entry_ty = b.type_function(void_ty, []);
    let types = SamplingTypes::declare(&mut b, fetch);
    let source_ty = types.image(&mut b, 1, 2);
    let target_ty = types.image(&mut b, 2, 0);
    let sampler_ty = b.type_sampler();
    let combined_ty = b.type_sampled_image(source_ty);
    let source = declare_binding(&mut b, 0, source_ty);
    let sampler = declare_binding(&mut b, 1, sampler_ty);
    let target = declare_binding(&mut b, 2, target_ty);
    b.decorate(target, spirv::Decoration::NonReadable, []);
    let (position_ty, invocation_ty) = (b.type_vector(types.word, 2), b.type_vector(types.word, 3));
    let input = b.type_pointer(None, spirv::StorageClass::Input, invocation_ty);
    let invocation = b.variable(input, None, spirv::StorageClass::Input, None);
    b.decorate(
        invocation,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    let [half, inverse_side] =
        [0.5, 1.0 / 8.0].map(|value: f32| b.constant_bit32(types.float, value.to_bits()));
    let half_texel = b.constant_composite(types.coordinate, [half, half]);
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, entry_ty),
        "entry",
    );
    must(b.begin_block(None).map(drop), "block");
    let id = must(b.load(invocation_ty, None, invocation, None, []), "id");
    let position = must(
        b.vector_shuffle(position_ty, None, id, id, [0, 1]),
        "position",
    );
    let corner = must(b.convert_u_to_f(types.coordinate, None, position), "corner");
    let center = must(
        b.f_add(types.coordinate, None, corner, half_texel),
        "center",
    );
    let coordinate = must(
        b.vector_times_scalar(types.coordinate, None, center, inverse_side),
        "coordinate",
    );
    let image = must(b.load(source_ty, None, source, None, []), "image");
    let filter = must(b.load(sampler_ty, None, sampler, None, []), "sampler");
    let combined = must(
        b.sampled_image(combined_ty, None, image, filter),
        "combined",
    );
    let value = emit_fetch(&mut b, &types, fetch, combined, coordinate);
    let output = must(b.load(target_ty, None, target, None, []), "target");
    must(b.image_write(output, position, value, None, []), "write");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        entry,
        "main",
        [source, sampler, target, invocation],
    );
    b.execution_mode(entry, spirv::ExecutionMode::LocalSize, [SIDE, SIDE, 1]);
    stage(ShaderStage::Compute, b)
}

pub(super) fn sampling_pipeline(rig: &GatedDevice, fetch: Fetch) -> PipelineHandle {
    let binding = |binding, kind, image_component_type| DescriptorBindingSpec {
        set: 0,
        binding,
        kind,
        count: 1,
        stages: PipelineStageMask::COMPUTE,
        shape: DescriptorBindingShape::Fixed,
        image_component_type,
        image_view_kind: image_component_type.map(|_| ImageViewKind::Dim2D),
    };
    let target_component = match fetch {
        Fetch::Compare => ImageComponentType::Float,
        Fetch::GatherStencil => ImageComponentType::Uint,
    };
    let layout = create_layout(
        rig,
        &PipelineLayoutDesc {
            bindings: vec![
                binding(
                    0,
                    DescriptorBindingKind::SampledTexture,
                    Some(fetch.component()),
                ),
                binding(1, DescriptorBindingKind::Sampler, None),
                binding(
                    2,
                    DescriptorBindingKind::StorageTexture,
                    Some(target_component),
                ),
            ],
            push_constant_bytes: 0,
        },
    );
    must(
        rig.pipelines.create_compute_pipeline(
            &rig.ctx.device,
            &rig.ctx.capabilities,
            &sampling_shader(fetch),
            layout,
        ),
        "create sampling pipeline",
    )
    .handle
}

pub(super) const fn nearest_sampler(compare_op: Option<CompareOp>) -> SamplerDesc {
    SamplerDesc {
        mag_filter: SamplerFilter::Nearest,
        min_filter: SamplerFilter::Nearest,
        mipmap_mode: SamplerFilter::Nearest,
        address_u: SamplerAddressMode::ClampToEdge,
        address_v: SamplerAddressMode::ClampToEdge,
        address_w: SamplerAddressMode::ClampToEdge,
        mip_lod_bias_bits: 0,
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op,
        min_lod_bits: 0,
        max_lod_bits: 0,
        border_color: SamplerBorderColor::TransparentBlack,
    }
}

pub(super) const fn mip_view(format: PixelFormat, base_mip: u32) -> ImageViewSpec {
    ImageViewSpec {
        format,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip,
        mip_count: 1,
        base_layer: 0,
        layer_count: 0,
        view_kind: Some(ImageViewKind::Dim2D),
    }
}

pub(super) fn dispatch_sampling(
    pipeline: PipelineHandle,
    source: (ImageHandle, ImageViewSpec),
    sampler: SamplerDesc,
    target: ImageHandle,
) -> [RecordedGpuOp; 3] {
    let write = |binding, resource| DescriptorBindingWrite {
        set: 0,
        binding,
        resource,
    };
    [
        RecordedGpuOp::BindComputePipeline(pipeline),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline,
            is_compute: true,
            writes: vec![
                write(
                    0,
                    DescriptorResourceRef::Image {
                        image: source.0,
                        view: Some(source.1),
                    },
                ),
                write(1, DescriptorResourceRef::Sampler(sampler)),
                write(
                    2,
                    DescriptorResourceRef::Image {
                        image: target,
                        view: None,
                    },
                ),
            ],
            sampler_heap: None,
            resource_heap: None,
        }),
        RecordedGpuOp::Dispatch(DispatchOp {
            group_x: 1,
            group_y: 1,
            group_z: 1,
        }),
    ]
}

pub(super) fn read_target(rig: &mut GatedDevice, target: ImageHandle) -> Vec<[u32; 4]> {
    let readback = create_buffer(rig, index(TEXELS) * 16, MemoryRole::Readback);
    run(
        rig,
        &[RecordedGpuOp::CopyImageToBuffer(copy_region(
            target, readback, SIDE, 0, 0,
        ))],
    );
    read_words::<16>(rig, readback, TEXELS)
        .into_iter()
        .map(|raw| {
            let words = raw.as_chunks::<4>().0;
            [words[0], words[1], words[2], words[3]].map(u32::from_le_bytes)
        })
        .collect()
}

pub(super) fn lit(lit: bool) -> [u32; 4] {
    [f32::from(u8::from(lit)).to_bits(); 4]
}

fn encoded_ramp(format: PixelFormat) -> Vec<u8> {
    (0..64u16)
        .flat_map(|step| {
            let value = f32::from(step) / 64.0;
            let rounded_unorm16 = (u32::from(step) * 65_535 + 32) / 64;
            let rounded_unorm8 = (u32::from(step) * 255 + 32) / 64;
            match format {
                PixelFormat::R32Float => value.to_le_bytes().to_vec(),
                PixelFormat::R16Unorm => rounded_unorm16.to_le_bytes()[..2].to_vec(),
                PixelFormat::R16Float => half_bits(step).to_le_bytes().to_vec(),
                PixelFormat::Rgba8Unorm => {
                    let [red, ..] = rounded_unorm8.to_le_bytes();
                    vec![red, 0xFF - red, 0, 0xFF]
                }
                other => panic!("no ramp encoding for {other:?}"),
            }
        })
        .collect()
}

fn half_bits(step: u16) -> u16 {
    let Some(high_bit) = step.checked_ilog2() else {
        return 0;
    };
    let high_bit = must(u16::try_from(high_bit), "bit index");
    ((high_bit + 9) << 10) | ((step << (10 - high_bit)) & 0x3FF)
}

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_sampling_a_color_image_matches_its_red_channel_at_the_viewed_mip() {
    for format in [
        PixelFormat::R32Float,
        PixelFormat::R16Unorm,
        PixelFormat::R16Float,
        PixelFormat::Rgba8Unorm,
    ] {
        let mut rig = GatedDevice::open();
        let pipeline = sampling_pipeline(&rig, Fetch::Compare);
        let source = create_image(&mut rig, &image_desc(2 * SIDE, 1, 2, format));
        let target = create_image(
            &mut rig,
            &image_desc(SIDE, 1, 1, Fetch::Compare.target_format()),
        );
        let ramp = encoded_ramp(format);
        let staging = create_buffer(&mut rig, ramp.len(), MemoryRole::Upload);
        write_bytes(&rig, staging, &ramp);
        let mut ops = vec![RecordedGpuOp::CopyBufferToImage(copy_region(
            source, staging, SIDE, 1, 0,
        ))];
        ops.extend(dispatch_sampling(
            pipeline,
            (source, mip_view(format, 1)),
            nearest_sampler(Some(CompareOp::LessOrEqual)),
            target,
        ));
        run(&mut rig, &ops);
        let expected: Vec<[u32; 4]> = (0..TEXELS).map(|texel| lit(texel >= 32)).collect();
        assert_eq!(read_target(&mut rig, target), expected, "{format:?}");
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_sampling_sees_color_writes_made_between_and_before_submits() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::R16Unorm;
    let pipeline = sampling_pipeline(&rig, Fetch::Compare);
    let source = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    let [first, second, third] =
        [(); 3].map(|()| create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba32Float)));
    let fill = |red: f32| {
        RecordedGpuOp::ClearColorImage(ClearColorOp {
            image: source,
            view_format: format,
            color: [red, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        })
    };
    let compare_into = |target| {
        dispatch_sampling(
            pipeline,
            (source, mip_view(format, 0)),
            nearest_sampler(Some(CompareOp::LessOrEqual)),
            target,
        )
    };
    let mut ops = vec![fill(0.75)];
    ops.extend(compare_into(first));
    ops.push(fill(0.25));
    ops.extend(compare_into(second));
    run(&mut rig, &ops);
    run(&mut rig, &[fill(0.75)]);
    run(&mut rig, &compare_into(third));
    for (target, expected) in [(first, true), (second, false), (third, true)] {
        assert_eq!(
            read_target(&mut rig, target),
            vec![lit(expected); index(TEXELS)]
        );
    }

    let mirror = must(rig.memory.images.get(source), "source").compare_mirror_handle();
    let Some(mirror) = mirror else {
        panic!("compare sampling a color image must keep its depth mirror");
    };
    let ctx = rig.ctx.allocator_context();
    must(
        rig.memory
            .images
            .destroy(&ctx, &mut rig.memory.allocator, source),
        "destroy source",
    );
    assert!(rig.memory.images.get(mirror).is_err());
}

#[test]
#[ignore = "requires a Vulkan device"]
fn stencil_view_of_a_float_depth_buffer_gathers_raw_integer_stencil() {
    let mut rig = GatedDevice::open();
    let pipeline = sampling_pipeline(&rig, Fetch::GatherStencil);
    let depth = create_image(
        &mut rig,
        &image_desc(SIDE, 1, 1, PixelFormat::D32FloatS8X24Uint),
    );
    let target = create_image(
        &mut rig,
        &image_desc(SIDE, 1, 1, Fetch::GatherStencil.target_format()),
    );
    let mut ops = vec![clear_depth_stencil(depth, 0.5, STENCIL)];
    ops.extend(dispatch_sampling(
        pipeline,
        (depth, mip_view(PixelFormat::X32TypelessG8X24Uint, 0)),
        nearest_sampler(None),
        target,
    ));
    run(&mut rig, &ops);
    assert_eq!(
        read_target(&mut rig, target),
        vec![[u32::from(STENCIL); 4]; index(TEXELS)]
    );
}
