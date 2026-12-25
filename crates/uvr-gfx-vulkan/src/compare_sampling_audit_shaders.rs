// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use uvr_gfx_core::{
    BindDescriptorsOp, BufferImageCopyOp, CompiledShaderStage, DescriptorBindingKind,
    DescriptorBindingShape, DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef,
    DispatchOp, ImageComponentType, ImageDesc, ImageDimension, ImageHandle, ImageViewKind,
    ImageViewSpec, MemoryRole, PipelineHandle, PipelineLayoutDesc, PipelineStageMask, PixelFormat,
    PushConstantsOp, RecordedGpuOp, SamplerDesc, ShaderStage,
};

use super::super::{GatedDevice, must};
use super::rig::{
    COLOR_USAGE, create_buffer, create_image, create_layout, index, nz, read_words, run,
};
use super::shaders::{shader_builder, stage};

fn push_block(b: &mut Builder, fields: &[u32]) -> (u32, u32) {
    let block_ty = b.type_struct(fields.iter().copied());
    b.decorate(block_ty, spirv::Decoration::Block, []);
    for (idx, _) in fields.iter().enumerate() {
        let member = must(u32::try_from(idx), "member index");
        b.member_decorate(
            block_ty,
            member,
            spirv::Decoration::Offset,
            [Operand::LiteralBit32(member * 4)],
        );
    }
    let ptr = b.type_pointer(None, spirv::StorageClass::PushConstant, block_ty);
    let var = b.variable(ptr, None, spirv::StorageClass::PushConstant, None);
    (block_ty, var)
}

fn declare_binding(b: &mut Builder, binding: u32, ty: u32) -> u32 {
    let ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, ty);
    let var = b.variable(ptr, None, spirv::StorageClass::UniformConstant, None);
    b.decorate(
        var,
        spirv::Decoration::DescriptorSet,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(
        var,
        spirv::Decoration::Binding,
        [Operand::LiteralBit32(binding)],
    );
    var
}

pub(super) fn compare_2d_push_shader() -> CompiledShaderStage {
    let mut b = shader_builder();
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let u32_ty = b.type_int(32, 0);
    let f32_ty = b.type_float(32, None);
    let coord_u_ty = b.type_vector(u32_ty, 2);
    let gid_u_ty = b.type_vector(u32_ty, 3);
    let vec2_ty = b.type_vector(f32_ty, 2);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let src_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        2,
        0,
        0,
        1,
        spirv::ImageFormat::Unknown,
        None,
    );
    let dst_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        2,
        spirv::ImageFormat::Unknown,
        None,
    );
    let sampler_ty = b.type_sampler();
    let combined_ty = b.type_sampled_image(src_ty);
    let source = declare_binding(&mut b, 0, src_ty);
    let sampler = declare_binding(&mut b, 1, sampler_ty);
    let target = declare_binding(&mut b, 2, dst_ty);
    b.decorate(target, spirv::Decoration::NonReadable, []);
    let (_, push_var) = push_block(&mut b, &[f32_ty, f32_ty, f32_ty]);
    let f32_pc_ptr = b.type_pointer(None, spirv::StorageClass::PushConstant, f32_ty);
    let in_ptr = b.type_pointer(None, spirv::StorageClass::Input, gid_u_ty);
    let gid_var = b.variable(in_ptr, None, spirv::StorageClass::Input, None);
    b.decorate(
        gid_var,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    let [c0, c1, c2] = [0, 1, 2].map(|v| b.constant_bit32(u32_ty, v));
    let zero_f = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let half_f = b.constant_bit32(f32_ty, 0.5f32.to_bits());
    let half_v = b.constant_composite(vec2_ty, [half_f, half_f]);
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "entry",
    );
    must(b.begin_block(None).map(drop), "block");
    let gid = must(b.load(gid_u_ty, None, gid_var, None, []), "gid");
    let pos = must(b.vector_shuffle(coord_u_ty, None, gid, gid, [0, 1]), "pos");
    let p_w = must(b.access_chain(f32_pc_ptr, None, push_var, [c0]), "pw");
    let p_h = must(b.access_chain(f32_pc_ptr, None, push_var, [c1]), "ph");
    let p_ref = must(b.access_chain(f32_pc_ptr, None, push_var, [c2]), "pref");
    let w = must(b.load(f32_ty, None, p_w, None, []), "w");
    let h = must(b.load(f32_ty, None, p_h, None, []), "h");
    let reference = must(b.load(f32_ty, None, p_ref, None, []), "ref");
    let dims = must(b.composite_construct(vec2_ty, None, [w, h]), "dims");
    let pos_f = must(b.convert_u_to_f(vec2_ty, None, pos), "posf");
    let center = must(b.f_add(vec2_ty, None, pos_f, half_v), "center");
    let uv = must(b.f_div(vec2_ty, None, center, dims), "uv");
    let img = must(b.load(src_ty, None, source, None, []), "img");
    let smp = must(b.load(sampler_ty, None, sampler, None, []), "smp");
    let combined = must(b.sampled_image(combined_ty, None, img, smp), "comb");
    let cmp = must(
        b.image_sample_dref_explicit_lod(
            f32_ty,
            None,
            combined,
            uv,
            reference,
            spirv::ImageOperands::LOD,
            [Operand::IdRef(zero_f)],
        ),
        "dref",
    );
    let out = must(b.composite_construct(vec4_ty, None, [cmp; 4]), "out");
    let dst = must(b.load(dst_ty, None, target, None, []), "dst");
    must(b.image_write(dst, pos, out, None, []), "write");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        entry,
        "main",
        [source, sampler, target, push_var, gid_var],
    );
    b.execution_mode(entry, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
    stage(ShaderStage::Compute, b)
}

fn cube_face_dir_table(b: &mut Builder, u32_ty: u32, f32_ty: u32, vec3_ty: u32) -> (u32, u32) {
    let c6 = b.constant_bit32(u32_ty, 6);
    let zero_f = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let pos_f = b.constant_bit32(f32_ty, 1.0f32.to_bits());
    let neg_f = b.constant_bit32(f32_ty, (-1.0f32).to_bits());
    let face_dirs = [
        b.constant_composite(vec3_ty, [pos_f, zero_f, zero_f]),
        b.constant_composite(vec3_ty, [neg_f, zero_f, zero_f]),
        b.constant_composite(vec3_ty, [zero_f, pos_f, zero_f]),
        b.constant_composite(vec3_ty, [zero_f, neg_f, zero_f]),
        b.constant_composite(vec3_ty, [zero_f, zero_f, pos_f]),
        b.constant_composite(vec3_ty, [zero_f, zero_f, neg_f]),
    ];
    let dirs_ty = b.type_array(vec3_ty, c6);
    let dirs_init = b.constant_composite(dirs_ty, face_dirs);
    let table_ptr = b.type_pointer(None, spirv::StorageClass::Private, dirs_ty);
    let elem_ptr = b.type_pointer(None, spirv::StorageClass::Private, vec3_ty);
    let dirs_var = b.variable(
        table_ptr,
        None,
        spirv::StorageClass::Private,
        Some(dirs_init),
    );
    (dirs_var, elem_ptr)
}

pub(super) fn cube_compare_shader() -> CompiledShaderStage {
    let mut b = shader_builder();
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let u32_ty = b.type_int(32, 0);
    let f32_ty = b.type_float(32, None);
    let coord_u_ty = b.type_vector(u32_ty, 2);
    let gid_u_ty = b.type_vector(u32_ty, 3);
    let vec3_ty = b.type_vector(f32_ty, 3);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let src_ty = b.type_image(
        f32_ty,
        spirv::Dim::DimCube,
        2,
        0,
        0,
        1,
        spirv::ImageFormat::Unknown,
        None,
    );
    let dst_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        2,
        spirv::ImageFormat::Unknown,
        None,
    );
    let sampler_ty = b.type_sampler();
    let combined_ty = b.type_sampled_image(src_ty);
    let source = declare_binding(&mut b, 0, src_ty);
    let sampler = declare_binding(&mut b, 1, sampler_ty);
    let target = declare_binding(&mut b, 2, dst_ty);
    b.decorate(target, spirv::Decoration::NonReadable, []);
    let (_, push_var) = push_block(&mut b, &[f32_ty]);
    let f32_pc_ptr = b.type_pointer(None, spirv::StorageClass::PushConstant, f32_ty);
    let in_ptr = b.type_pointer(None, spirv::StorageClass::Input, gid_u_ty);
    let gid_var = b.variable(in_ptr, None, spirv::StorageClass::Input, None);
    b.decorate(
        gid_var,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    let c0 = b.constant_bit32(u32_ty, 0);
    let zero_f = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let (dirs_var, elem_ptr) = cube_face_dir_table(&mut b, u32_ty, f32_ty, vec3_ty);
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "entry",
    );
    must(b.begin_block(None).map(drop), "block");
    let gid = must(b.load(gid_u_ty, None, gid_var, None, []), "gid");
    let face = must(b.composite_extract(u32_ty, None, gid, [0]), "face");
    let face_dir_ptr = must(b.access_chain(elem_ptr, None, dirs_var, [face]), "dir_ptr");
    let dir = must(b.load(vec3_ty, None, face_dir_ptr, None, []), "dir");
    let p_ref = must(b.access_chain(f32_pc_ptr, None, push_var, [c0]), "pref");
    let reference = must(b.load(f32_ty, None, p_ref, None, []), "ref");
    let img = must(b.load(src_ty, None, source, None, []), "img");
    let smp = must(b.load(sampler_ty, None, sampler, None, []), "smp");
    let combined = must(b.sampled_image(combined_ty, None, img, smp), "comb");
    let cmp = must(
        b.image_sample_dref_explicit_lod(
            f32_ty,
            None,
            combined,
            dir,
            reference,
            spirv::ImageOperands::LOD,
            [Operand::IdRef(zero_f)],
        ),
        "dref",
    );
    let out = must(b.composite_construct(vec4_ty, None, [cmp; 4]), "out");
    let pos = must(b.composite_construct(coord_u_ty, None, [face, c0]), "pos");
    let dst = must(b.load(dst_ty, None, target, None, []), "dst");
    must(b.image_write(dst, pos, out, None, []), "write");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        entry,
        "main",
        [source, sampler, target, push_var, gid_var, dirs_var],
    );
    b.execution_mode(entry, spirv::ExecutionMode::LocalSize, [6, 1, 1]);
    stage(ShaderStage::Compute, b)
}

pub(super) fn compare_pipeline(
    rig: &GatedDevice,
    view_kind: ImageViewKind,
    push_constant_bytes: u32,
    shader: &CompiledShaderStage,
) -> PipelineHandle {
    let binding = |binding, kind, image_component_type, kind_opt| DescriptorBindingSpec {
        set: 0,
        binding,
        kind,
        count: 1,
        stages: PipelineStageMask::COMPUTE,
        shape: DescriptorBindingShape::Fixed,
        image_component_type,
        image_view_kind: kind_opt,
    };
    let layout = create_layout(
        rig,
        &PipelineLayoutDesc {
            bindings: vec![
                binding(
                    0,
                    DescriptorBindingKind::SampledTexture,
                    Some(ImageComponentType::DepthCompare),
                    Some(view_kind),
                ),
                binding(1, DescriptorBindingKind::Sampler, None, None),
                binding(
                    2,
                    DescriptorBindingKind::StorageTexture,
                    Some(ImageComponentType::Float),
                    Some(ImageViewKind::Dim2D),
                ),
            ],
            push_constant_bytes,
        },
    );
    must(
        rig.pipelines.create_compute_pipeline(
            &rig.ctx.device,
            &rig.ctx.capabilities,
            shader,
            layout,
        ),
        "create compare pipeline",
    )
    .handle
}

pub(super) fn run_compare_2d(
    rig: &mut GatedDevice,
    pipeline: PipelineHandle,
    source: (ImageHandle, ImageViewSpec),
    sampler: SamplerDesc,
    width: u32,
    height: u32,
    reference: f32,
) -> Vec<[u32; 4]> {
    let target = create_image(
        rig,
        &ImageDesc {
            dimension: ImageDimension::Tex2D,
            width: nz(width),
            height: nz(height),
            depth_or_layers: nz(1),
            mip_levels: nz(1),
            format: PixelFormat::Rgba32Float,
            sample_count: nz(1),
            usage: COLOR_USAGE,
        },
    );
    let mut pc = Vec::with_capacity(12);
    let wf = f32::from(must(u16::try_from(width), "width u16"));
    let hf = f32::from(must(u16::try_from(height), "height u16"));
    pc.extend_from_slice(&wf.to_le_bytes());
    pc.extend_from_slice(&hf.to_le_bytes());
    pc.extend_from_slice(&reference.to_le_bytes());
    let write = |binding, resource| DescriptorBindingWrite {
        set: 0,
        binding,
        resource,
    };
    run(
        rig,
        &[
            RecordedGpuOp::BindComputePipeline(pipeline),
            RecordedGpuOp::PushConstants(PushConstantsOp {
                pipeline,
                offset: 0,
                data: pc,
            }),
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
                group_x: width,
                group_y: height,
                group_z: 1,
            }),
        ],
    );
    let count = width * height;
    let readback = create_buffer(rig, index(count) * 16, MemoryRole::Readback);
    run(
        rig,
        &[RecordedGpuOp::CopyImageToBuffer(BufferImageCopyOp {
            buffer: readback,
            buffer_offset: 0,
            row_length_texels: 0,
            image_height_texels: 0,
            image: target,
            mip_level: 0,
            array_layer: 0,
            image_offset: [0; 3],
            image_extent: [width, height, 1],
        })],
    );
    read_words::<16>(rig, readback, count)
        .into_iter()
        .map(|raw| {
            let words = raw.as_chunks::<4>().0;
            [words[0], words[1], words[2], words[3]].map(u32::from_le_bytes)
        })
        .collect()
}

pub(super) fn encode_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = must(u16::try_from((bits >> 16) & 0x8000), "f16 sign");
    let exp = ((bits >> 23) & 0xFF).cast_signed() - 127;
    let mant = must(u16::try_from((bits & 0x7F_FFFF) >> 13), "f16 mant");
    let half_exp = must(u16::try_from(exp + 15), "f16 exp");
    sign | (half_exp << 10) | mant
}
