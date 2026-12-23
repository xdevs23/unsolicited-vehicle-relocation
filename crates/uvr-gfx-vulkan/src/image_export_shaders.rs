// SPDX-License-Identifier: MIT

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};

use crate::error::VulkanError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ExportTarget {
    Depth,
    Color,
}

pub(crate) const EXPORT_SOURCE_SET: u32 = 0;
pub(crate) const EXPORT_SOURCE_BINDING: u32 = 0;
pub(crate) const FULLSCREEN_TRIANGLE_VERTICES: u32 = 3;

fn new_shader_builder() -> Builder {
    let mut builder = Builder::new();
    builder.set_version(1, 5);
    builder.capability(spirv::Capability::Shader);
    builder.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    builder
}

pub(crate) fn build_fullscreen_vertex_spirv() -> Result<Vec<u32>, VulkanError> {
    let mut b = new_shader_builder();
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let i32_ty = b.type_int(32, 1);
    let f32_ty = b.type_float(32, None);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let index_ptr_ty = b.type_pointer(None, spirv::StorageClass::Input, i32_ty);
    let position_ptr_ty = b.type_pointer(None, spirv::StorageClass::Output, vec4_ty);
    let one_i = b.constant_bit32(i32_ty, 1);
    let two_i = b.constant_bit32(i32_ty, 2);
    let zero_f = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let one_f = b.constant_bit32(f32_ty, 1.0f32.to_bits());
    let two_f = b.constant_bit32(f32_ty, 2.0f32.to_bits());

    let vertex_index = b.variable(index_ptr_ty, None, spirv::StorageClass::Input, None);
    b.decorate(
        vertex_index,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::VertexIndex)],
    );
    let position = b.variable(position_ptr_ty, None, spirv::StorageClass::Output, None);
    b.decorate(
        position,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::Position)],
    );

    let entry = b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)?;
    b.begin_block(None).map(drop)?;
    let index = b.load(i32_ty, None, vertex_index, None, [])?;
    let shifted = b.shift_left_logical(i32_ty, None, index, one_i)?;
    let mut clip_lanes = [zero_f; 2];
    for (lane, source) in clip_lanes.iter_mut().zip([shifted, index]) {
        let corner = b.bitwise_and(i32_ty, None, source, two_i)?;
        let corner = b.convert_s_to_f(f32_ty, None, corner)?;
        let scaled = b.f_mul(f32_ty, None, corner, two_f)?;
        *lane = b.f_sub(f32_ty, None, scaled, one_f)?;
    }
    let [x, y] = clip_lanes;
    let clip = b.composite_construct(vec4_ty, None, [x, y, zero_f, one_f])?;
    b.store(position, clip, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(
        spirv::ExecutionModel::Vertex,
        entry,
        "main",
        [vertex_index, position],
    );
    Ok(b.module().assemble())
}

pub(crate) fn build_export_fragment_spirv(target: ExportTarget) -> Result<Vec<u32>, VulkanError> {
    let mut b = new_shader_builder();
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let i32_ty = b.type_int(32, 1);
    let f32_ty = b.type_float(32, None);
    let ivec2_ty = b.type_vector(i32_ty, 2);
    let vec2_ty = b.type_vector(f32_ty, 2);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let image_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        1,
        spirv::ImageFormat::Unknown,
        None,
    );
    let image_ptr_ty = b.type_pointer(None, spirv::StorageClass::UniformConstant, image_ty);
    let coord_ptr_ty = b.type_pointer(None, spirv::StorageClass::Input, vec4_ty);
    let output_ty = match target {
        ExportTarget::Depth => f32_ty,
        ExportTarget::Color => vec4_ty,
    };
    let output_ptr_ty = b.type_pointer(None, spirv::StorageClass::Output, output_ty);
    let zero_i = b.constant_bit32(i32_ty, 0);
    let zero_f = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let one_f = b.constant_bit32(f32_ty, 1.0f32.to_bits());

    let source = b.variable(
        image_ptr_ty,
        None,
        spirv::StorageClass::UniformConstant,
        None,
    );
    b.decorate(
        source,
        spirv::Decoration::DescriptorSet,
        [Operand::LiteralBit32(EXPORT_SOURCE_SET)],
    );
    b.decorate(
        source,
        spirv::Decoration::Binding,
        [Operand::LiteralBit32(EXPORT_SOURCE_BINDING)],
    );
    let frag_coord = b.variable(coord_ptr_ty, None, spirv::StorageClass::Input, None);
    b.decorate(
        frag_coord,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::FragCoord)],
    );
    let output = b.variable(output_ptr_ty, None, spirv::StorageClass::Output, None);
    match target {
        ExportTarget::Depth => b.decorate(
            output,
            spirv::Decoration::BuiltIn,
            [Operand::BuiltIn(spirv::BuiltIn::FragDepth)],
        ),
        ExportTarget::Color => b.decorate(
            output,
            spirv::Decoration::Location,
            [Operand::LiteralBit32(0)],
        ),
    }

    let entry = b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)?;
    b.begin_block(None).map(drop)?;
    let coord = b.load(vec4_ty, None, frag_coord, None, [])?;
    let coord = b.vector_shuffle(vec2_ty, None, coord, coord, [0, 1])?;
    let texel_coord = b.convert_f_to_s(ivec2_ty, None, coord)?;
    let image = b.load(image_ty, None, source, None, [])?;
    let texel = b.image_fetch(
        vec4_ty,
        None,
        image,
        texel_coord,
        Some(spirv::ImageOperands::LOD),
        [Operand::IdRef(zero_i)],
    )?;
    let value = b.composite_extract(f32_ty, None, texel, [0])?;
    let stored = match target {
        ExportTarget::Depth => value,
        ExportTarget::Color => {
            b.composite_construct(vec4_ty, None, [value, zero_f, zero_f, one_f])?
        }
    };
    b.store(output, stored, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(
        spirv::ExecutionModel::Fragment,
        entry,
        "main",
        [source, frag_coord, output],
    );
    b.execution_mode(entry, spirv::ExecutionMode::OriginUpperLeft, []);
    if target == ExportTarget::Depth {
        b.execution_mode(entry, spirv::ExecutionMode::DepthReplacing, []);
    }
    Ok(b.module().assemble())
}

#[cfg(test)]
#[path = "image_export_shaders_tests.rs"]
mod tests;
