// SPDX-License-Identifier: MIT

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use uvr_gfx_core::{CompiledShaderStage, ShaderStage};

use super::super::must;

pub(super) const UNORM16_STEP_BITS: u32 = 0x3780_0080;

pub(super) fn shader_builder() -> Builder {
    let mut builder = Builder::new();
    builder.set_version(1, 5);
    builder.capability(spirv::Capability::Shader);
    builder.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    builder
}

pub(super) fn stage(stage: ShaderStage, builder: Builder) -> CompiledShaderStage {
    CompiledShaderStage {
        stage,
        spirv_words: builder.module().assemble(),
        entry_point: String::from("main"),
        required_subgroup_size: None,
        require_full_subgroups: false,
    }
}

pub(super) fn material_classifier(width: u32, id_count: u32) -> CompiledShaderStage {
    let mut b = shader_builder();
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let u32_ty = b.type_int(32, 0);
    let f32_ty = b.type_float(32, None);
    let uvec2_ty = b.type_vector(u32_ty, 2);
    let uvec3_ty = b.type_vector(u32_ty, 3);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let image_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        2,
        spirv::ImageFormat::Unknown,
        None,
    );
    let image_ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, image_ty);
    let input_ptr = b.type_pointer(None, spirv::StorageClass::Input, uvec3_ty);
    let width = b.constant_bit32(u32_ty, width);
    let id_count = b.constant_bit32(u32_ty, id_count);
    let step = b.constant_bit32(f32_ty, UNORM16_STEP_BITS);
    let target = b.variable(image_ptr, None, spirv::StorageClass::UniformConstant, None);
    b.decorate(
        target,
        spirv::Decoration::DescriptorSet,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(
        target,
        spirv::Decoration::Binding,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(target, spirv::Decoration::NonReadable, []);
    let invocation = b.variable(input_ptr, None, spirv::StorageClass::Input, None);
    b.decorate(
        invocation,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "classifier entry",
    );
    must(b.begin_block(None).map(drop), "classifier block");
    let gid = must(b.load(uvec3_ty, None, invocation, None, []), "gid");
    let x = must(b.composite_extract(u32_ty, None, gid, [0]), "x");
    let y = must(b.composite_extract(u32_ty, None, gid, [1]), "y");
    let row = must(b.i_mul(u32_ty, None, y, width), "row");
    let index = must(b.i_add(u32_ty, None, row, x), "index");
    let id = must(b.u_mod(u32_ty, None, index, id_count), "id");
    let id = must(b.convert_u_to_f(f32_ty, None, id), "id float");
    let value = must(b.f_mul(f32_ty, None, id, step), "value");
    let texel = must(
        b.composite_construct(vec4_ty, None, [value, value, value, value]),
        "texel",
    );
    let coord = must(b.composite_construct(uvec2_ty, None, [x, y]), "coord");
    let image = must(b.load(image_ty, None, target, None, []), "image");
    must(b.image_write(image, coord, texel, None, []), "write");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        entry,
        "main",
        [target, invocation],
    );
    b.execution_mode(entry, spirv::ExecutionMode::LocalSize, [8, 8, 1]);
    stage(ShaderStage::Compute, b)
}

pub(super) fn constant_depth_vertex() -> CompiledShaderStage {
    let mut b = shader_builder();
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let i32_ty = b.type_int(32, 1);
    let f32_ty = b.type_float(32, None);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let block_ty = b.type_struct([f32_ty]);
    b.decorate(block_ty, spirv::Decoration::Block, []);
    b.member_decorate(
        block_ty,
        0,
        spirv::Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    let block_ptr = b.type_pointer(None, spirv::StorageClass::PushConstant, block_ty);
    let depth_ptr = b.type_pointer(None, spirv::StorageClass::PushConstant, f32_ty);
    let index_ptr = b.type_pointer(None, spirv::StorageClass::Input, i32_ty);
    let position_ptr = b.type_pointer(None, spirv::StorageClass::Output, vec4_ty);
    let zero = b.constant_bit32(i32_ty, 0);
    let one = b.constant_bit32(i32_ty, 1);
    let two = b.constant_bit32(i32_ty, 2);
    let one_f = b.constant_bit32(f32_ty, 1.0f32.to_bits());
    let two_f = b.constant_bit32(f32_ty, 2.0f32.to_bits());
    let block = b.variable(block_ptr, None, spirv::StorageClass::PushConstant, None);
    let vertex_index = b.variable(index_ptr, None, spirv::StorageClass::Input, None);
    b.decorate(
        vertex_index,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::VertexIndex)],
    );
    let position = b.variable(position_ptr, None, spirv::StorageClass::Output, None);
    b.decorate(
        position,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::Position)],
    );
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "vertex entry",
    );
    must(b.begin_block(None).map(drop), "vertex block");
    let index = must(b.load(i32_ty, None, vertex_index, None, []), "index");
    let shifted = must(b.shift_left_logical(i32_ty, None, index, one), "shift");
    let [x, y] = [shifted, index].map(|source| {
        let bit = must(b.bitwise_and(i32_ty, None, source, two), "corner bit");
        let corner = must(b.convert_s_to_f(f32_ty, None, bit), "corner");
        let scaled = must(b.f_mul(f32_ty, None, corner, two_f), "scale");
        must(b.f_sub(f32_ty, None, scaled, one_f), "offset")
    });
    let depth_address = must(b.access_chain(depth_ptr, None, block, [zero]), "depth ptr");
    let depth = must(b.load(f32_ty, None, depth_address, None, []), "depth");
    let clip = must(
        b.composite_construct(vec4_ty, None, [x, y, depth, one_f]),
        "clip",
    );
    must(b.store(position, clip, None, []), "store");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::Vertex,
        entry,
        "main",
        [block, vertex_index, position],
    );
    stage(ShaderStage::Vertex, b)
}

pub(super) fn white_fragment() -> CompiledShaderStage {
    let mut b = shader_builder();
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let f32_ty = b.type_float(32, None);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let output_ptr = b.type_pointer(None, spirv::StorageClass::Output, vec4_ty);
    let one = b.constant_bit32(f32_ty, 1.0f32.to_bits());
    let white = b.constant_composite(vec4_ty, [one; 4]);
    let output = b.variable(output_ptr, None, spirv::StorageClass::Output, None);
    b.decorate(
        output,
        spirv::Decoration::Location,
        [Operand::LiteralBit32(0)],
    );
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "fragment entry",
    );
    must(b.begin_block(None).map(drop), "fragment block");
    must(b.store(output, white, None, []), "store");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(spirv::ExecutionModel::Fragment, entry, "main", [output]);
    b.execution_mode(entry, spirv::ExecutionMode::OriginUpperLeft, []);
    stage(ShaderStage::Fragment, b)
}
