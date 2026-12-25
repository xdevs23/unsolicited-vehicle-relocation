// SPDX-License-Identifier: MIT

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};

use crate::error::VulkanError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CompareMirrorTarget {
    D32Float,
    D32FloatClamped,
    D16Unorm,
}

pub(crate) const COMPARE_MIRROR_SET: u32 = 0;
pub(crate) const COMPARE_MIRROR_SRC_BINDING: u32 = 0;
pub(crate) const COMPARE_MIRROR_DST_BINDING: u32 = 1;
pub(crate) const COMPARE_MIRROR_WORKGROUP_SIDE: u32 = 8;
pub(crate) const COMPARE_MIRROR_PUSH_BYTES: u32 = 8;
const GLSL_STD_450_NCLAMP: u32 = 81;

struct CompareShaderState {
    b: Builder,
    glsl: u32,
    bool_ty: u32,
    u32_ty: u32,
    i32_ty: u32,
    f32_ty: u32,
    ivec2_ty: u32,
    vec4_ty: u32,
    image_ty: u32,
    buf_elem_ptr_ty: u32,
    zero_u: u32,
    one_u: u32,
    zero_i: u32,
    source: u32,
    dst_buf: u32,
    width: u32,
    height: u32,
    gx: u32,
    gy: u32,
}

impl CompareShaderState {
    fn fetch_red(&mut self, img: u32, col: u32, row_i32: u32) -> Result<u32, VulkanError> {
        let col_i32 = self.b.bitcast(self.i32_ty, None, col)?;
        let coord = self
            .b
            .composite_construct(self.ivec2_ty, None, [col_i32, row_i32])?;
        let texel = self.b.image_fetch(
            self.vec4_ty,
            None,
            img,
            coord,
            Some(spirv::ImageOperands::LOD),
            [Operand::IdRef(self.zero_i)],
        )?;
        Ok(self.b.composite_extract(self.f32_ty, None, texel, [0])?)
    }

    fn clamp_unit(&mut self, value: u32) -> Result<u32, VulkanError> {
        let zero_f = self.b.constant_bit32(self.f32_ty, 0.0f32.to_bits());
        let one_f = self.b.constant_bit32(self.f32_ty, 1.0f32.to_bits());
        Ok(self.b.ext_inst(
            self.f32_ty,
            None,
            self.glsl,
            GLSL_STD_450_NCLAMP,
            [
                Operand::IdRef(value),
                Operand::IdRef(zero_f),
                Operand::IdRef(one_f),
            ],
        )?)
    }

    fn quantize_unorm16(&mut self, value: u32) -> Result<u32, VulkanError> {
        let scale_f = self.b.constant_bit32(self.f32_ty, 65_535.0f32.to_bits());
        let half_f = self.b.constant_bit32(self.f32_ty, 0.5f32.to_bits());
        let clamped = self.clamp_unit(value)?;
        let scaled = self.b.f_mul(self.f32_ty, None, clamped, scale_f)?;
        let rounded = self.b.f_add(self.f32_ty, None, scaled, half_f)?;
        Ok(self.b.convert_f_to_u(self.u32_ty, None, rounded)?)
    }

    fn store_word(&mut self, index: u32, word: u32) -> Result<(), VulkanError> {
        let ptr = self.b.access_chain(
            self.buf_elem_ptr_ty,
            None,
            self.dst_buf,
            [self.zero_u, index],
        )?;
        self.b.store(ptr, word, None, [])?;
        Ok(())
    }

    fn emit_copy_body(&mut self, target: CompareMirrorTarget) -> Result<(), VulkanError> {
        let row_words = match target {
            CompareMirrorTarget::D32Float | CompareMirrorTarget::D32FloatClamped => self.width,
            CompareMirrorTarget::D16Unorm => {
                let plus_one = self.b.i_add(self.u32_ty, None, self.width, self.one_u)?;
                self.b
                    .shift_right_logical(self.u32_ty, None, plus_one, self.one_u)?
            }
        };
        let x_ok = self.b.u_less_than(self.bool_ty, None, self.gx, row_words)?;
        let y_ok = self
            .b
            .u_less_than(self.bool_ty, None, self.gy, self.height)?;
        let in_bounds = self.b.logical_and(self.bool_ty, None, x_ok, y_ok)?;
        let body_bb = self.b.id();
        let exit_bb = self.b.id();
        self.b
            .selection_merge(exit_bb, spirv::SelectionControl::NONE)?;
        self.b.branch_conditional(in_bounds, body_bb, exit_bb, [])?;

        self.b.begin_block(Some(body_bb)).map(drop)?;
        let img = self.b.load(self.image_ty, None, self.source, None, [])?;
        let row_i32 = self.b.bitcast(self.i32_ty, None, self.gy)?;
        let row_base = self.b.i_mul(self.u32_ty, None, self.gy, row_words)?;
        let dst_index = self.b.i_add(self.u32_ty, None, row_base, self.gx)?;

        match target {
            CompareMirrorTarget::D32Float => {
                let r = self.fetch_red(img, self.gx, row_i32)?;
                let bits = self.b.bitcast(self.u32_ty, None, r)?;
                self.store_word(dst_index, bits)?;
            }
            CompareMirrorTarget::D32FloatClamped => {
                let r = self.fetch_red(img, self.gx, row_i32)?;
                let clamped = self.clamp_unit(r)?;
                let bits = self.b.bitcast(self.u32_ty, None, clamped)?;
                self.store_word(dst_index, bits)?;
            }
            CompareMirrorTarget::D16Unorm => {
                let mask16 = self.b.constant_bit32(self.u32_ty, 0xFFFF);
                let shift16 = self.b.constant_bit32(self.u32_ty, 16);
                let x0 = self
                    .b
                    .shift_left_logical(self.u32_ty, None, self.gx, self.one_u)?;
                let x1 = self.b.i_add(self.u32_ty, None, x0, self.one_u)?;
                let has_x1 = self.b.u_less_than(self.bool_ty, None, x1, self.width)?;
                let x1_safe = self.b.select(self.u32_ty, None, has_x1, x1, x0)?;
                let r0 = self.fetch_red(img, x0, row_i32)?;
                let r1 = self.fetch_red(img, x1_safe, row_i32)?;
                let q0 = self.quantize_unorm16(r0)?;
                let q1_raw = self.quantize_unorm16(r1)?;
                let q1 = self
                    .b
                    .select(self.u32_ty, None, has_x1, q1_raw, self.zero_u)?;
                let lo = self.b.bitwise_and(self.u32_ty, None, q0, mask16)?;
                let hi_masked = self.b.bitwise_and(self.u32_ty, None, q1, mask16)?;
                let hi = self
                    .b
                    .shift_left_logical(self.u32_ty, None, hi_masked, shift16)?;
                let packed = self.b.bitwise_or(self.u32_ty, None, lo, hi)?;
                self.store_word(dst_index, packed)?;
            }
        }

        self.b.branch(exit_bb)?;
        self.b.begin_block(Some(exit_bb)).map(drop)?;
        self.b.ret()?;
        self.b.end_function()?;
        Ok(())
    }
}

struct ShaderInterface {
    source: u32,
    dst_buf: u32,
    push_const: u32,
    gid: u32,
    pc_elem_ptr_ty: u32,
    buf_elem_ptr_ty: u32,
    image_ty: u32,
}

fn declare_interface(b: &mut Builder, u32_ty: u32, f32_ty: u32, uvec3_ty: u32) -> ShaderInterface {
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
    let rarr_ty = b.type_runtime_array(u32_ty);
    b.decorate(
        rarr_ty,
        spirv::Decoration::ArrayStride,
        [Operand::LiteralBit32(4)],
    );
    let buf_struct_ty = b.type_struct([rarr_ty]);
    b.decorate(buf_struct_ty, spirv::Decoration::Block, []);
    b.member_decorate(
        buf_struct_ty,
        0,
        spirv::Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    let buf_ptr_ty = b.type_pointer(None, spirv::StorageClass::StorageBuffer, buf_struct_ty);
    let buf_elem_ptr_ty = b.type_pointer(None, spirv::StorageClass::StorageBuffer, u32_ty);
    let pc_struct_ty = b.type_struct([u32_ty, u32_ty]);
    b.decorate(pc_struct_ty, spirv::Decoration::Block, []);
    b.member_decorate(
        pc_struct_ty,
        0,
        spirv::Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    b.member_decorate(
        pc_struct_ty,
        1,
        spirv::Decoration::Offset,
        [Operand::LiteralBit32(4)],
    );
    let pc_ptr_ty = b.type_pointer(None, spirv::StorageClass::PushConstant, pc_struct_ty);
    let pc_elem_ptr_ty = b.type_pointer(None, spirv::StorageClass::PushConstant, u32_ty);
    let gid_ptr_ty = b.type_pointer(None, spirv::StorageClass::Input, uvec3_ty);

    let source = b.variable(
        image_ptr_ty,
        None,
        spirv::StorageClass::UniformConstant,
        None,
    );
    b.decorate(
        source,
        spirv::Decoration::DescriptorSet,
        [Operand::LiteralBit32(COMPARE_MIRROR_SET)],
    );
    b.decorate(
        source,
        spirv::Decoration::Binding,
        [Operand::LiteralBit32(COMPARE_MIRROR_SRC_BINDING)],
    );
    let dst_buf = b.variable(buf_ptr_ty, None, spirv::StorageClass::StorageBuffer, None);
    b.decorate(
        dst_buf,
        spirv::Decoration::DescriptorSet,
        [Operand::LiteralBit32(COMPARE_MIRROR_SET)],
    );
    b.decorate(
        dst_buf,
        spirv::Decoration::Binding,
        [Operand::LiteralBit32(COMPARE_MIRROR_DST_BINDING)],
    );
    b.decorate(dst_buf, spirv::Decoration::NonReadable, []);
    let push_const = b.variable(pc_ptr_ty, None, spirv::StorageClass::PushConstant, None);
    let gid = b.variable(gid_ptr_ty, None, spirv::StorageClass::Input, None);
    b.decorate(
        gid,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    ShaderInterface {
        source,
        dst_buf,
        push_const,
        gid,
        pc_elem_ptr_ty,
        buf_elem_ptr_ty,
        image_ty,
    }
}

pub(crate) fn build_compare_mirror_compute_spirv(
    target: CompareMirrorTarget,
) -> Result<Vec<u32>, VulkanError> {
    let mut b = Builder::new();
    b.set_version(1, 5);
    b.capability(spirv::Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);

    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let bool_ty = b.type_bool();
    let u32_ty = b.type_int(32, 0);
    let i32_ty = b.type_int(32, 1);
    let f32_ty = b.type_float(32, None);
    let uvec3_ty = b.type_vector(u32_ty, 3);
    let ivec2_ty = b.type_vector(i32_ty, 2);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let iface = declare_interface(&mut b, u32_ty, f32_ty, uvec3_ty);

    let zero_u = b.constant_bit32(u32_ty, 0);
    let one_u = b.constant_bit32(u32_ty, 1);
    let zero_i = b.constant_bit32(i32_ty, 0);

    let entry = b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)?;
    b.begin_block(None).map(drop)?;
    let width_ptr = b.access_chain(iface.pc_elem_ptr_ty, None, iface.push_const, [zero_u])?;
    let height_ptr = b.access_chain(iface.pc_elem_ptr_ty, None, iface.push_const, [one_u])?;
    let width = b.load(u32_ty, None, width_ptr, None, [])?;
    let height = b.load(u32_ty, None, height_ptr, None, [])?;
    let id = b.load(uvec3_ty, None, iface.gid, None, [])?;
    let gx = b.composite_extract(u32_ty, None, id, [0])?;
    let gy = b.composite_extract(u32_ty, None, id, [1])?;

    let mut s = CompareShaderState {
        b,
        glsl,
        bool_ty,
        u32_ty,
        i32_ty,
        f32_ty,
        ivec2_ty,
        vec4_ty,
        image_ty: iface.image_ty,
        buf_elem_ptr_ty: iface.buf_elem_ptr_ty,
        zero_u,
        one_u,
        zero_i,
        source: iface.source,
        dst_buf: iface.dst_buf,
        width,
        height,
        gx,
        gy,
    };
    s.emit_copy_body(target)?;
    s.b.entry_point(
        spirv::ExecutionModel::GLCompute,
        entry,
        "main",
        [iface.source, iface.dst_buf, iface.push_const, iface.gid],
    );
    s.b.execution_mode(
        entry,
        spirv::ExecutionMode::LocalSize,
        [
            COMPARE_MIRROR_WORKGROUP_SIDE,
            COMPARE_MIRROR_WORKGROUP_SIDE,
            1,
        ],
    );
    Ok(s.b.module().assemble())
}
