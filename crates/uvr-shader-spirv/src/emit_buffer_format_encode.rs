// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{
    BufferFormatAccess, BufferNumericFormat, FormatRegisterWidth, ScalarType, ShaderError,
};

use crate::buffer_format_layout_switch::{
    FormatField, select_layout_fields, select_sub_dword_mask, select_word_write_masks,
};
use crate::emit_buffer_format_decode::{is_integer_numeric, numeric_branches, numeric_code};
use crate::emit_fn_builder::FnBuilder;

struct FieldLimits {
    max_unsigned: Word,
    max_signed: Word,
}

fn field_limits(fb: &mut FnBuilder<'_>, field: &FormatField) -> Result<FieldLimits, ShaderError> {
    let ones = fb.const_u32(u32::MAX);
    let zero = fb.const_u32(0);
    let one = fb.const_u32(1);
    let max_unsigned = fb.u32(|b, ty| b.bit_field_u_extract(ty, None, ones, zero, field.bits))?;
    let max_signed = fb.u32(|b, ty| b.shift_right_logical(ty, None, max_unsigned, one))?;
    Ok(FieldLimits {
        max_unsigned,
        max_signed,
    })
}

fn widen_half_registers(
    fb: &mut FnBuilder<'_>,
    registers: &[Word],
    components: u8,
    numeric: Word,
) -> Result<Vec<Word>, ShaderError> {
    let is_integer = is_integer_numeric(fb, numeric)?;
    let sint = fb.const_u32(BufferNumericFormat::Sint.code());
    let is_signed = fb.bool(|b, ty| b.i_equal(ty, None, numeric, sint))?;
    let half_bits = fb.const_u32(16);
    (0..usize::from(components))
        .map(|component| {
            let register = registers[component / 2];
            let offset = fb.const_u32(if component % 2 == 0 { 0 } else { 16 });
            let unsigned =
                fb.u32(|b, ty| b.bit_field_u_extract(ty, None, register, offset, half_bits))?;
            let signed_register = fb.i32(|b, ty| b.bitcast(ty, None, register))?;
            let signed = fb
                .i32(|b, ty| b.bit_field_s_extract(ty, None, signed_register, offset, half_bits))?;
            let signed = fb.u32(|b, ty| b.bitcast(ty, None, signed))?;
            let integer = fb.u32(|b, ty| b.select(ty, None, is_signed, signed, unsigned))?;
            let float = fb.unpack_half(unsigned)?;
            let float = fb.u32(|b, ty| b.bitcast(ty, None, float))?;
            fb.u32(|b, ty| b.select(ty, None, is_integer, integer, float))
        })
        .collect()
}

fn clamp_float(
    fb: &mut FnBuilder<'_>,
    value: Word,
    low: Word,
    high: Word,
) -> Result<Word, ShaderError> {
    let value = fb.f32(|b, ty| b.bitcast(ty, None, value))?;
    let is_nan = fb.bool(|b, ty| b.is_nan(ty, None, value))?;
    let zero = fb.const_f32(0.0);
    let clamped = fb.glsl(ScalarType::F32, GLOp::NClamp, &[value, low, high])?;
    fb.f32(|b, ty| b.select(ty, None, is_nan, zero, clamped))
}

fn linear_to_srgb(fb: &mut FnBuilder<'_>, value: Word) -> Result<Word, ShaderError> {
    let cutoff = fb.const_f32(0.003_130_8);
    let low_mul = fb.const_f32(12.92);
    let high_mul = fb.const_f32(1.055);
    let high_sub = fb.const_f32(0.055);
    let inv_gamma = fb.const_f32(1.0 / 2.4);
    let low = fb.f32(|b, ty| b.f_mul(ty, None, value, low_mul))?;
    let powered = fb.glsl(ScalarType::F32, GLOp::Pow, &[value, inv_gamma])?;
    let scaled = fb.f32(|b, ty| b.f_mul(ty, None, high_mul, powered))?;
    let high = fb.f32(|b, ty| b.f_sub(ty, None, scaled, high_sub))?;
    let is_low = fb.bool(|b, ty| b.f_ord_less_than_equal(ty, None, value, cutoff))?;
    fb.f32(|b, ty| b.select(ty, None, is_low, low, high))
}

fn encode_normalized(
    fb: &mut FnBuilder<'_>,
    value: Word,
    low: Word,
    max: Word,
) -> Result<Word, ShaderError> {
    let one = fb.const_f32(1.0);
    let clamped = clamp_float(fb, value, low, one)?;
    let max = fb.f32(|b, ty| b.convert_u_to_f(ty, None, max))?;
    let scaled = fb.f32(|b, ty| b.f_mul(ty, None, clamped, max))?;
    fb.glsl(ScalarType::F32, GLOp::RoundEven, &[scaled])
}

fn encode_float(
    fb: &mut FnBuilder<'_>,
    value: Word,
    field: &FormatField,
) -> Result<Word, ShaderError> {
    let zero = fb.const_u32(0);
    let zero_float = fb.const_f32(0.0);
    let full = fb.const_u32(u32::BITS);
    let float = fb.f32(|b, ty| b.bitcast(ty, None, value))?;
    let is_nan = fb.bool(|b, ty| b.is_nan(ty, None, float))?;
    let non_negative = fb.glsl(ScalarType::F32, GLOp::NMax, &[float, zero_float])?;
    let is_unsigned = fb.bool(|b, ty| b.i_not_equal(ty, None, field.half_float_shift, zero))?;
    let source = fb.f32(|b, ty| b.select(ty, None, is_unsigned, non_negative, float))?;
    let half = fb.pack_halves(source, zero_float)?;
    let half_qnan = fb.const_u32(0x7E00);
    let is_unsigned_nan = fb.bool(|b, ty| b.logical_and(ty, None, is_unsigned, is_nan))?;
    let half = fb.u32(|b, ty| b.select(ty, None, is_unsigned_nan, half_qnan, half))?;
    let narrowed = fb.u32(|b, ty| b.shift_right_logical(ty, None, half, field.half_float_shift))?;
    let is_full = fb.bool(|b, ty| b.i_equal(ty, None, field.bits, full))?;
    fb.u32(|b, ty| b.select(ty, None, is_full, value, narrowed))
}

fn encode_component(
    fb: &mut FnBuilder<'_>,
    numeric: BufferNumericFormat,
    value: Word,
    field: &FormatField,
    limits: &FieldLimits,
    component: usize,
) -> Result<Word, ShaderError> {
    let signed = match numeric {
        BufferNumericFormat::Uint => {
            return fb.glsl(ScalarType::U32, GLOp::UMin, &[value, limits.max_unsigned]);
        }
        BufferNumericFormat::Float => return encode_float(fb, value, field),
        BufferNumericFormat::Unorm => {
            let low = fb.const_f32(0.0);
            let rounded = encode_normalized(fb, value, low, limits.max_unsigned)?;
            return fb.u32(|b, ty| b.convert_f_to_u(ty, None, rounded));
        }
        BufferNumericFormat::Srgb => {
            let low = fb.const_f32(0.0);
            let one = fb.const_f32(1.0);
            let clamped = clamp_float(fb, value, low, one)?;
            let curved = if component < 3 {
                linear_to_srgb(fb, clamped)?
            } else {
                clamped
            };
            let max = fb.f32(|b, ty| b.convert_u_to_f(ty, None, limits.max_unsigned))?;
            let scaled = fb.f32(|b, ty| b.f_mul(ty, None, curved, max))?;
            let rounded = fb.glsl(ScalarType::F32, GLOp::RoundEven, &[scaled])?;
            return fb.u32(|b, ty| b.convert_f_to_u(ty, None, rounded));
        }
        BufferNumericFormat::Uscaled => {
            let low = fb.const_f32(0.0);
            let high = fb.f32(|b, ty| b.convert_u_to_f(ty, None, limits.max_unsigned))?;
            let clamped = clamp_float(fb, value, low, high)?;
            return fb.u32(|b, ty| b.convert_f_to_u(ty, None, clamped));
        }
        BufferNumericFormat::Sint => {
            let value = fb.i32(|b, ty| b.bitcast(ty, None, value))?;
            let min = fb.u32(|b, ty| b.not(ty, None, limits.max_signed))?;
            let min = fb.i32(|b, ty| b.bitcast(ty, None, min))?;
            let max = fb.i32(|b, ty| b.bitcast(ty, None, limits.max_signed))?;
            fb.glsl(ScalarType::I32, GLOp::SClamp, &[value, min, max])?
        }
        BufferNumericFormat::Snorm => {
            let low = fb.const_f32(-1.0);
            let rounded = encode_normalized(fb, value, low, limits.max_signed)?;
            fb.i32(|b, ty| b.convert_f_to_s(ty, None, rounded))?
        }
        BufferNumericFormat::Sscaled => {
            let min = fb.u32(|b, ty| b.not(ty, None, limits.max_signed))?;
            let min = fb.i32(|b, ty| b.bitcast(ty, None, min))?;
            let low = fb.f32(|b, ty| b.convert_s_to_f(ty, None, min))?;
            let high = fb.f32(|b, ty| b.convert_u_to_f(ty, None, limits.max_signed))?;
            let clamped = clamp_float(fb, value, low, high)?;
            fb.i32(|b, ty| b.convert_f_to_s(ty, None, clamped))?
        }
    };
    fb.u32(|b, ty| b.bitcast(ty, None, signed))
}

fn assemble_words(
    fb: &mut FnBuilder<'_>,
    encoded: &[Word],
    fields: &[FormatField],
    limits: &[FieldLimits],
) -> Result<Vec<Word>, ShaderError> {
    let zero = fb.const_u32(0);
    let mut placed = Vec::with_capacity(encoded.len());
    for ((&value, field), limit) in encoded.iter().zip(fields).zip(limits) {
        let masked = fb.u32(|b, ty| b.bitwise_and(ty, None, value, limit.max_unsigned))?;
        let shifted = fb.u32(|b, ty| b.shift_left_logical(ty, None, masked, field.bit_offset))?;
        placed.push(shifted);
    }
    let mut words = Vec::with_capacity(encoded.len());
    for (word_index, _) in (0u32..).zip(encoded) {
        let index = fb.const_u32(word_index);
        let mut word = zero;
        for (&bits, field) in placed.iter().zip(fields) {
            let in_word = fb.bool(|b, ty| b.i_equal(ty, None, field.word, index))?;
            let selected = fb.u32(|b, ty| b.select(ty, None, in_word, bits, zero))?;
            word = fb.u32(|b, ty| b.bitwise_or(ty, None, word, selected))?;
        }
        words.push(word);
    }
    Ok(words)
}

pub(crate) fn emit_format_encode_fn(
    fb: &mut FnBuilder<'_>,
    access: BufferFormatAccess,
) -> Result<Word, ShaderError> {
    let components = access.components;
    let register_dwords = access.register_dwords();
    let u32_ty = fb.u32_vector_ty(1)?;
    let value_ty = fb.u32_vector_ty(register_dwords)?;
    let words_ty = fb.u32_vector_ty(components)?;
    let (fn_id, params) = fb.begin(words_ty, &[u32_ty, value_ty])?;
    let &[format, value] = params.as_slice() else {
        return Err(fb.err());
    };
    let registers = fb.split_u32_vector(value, register_dwords)?;
    let numeric = numeric_code(fb, format)?;
    let layout = select_layout_fields(fb, format, components)?;
    let values = match access.width {
        FormatRegisterWidth::Dword => registers.clone(),
        FormatRegisterWidth::Half => widen_half_registers(fb, &registers, components, numeric)?,
    };
    let limits = layout
        .fields
        .iter()
        .map(|field| field_limits(fb, field))
        .collect::<Result<Vec<_>, _>>()?;
    let encoded = numeric_branches(fb, numeric, values.len(), |fb, numeric, component| {
        encode_component(
            fb,
            numeric,
            values[component],
            &layout.fields[component],
            &limits[component],
            component,
        )
    })?;
    let mut words = assemble_words(fb, &encoded, &layout.fields, &limits)?;
    if access.width == FormatRegisterWidth::Half {
        let zero = fb.const_u32(0);
        let is_raw = fb.bool(|b, ty| b.i_equal(ty, None, format, zero))?;
        for (word, register) in words.iter_mut().zip(registers) {
            let typed = *word;
            *word = fb.u32(|b, ty| b.select(ty, None, is_raw, register, typed))?;
        }
    }
    let result = fb.join_u32_vector(&words)?;
    fb.finish(result)?;
    Ok(fn_id)
}

pub(crate) fn emit_sub_dword_mask_fn(fb: &mut FnBuilder<'_>) -> Result<Word, ShaderError> {
    let u32_ty = fb.u32_vector_ty(1)?;
    let (fn_id, params) = fb.begin(u32_ty, &[u32_ty])?;
    let &[format] = params.as_slice() else {
        return Err(fb.err());
    };
    let mask = select_sub_dword_mask(fb, format)?;
    fb.finish(mask)?;
    Ok(fn_id)
}

pub(crate) fn emit_word_write_masks_fn(
    fb: &mut FnBuilder<'_>,
    access: BufferFormatAccess,
) -> Result<Word, ShaderError> {
    let u32_ty = fb.u32_vector_ty(1)?;
    let masks_ty = fb.u32_vector_ty(access.components)?;
    let (fn_id, params) = fb.begin(masks_ty, &[u32_ty])?;
    let &[format] = params.as_slice() else {
        return Err(fb.err());
    };
    let masks = select_word_write_masks(fb, format, access.components)?;
    let result = fb.join_u32_vector(&masks)?;
    fb.finish(result)?;
    Ok(fn_id)
}
