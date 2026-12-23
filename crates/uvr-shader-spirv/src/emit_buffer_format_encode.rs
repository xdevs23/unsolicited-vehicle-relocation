// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{
    BufferFormatAccess, BufferNumericFormat, FormatRegisterWidth, ScalarType, ShaderError,
};

use crate::buffer_format_layout_switch::numeric_matches;
use crate::emit_buffer_format_decode::SRGB_CURVED_COMPONENTS;
use crate::emit_fn_builder::FnBuilder;
use crate::resolved_buffer_format::{ResolvedField, ResolvedFormat, resolved_format_ty};

struct FieldLimits {
    max_unsigned: Word,
    max_signed: Word,
    min_signed: Word,
}

fn field_limits(fb: &mut FnBuilder<'_>, field: &ResolvedField) -> Result<FieldLimits, ShaderError> {
    let ones = fb.const_u32(u32::MAX);
    let zero = fb.const_u32(0);
    let one = fb.const_u32(1);
    let max_unsigned = fb.u32(|b, ty| b.bit_field_u_extract(ty, None, ones, zero, field.bits))?;
    let max_signed = fb.u32(|b, ty| b.shift_right_logical(ty, None, max_unsigned, one))?;
    let min_signed = fb.u32(|b, ty| b.not(ty, None, max_signed))?;
    Ok(FieldLimits {
        max_unsigned,
        max_signed,
        min_signed,
    })
}

fn widen_half_registers(
    fb: &mut FnBuilder<'_>,
    registers: &[Word],
    components: u8,
    format: &ResolvedFormat,
) -> Result<Vec<Word>, ShaderError> {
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
            let integer = fb.u32(|b, ty| b.select(ty, None, format.is_signed, signed, unsigned))?;
            let float = fb.unpack_half(unsigned)?;
            let float = fb.u32(|b, ty| b.bitcast(ty, None, float))?;
            fb.u32(|b, ty| b.select(ty, None, format.is_integer, integer, float))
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

fn encode_float(
    fb: &mut FnBuilder<'_>,
    value: Word,
    field: &ResolvedField,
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

fn encode_integer(
    fb: &mut FnBuilder<'_>,
    format: &ResolvedFormat,
    value: Word,
    limits: &FieldLimits,
) -> Result<Word, ShaderError> {
    let unsigned = fb.glsl(ScalarType::U32, GLOp::UMin, &[value, limits.max_unsigned])?;
    let value = fb.i32(|b, ty| b.bitcast(ty, None, value))?;
    let min = fb.i32(|b, ty| b.bitcast(ty, None, limits.min_signed))?;
    let max = fb.i32(|b, ty| b.bitcast(ty, None, limits.max_signed))?;
    let signed = fb.glsl(ScalarType::I32, GLOp::SClamp, &[value, min, max])?;
    let signed = fb.u32(|b, ty| b.bitcast(ty, None, signed))?;
    fb.u32(|b, ty| b.select(ty, None, format.is_signed, signed, unsigned))
}

fn encode_scaled(
    fb: &mut FnBuilder<'_>,
    format: &ResolvedFormat,
    is_scaled: Word,
    is_normalized: Word,
    value: Word,
    limits: &FieldLimits,
    component: usize,
) -> Result<Word, ShaderError> {
    let zero = fb.const_f32(0.0);
    let one = fb.const_f32(1.0);
    let minus_one = fb.const_f32(-1.0);
    let max = fb.u32(|b, ty| {
        b.select(
            ty,
            None,
            format.is_signed,
            limits.max_signed,
            limits.max_unsigned,
        )
    })?;
    let max = fb.f32(|b, ty| b.convert_u_to_f(ty, None, max))?;
    let min_signed = fb.i32(|b, ty| b.bitcast(ty, None, limits.min_signed))?;
    let min_signed = fb.f32(|b, ty| b.convert_s_to_f(ty, None, min_signed))?;
    let signed_low = fb.f32(|b, ty| b.select(ty, None, is_normalized, minus_one, min_signed))?;
    let low = fb.f32(|b, ty| b.select(ty, None, format.is_signed, signed_low, zero))?;
    let high = fb.f32(|b, ty| b.select(ty, None, is_normalized, one, max))?;
    let clamped = clamp_float(fb, value, low, high)?;
    let curved = if component < SRGB_CURVED_COMPONENTS {
        let gamma = linear_to_srgb(fb, clamped)?;
        fb.f32(|b, ty| b.select(ty, None, format.is_srgb, gamma, clamped))?
    } else {
        clamped
    };
    let normalized = fb.f32(|b, ty| b.f_mul(ty, None, curved, max))?;
    let rounded = fb.glsl(ScalarType::F32, GLOp::RoundEven, &[normalized])?;
    let number = fb.f32(|b, ty| b.select(ty, None, is_normalized, rounded, clamped))?;
    let is_unsigned_scaled = fb.bool(|b, ty| b.logical_not(ty, None, format.is_signed))?;
    let use_unsigned = fb.bool(|b, ty| b.logical_and(ty, None, is_scaled, is_unsigned_scaled))?;
    let use_signed = fb.bool(|b, ty| b.logical_and(ty, None, is_scaled, format.is_signed))?;
    let unsigned_input = fb.f32(|b, ty| b.select(ty, None, use_unsigned, number, zero))?;
    let signed_input = fb.f32(|b, ty| b.select(ty, None, use_signed, number, zero))?;
    let unsigned = fb.u32(|b, ty| b.convert_f_to_u(ty, None, unsigned_input))?;
    let signed = fb.i32(|b, ty| b.convert_f_to_s(ty, None, signed_input))?;
    let signed = fb.u32(|b, ty| b.bitcast(ty, None, signed))?;
    fb.u32(|b, ty| b.select(ty, None, format.is_signed, signed, unsigned))
}

fn assemble_write_masks(
    fb: &mut FnBuilder<'_>,
    fields: &[ResolvedField],
) -> Result<Vec<Word>, ShaderError> {
    let limits = fields
        .iter()
        .map(|field| field_limits(fb, field))
        .collect::<Result<Vec<_>, _>>()?;
    let full: Vec<Word> = limits.iter().map(|limit| limit.max_unsigned).collect();
    assemble_words(fb, &full, fields, &limits)
}

fn assemble_words(
    fb: &mut FnBuilder<'_>,
    encoded: &[Word],
    fields: &[ResolvedField],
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
    let resolved_ty = resolved_format_ty(fb);
    let value_ty = fb.u32_vector_ty(register_dwords)?;
    let words_ty = fb.u32_vector_ty(components)?;
    let (fn_id, params) = fb.begin(words_ty, &[resolved_ty, value_ty])?;
    let &[resolved, value] = params.as_slice() else {
        return Err(fb.err());
    };
    let registers = fb.split_u32_vector(value, register_dwords)?;
    let format = ResolvedFormat::unpack(fb, resolved, components)?;
    let zero = fb.const_u32(0);
    let is_raw = fb.bool(|b, ty| b.i_equal(ty, None, format.format, zero))?;
    let is_normalized = numeric_matches(fb, format.format, BufferNumericFormat::is_normalized)?;
    let is_float = numeric_matches(fb, format.format, |n| n == BufferNumericFormat::Float)?;
    let is_non_scaled_numeric =
        fb.bool(|b, ty| b.logical_or(ty, None, format.is_integer, is_float))?;
    let is_non_scaled = fb.bool(|b, ty| b.logical_or(ty, None, is_raw, is_non_scaled_numeric))?;
    let is_scaled = fb.bool(|b, ty| b.logical_not(ty, None, is_non_scaled))?;
    let values = match access.width {
        FormatRegisterWidth::Dword => registers.clone(),
        FormatRegisterWidth::Half => widen_half_registers(fb, &registers, components, &format)?,
    };
    let limits = format
        .fields
        .iter()
        .map(|field| field_limits(fb, field))
        .collect::<Result<Vec<_>, _>>()?;
    let mut encoded = Vec::with_capacity(values.len());
    for (component, ((&value, field), limits)) in
        values.iter().zip(&format.fields).zip(&limits).enumerate()
    {
        let integer = encode_integer(fb, &format, value, limits)?;
        let float = encode_float(fb, value, field)?;
        let scaled = encode_scaled(
            fb,
            &format,
            is_scaled,
            is_normalized,
            value,
            limits,
            component,
        )?;
        let number = fb.u32(|b, ty| b.select(ty, None, is_float, float, scaled))?;
        encoded.push(fb.u32(|b, ty| b.select(ty, None, format.is_integer, integer, number))?);
    }
    let mut words = assemble_words(fb, &encoded, &format.fields, &limits)?;
    if access.width == FormatRegisterWidth::Half {
        for (word, register) in words.iter_mut().zip(registers) {
            let typed = *word;
            *word = fb.u32(|b, ty| b.select(ty, None, is_raw, register, typed))?;
        }
    }
    let result = fb.join_u32_vector(&words)?;
    fb.finish(result)?;
    Ok(fn_id)
}

pub(crate) fn emit_word_write_masks_fn(
    fb: &mut FnBuilder<'_>,
    access: BufferFormatAccess,
) -> Result<Word, ShaderError> {
    let resolved_ty = resolved_format_ty(fb);
    let masks_ty = fb.u32_vector_ty(access.components)?;
    let (fn_id, params) = fb.begin(masks_ty, &[resolved_ty])?;
    let &[resolved] = params.as_slice() else {
        return Err(fb.err());
    };
    let format = ResolvedFormat::unpack(fb, resolved, access.components)?;
    let masks = assemble_write_masks(fb, &format.fields)?;
    let result = fb.join_u32_vector(&masks)?;
    fb.finish(result)?;
    Ok(fn_id)
}
