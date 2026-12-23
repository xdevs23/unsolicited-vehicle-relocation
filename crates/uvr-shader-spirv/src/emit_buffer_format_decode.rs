// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{
    BufferFormatAccess, BufferNumericFormat, FormatRegisterWidth, ScalarType, ShaderError,
};

use crate::emit_fn_builder::FnBuilder;
use crate::resolved_buffer_format::{ResolvedField, ResolvedFormat, resolved_format_ty};

pub(crate) const SRGB_CURVED_COMPONENTS: usize = 3;

struct RawField {
    unsigned: Word,
    signed: Word,
}

fn extract_raw_field(
    fb: &mut FnBuilder<'_>,
    words: Word,
    components: u8,
    field: &ResolvedField,
    element_shift: Word,
) -> Result<RawField, ShaderError> {
    let word = if components == 1 {
        words
    } else {
        fb.u32(|b, ty| b.vector_extract_dynamic(ty, None, words, field.word))?
    };
    let offset = fb.u32(|b, ty| b.i_add(ty, None, field.bit_offset, element_shift))?;
    let unsigned = fb.u32(|b, ty| b.bit_field_u_extract(ty, None, word, offset, field.bits))?;
    let signed_word = fb.i32(|b, ty| b.bitcast(ty, None, word))?;
    let signed =
        fb.i32(|b, ty| b.bit_field_s_extract(ty, None, signed_word, offset, field.bits))?;
    Ok(RawField { unsigned, signed })
}

fn srgb_to_linear(fb: &mut FnBuilder<'_>, value: Word) -> Result<Word, ShaderError> {
    let cutoff = fb.const_f32(0.04045);
    let low_div = fb.const_f32(12.92);
    let offset = fb.const_f32(0.055);
    let high_div = fb.const_f32(1.055);
    let gamma = fb.const_f32(2.4);
    let low = fb.f32(|b, ty| b.f_div(ty, None, value, low_div))?;
    let shifted = fb.f32(|b, ty| b.f_add(ty, None, value, offset))?;
    let base = fb.f32(|b, ty| b.f_div(ty, None, shifted, high_div))?;
    let high = fb.glsl(ScalarType::F32, GLOp::Pow, &[base, gamma])?;
    let is_low = fb.bool(|b, ty| b.f_ord_less_than_equal(ty, None, value, cutoff))?;
    fb.f32(|b, ty| b.select(ty, None, is_low, low, high))
}

fn shared_exp_scale(fb: &mut FnBuilder<'_>, first_word: Word) -> Result<Word, ShaderError> {
    let exp_offset = fb.const_u32(27);
    let exp_bits = fb.const_u32(5);
    let bias = fb.const_u32(103);
    let mant_bits = fb.const_u32(23);
    let exp = fb.u32(|b, ty| b.bit_field_u_extract(ty, None, first_word, exp_offset, exp_bits))?;
    let biased = fb.u32(|b, ty| b.i_add(ty, None, exp, bias))?;
    let scale_bits = fb.u32(|b, ty| b.shift_left_logical(ty, None, biased, mant_bits))?;
    fb.f32(|b, ty| b.bitcast(ty, None, scale_bits))
}

fn decode_scaled(
    fb: &mut FnBuilder<'_>,
    format: &ResolvedFormat,
    field: &ResolvedField,
    raw: &RawField,
    component: usize,
    shared_scale: Word,
) -> Result<Word, ShaderError> {
    let from_unsigned = fb.f32(|b, ty| b.convert_u_to_f(ty, None, raw.unsigned))?;
    let from_signed = fb.f32(|b, ty| b.convert_s_to_f(ty, None, raw.signed))?;
    let number =
        fb.f32(|b, ty| b.select(ty, None, format.is_signed, from_signed, from_unsigned))?;
    let scale = fb.f32(|b, ty| {
        b.select(
            ty,
            None,
            format.is_shared_exponent,
            shared_scale,
            field.scale,
        )
    })?;
    let scaled = fb.f32(|b, ty| b.f_mul(ty, None, number, scale))?;
    let bounded = fb.glsl(ScalarType::F32, GLOp::FMax, &[scaled, format.lower_bound])?;
    if component >= SRGB_CURVED_COMPONENTS {
        return Ok(bounded);
    }
    let linear = srgb_to_linear(fb, bounded)?;
    fb.f32(|b, ty| b.select(ty, None, format.is_srgb, linear, bounded))
}

fn decode_component(
    fb: &mut FnBuilder<'_>,
    format: &ResolvedFormat,
    field: &ResolvedField,
    raw: &RawField,
    component: usize,
    shared_scale: Word,
) -> Result<Word, ShaderError> {
    let signed_bits = fb.u32(|b, ty| b.bitcast(ty, None, raw.signed))?;
    let bit_pattern =
        fb.u32(|b, ty| b.select(ty, None, format.is_signed, signed_bits, raw.unsigned))?;
    let scaled = decode_scaled(fb, format, field, raw, component, shared_scale)?;
    let scaled = fb.u32(|b, ty| b.bitcast(ty, None, scaled))?;
    let half_bits =
        fb.u32(|b, ty| b.shift_left_logical(ty, None, raw.unsigned, field.half_float_shift))?;
    let widened = fb.unpack_half(half_bits)?;
    let widened = fb.u32(|b, ty| b.bitcast(ty, None, widened))?;
    let number = fb.u32(|b, ty| b.select(ty, None, format.is_half_float, widened, scaled))?;
    fb.u32(|b, ty| b.select(ty, None, format.is_bit_pattern, bit_pattern, number))
}

fn fill_missing_alpha(
    fb: &mut FnBuilder<'_>,
    alpha: Word,
    alpha_field: &ResolvedField,
    is_integer: Word,
) -> Result<Word, ShaderError> {
    let zero = fb.const_u32(0);
    let integer_one = fb.const_u32(BufferNumericFormat::Uint.one_bits());
    let float_one = fb.const_u32(BufferNumericFormat::Float.one_bits());
    let one = fb.u32(|b, ty| b.select(ty, None, is_integer, integer_one, float_one))?;
    let present = fb.bool(|b, ty| b.i_not_equal(ty, None, alpha_field.bits, zero))?;
    fb.u32(|b, ty| b.select(ty, None, present, alpha, one))
}

fn pack_half_register(
    fb: &mut FnBuilder<'_>,
    pair: &[Word],
    is_integer: Word,
) -> Result<Word, ShaderError> {
    let mask = fb.const_u32(0xFFFF);
    let high_shift = fb.const_u32(16);
    let zero = fb.const_u32(0);
    let low = pair.first().copied().unwrap_or(zero);
    let high = pair.get(1).copied().unwrap_or(zero);
    let low_bits = fb.u32(|b, ty| b.bitwise_and(ty, None, low, mask))?;
    let high_bits = fb.u32(|b, ty| b.shift_left_logical(ty, None, high, high_shift))?;
    let integers = fb.u32(|b, ty| b.bitwise_or(ty, None, low_bits, high_bits))?;
    let low_float = fb.f32(|b, ty| b.bitcast(ty, None, low))?;
    let high_float = fb.f32(|b, ty| b.bitcast(ty, None, high))?;
    let floats = fb.pack_halves(low_float, high_float)?;
    fb.u32(|b, ty| b.select(ty, None, is_integer, integers, floats))
}

pub(crate) fn emit_format_decode_fn(
    fb: &mut FnBuilder<'_>,
    access: BufferFormatAccess,
) -> Result<Word, ShaderError> {
    let components = access.components;
    let u32_ty = fb.u32_vector_ty(1)?;
    let resolved_ty = resolved_format_ty(fb);
    let words_ty = fb.u32_vector_ty(components)?;
    let result_ty = fb.u32_vector_ty(access.register_dwords())?;
    let (fn_id, params) = fb.begin(result_ty, &[resolved_ty, u32_ty, words_ty])?;
    let &[resolved, byte_offset, words] = params.as_slice() else {
        return Err(fb.err());
    };
    let first_word = if components == 1 {
        words
    } else {
        fb.u32(|b, ty| b.composite_extract(ty, None, words, [0]))?
    };
    let format = ResolvedFormat::unpack(fb, resolved, components)?;
    let byte_in_word =
        fb.u32(|b, ty| b.bitwise_and(ty, None, byte_offset, format.sub_dword_byte_mask))?;
    let bits_per_byte_log2 = fb.const_u32(3);
    let element_shift =
        fb.u32(|b, ty| b.shift_left_logical(ty, None, byte_in_word, bits_per_byte_log2))?;
    let shared_scale = shared_exp_scale(fb, first_word)?;
    let mut values = Vec::with_capacity(format.fields.len());
    for (component, field) in format.fields.iter().enumerate() {
        let raw = extract_raw_field(fb, words, components, field, element_shift)?;
        values.push(decode_component(
            fb,
            &format,
            field,
            &raw,
            component,
            shared_scale,
        )?);
    }
    if components == BufferFormatAccess::MAX_COMPONENTS
        && let (Some(alpha), Some(field)) = (values.last_mut(), format.fields.last())
    {
        *alpha = fill_missing_alpha(fb, *alpha, field, format.is_integer)?;
    }
    let registers = match access.width {
        FormatRegisterWidth::Dword => values,
        FormatRegisterWidth::Half => {
            let raw_words = fb.split_u32_vector(words, components)?;
            let zero = fb.const_u32(0);
            let is_raw = fb.bool(|b, ty| b.i_equal(ty, None, format.format, zero))?;
            values
                .chunks(2)
                .zip(raw_words)
                .map(|(pair, raw_word)| {
                    let packed = pack_half_register(fb, pair, format.is_integer)?;
                    fb.u32(|b, ty| b.select(ty, None, is_raw, raw_word, packed))
                })
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    let result = fb.join_u32_vector(&registers)?;
    fb.finish(result)?;
    Ok(fn_id)
}
