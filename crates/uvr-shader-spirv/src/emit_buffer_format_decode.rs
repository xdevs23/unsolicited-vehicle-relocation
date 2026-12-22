// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{
    BUFFER_FORMAT_NUMERIC_BITS, BufferFormatAccess, BufferNumericFormat, FormatRegisterWidth,
    ScalarType, ShaderError,
};

use crate::buffer_format_layout_switch::{FormatField, select_layout_fields};
use crate::emit_fn_builder::FnBuilder;

struct RawField {
    unsigned: Word,
    signed: Word,
}

pub(crate) fn numeric_code(fb: &mut FnBuilder<'_>, format: Word) -> Result<Word, ShaderError> {
    let mask = fb.const_u32((1 << BUFFER_FORMAT_NUMERIC_BITS) - 1);
    fb.u32(|b, ty| b.bitwise_and(ty, None, format, mask))
}

pub(crate) fn is_integer_numeric(
    fb: &mut FnBuilder<'_>,
    numeric: Word,
) -> Result<Word, ShaderError> {
    let last_integer = fb.const_u32(BufferNumericFormat::Sint.code());
    fb.bool(|b, ty| b.u_less_than_equal(ty, None, numeric, last_integer))
}

pub(crate) fn numeric_branches(
    fb: &mut FnBuilder<'_>,
    numeric: Word,
    components: usize,
    mut convert: impl FnMut(&mut FnBuilder<'_>, BufferNumericFormat, usize) -> Result<Word, ShaderError>,
) -> Result<Vec<Word>, ShaderError> {
    let cases: Vec<BufferNumericFormat> = BufferNumericFormat::ALL
        .into_iter()
        .filter(|&numeric| numeric != BufferNumericFormat::Uint)
        .collect();
    let codes: Vec<u32> = cases.iter().map(|numeric| numeric.code()).collect();
    let blocks = fb.switch_to_merge(numeric, &codes)?;
    let mut incoming: Vec<Vec<(Word, Word)>> = vec![Vec::new(); components];
    let labels = std::iter::once((BufferNumericFormat::Uint, blocks.default))
        .chain(cases.into_iter().zip(blocks.labels));
    for (numeric, label) in labels {
        fb.begin_block(label)?;
        for (component, values) in incoming.iter_mut().enumerate() {
            values.push((convert(fb, numeric, component)?, label));
        }
        fb.branch(blocks.merge)?;
    }
    fb.begin_block(blocks.merge)?;
    incoming
        .iter()
        .map(|values| fb.phi(ScalarType::U32, values))
        .collect()
}

fn extract_raw_field(
    fb: &mut FnBuilder<'_>,
    words: Word,
    components: u8,
    field: &FormatField,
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

fn decode_component(
    fb: &mut FnBuilder<'_>,
    numeric: BufferNumericFormat,
    raw: &RawField,
    field: &FormatField,
    component: usize,
    first_word: Word,
) -> Result<Word, ShaderError> {
    let value = match numeric {
        BufferNumericFormat::Uint => return Ok(raw.unsigned),
        BufferNumericFormat::Sint => raw.signed,
        BufferNumericFormat::Unorm => {
            let value = fb.f32(|b, ty| b.convert_u_to_f(ty, None, raw.unsigned))?;
            fb.f32(|b, ty| b.f_mul(ty, None, value, field.unorm_scale))?
        }
        BufferNumericFormat::Srgb => {
            let value = fb.f32(|b, ty| b.convert_u_to_f(ty, None, raw.unsigned))?;
            let unorm = fb.f32(|b, ty| b.f_mul(ty, None, value, field.unorm_scale))?;
            if component < 3 {
                srgb_to_linear(fb, unorm)?
            } else {
                unorm
            }
        }
        BufferNumericFormat::Snorm => {
            let value = fb.f32(|b, ty| b.convert_s_to_f(ty, None, raw.signed))?;
            let scaled = fb.f32(|b, ty| b.f_mul(ty, None, value, field.snorm_scale))?;
            let minus_one = fb.const_f32(-1.0);
            fb.glsl(ScalarType::F32, GLOp::FMax, &[scaled, minus_one])?
        }
        BufferNumericFormat::Uscaled => fb.f32(|b, ty| b.convert_u_to_f(ty, None, raw.unsigned))?,
        BufferNumericFormat::Sscaled => fb.f32(|b, ty| b.convert_s_to_f(ty, None, raw.signed))?,
        BufferNumericFormat::Float => {
            let half_bits = fb.u32(|b, ty| {
                b.shift_left_logical(ty, None, raw.unsigned, field.half_float_shift)
            })?;
            let widened = fb.unpack_half(half_bits)?;
            let widened = fb.u32(|b, ty| b.bitcast(ty, None, widened))?;
            let scale = shared_exp_scale(fb, first_word)?;
            let mant_mask = fb.const_u32(0x1FF);
            let mant_bits = fb.u32(|b, ty| b.bitwise_and(ty, None, raw.unsigned, mant_mask))?;
            let mant = fb.f32(|b, ty| b.convert_u_to_f(ty, None, mant_bits))?;
            let shared = fb.f32(|b, ty| b.f_mul(ty, None, mant, scale))?;
            let shared = fb.u32(|b, ty| b.bitcast(ty, None, shared))?;
            let nine = fb.const_u32(9);
            let is_shared = fb.bool(|b, ty| b.i_equal(ty, None, field.bits, nine))?;
            let narrowed = fb.u32(|b, ty| b.select(ty, None, is_shared, shared, widened))?;
            let full = fb.const_u32(u32::BITS);
            let is_full = fb.bool(|b, ty| b.i_equal(ty, None, field.bits, full))?;
            return fb.u32(|b, ty| b.select(ty, None, is_full, raw.unsigned, narrowed));
        }
    };
    fb.u32(|b, ty| b.bitcast(ty, None, value))
}

fn fill_missing_alpha(
    fb: &mut FnBuilder<'_>,
    alpha: Word,
    alpha_field: &FormatField,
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
    let words_ty = fb.u32_vector_ty(components)?;
    let result_ty = fb.u32_vector_ty(access.register_dwords())?;
    let (fn_id, params) = fb.begin(result_ty, &[u32_ty, u32_ty, words_ty])?;
    let &[format, byte_offset, words] = params.as_slice() else {
        return Err(fb.err());
    };
    let first_word = if components == 1 {
        words
    } else {
        fb.u32(|b, ty| b.composite_extract(ty, None, words, [0]))?
    };
    let numeric = numeric_code(fb, format)?;
    let layout = select_layout_fields(fb, format, components)?;
    let byte_in_word =
        fb.u32(|b, ty| b.bitwise_and(ty, None, byte_offset, layout.sub_dword_byte_mask))?;
    let bits_per_byte_log2 = fb.const_u32(3);
    let element_shift =
        fb.u32(|b, ty| b.shift_left_logical(ty, None, byte_in_word, bits_per_byte_log2))?;
    let raw = layout
        .fields
        .iter()
        .map(|field| extract_raw_field(fb, words, components, field, element_shift))
        .collect::<Result<Vec<_>, _>>()?;
    let mut values = numeric_branches(fb, numeric, raw.len(), |fb, numeric, component| {
        decode_component(
            fb,
            numeric,
            &raw[component],
            &layout.fields[component],
            component,
            first_word,
        )
    })?;
    let is_integer = is_integer_numeric(fb, numeric)?;
    if components == BufferFormatAccess::MAX_COMPONENTS
        && let (Some(alpha), Some(field)) = (values.last_mut(), layout.fields.last())
    {
        *alpha = fill_missing_alpha(fb, *alpha, field, is_integer)?;
    }
    let registers = match access.width {
        FormatRegisterWidth::Dword => values,
        FormatRegisterWidth::Half => {
            let raw_words = fb.split_u32_vector(words, components)?;
            let zero = fb.const_u32(0);
            let is_raw = fb.bool(|b, ty| b.i_equal(ty, None, format, zero))?;
            values
                .chunks(2)
                .zip(raw_words)
                .map(|(pair, raw_word)| {
                    let packed = pack_half_register(fb, pair, is_integer)?;
                    fb.u32(|b, ty| b.select(ty, None, is_raw, raw_word, packed))
                })
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    let result = fb.join_u32_vector(&registers)?;
    fb.finish(result)?;
    Ok(fn_id)
}
