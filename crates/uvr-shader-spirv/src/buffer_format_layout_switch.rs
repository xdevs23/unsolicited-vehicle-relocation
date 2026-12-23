// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{
    BUFFER_FORMAT_NUMERIC_BITS, BufferComponentField, BufferFormatAccess, BufferFormatLayout,
    BufferNumericFormat, ScalarType, ShaderError,
};

use crate::emit_fn_builder::FnBuilder;
use crate::resolved_buffer_format::{ResolvedField, ResolvedFormat};

struct LayoutField {
    word: Word,
    bit_offset: Word,
    bits: Word,
    half_float_shift: Word,
    unorm_scale: Word,
    snorm_scale: Word,
}

struct LayoutCases {
    layouts: Vec<Option<BufferFormatLayout>>,
    labels: Vec<Word>,
    merge: Word,
}

pub(crate) struct ResolvedAtMerge {
    pub(crate) resolved: Word,
    pub(crate) merge: Word,
}

const RAW_FIELD_BITS: u32 = u32::BITS;
const SHARED_EXPONENT_MANTISSA_BITS: u32 = 9;

fn component_field(
    layout: Option<BufferFormatLayout>,
    component: u8,
) -> Option<BufferComponentField> {
    match layout {
        None => Some(BufferComponentField {
            word: u32::from(component),
            bit_offset: 0,
            bits: RAW_FIELD_BITS,
        }),
        Some(layout) => layout.component_field(component),
    }
}

fn normalized_scale(field: BufferComponentField, numeric: BufferNumericFormat) -> f32 {
    field.normalized_max(numeric).map_or(0.0, f32::recip)
}

pub(crate) fn numeric_matches(
    fb: &mut FnBuilder<'_>,
    format: Word,
    matches: impl Fn(BufferNumericFormat) -> bool,
) -> Result<Word, ShaderError> {
    let mask = fb.const_u32((1 << BUFFER_FORMAT_NUMERIC_BITS) - 1);
    let numeric = fb.u32(|b, ty| b.bitwise_and(ty, None, format, mask))?;
    let matching_codes = BufferNumericFormat::ALL
        .into_iter()
        .filter(|&numeric| matches(numeric))
        .fold(0u32, |codes, numeric| codes | (1 << numeric.code()));
    let matching_codes = fb.const_u32(matching_codes);
    let one = fb.const_u32(1);
    let zero = fb.const_u32(0);
    let shifted = fb.u32(|b, ty| b.shift_right_logical(ty, None, matching_codes, numeric))?;
    let selected_code = fb.u32(|b, ty| b.bitwise_and(ty, None, shifted, one))?;
    fb.bool(|b, ty| b.i_not_equal(ty, None, selected_code, zero))
}

impl LayoutCases {
    fn select_u32(
        &self,
        fb: &mut FnBuilder<'_>,
        value: impl Fn(Option<BufferFormatLayout>) -> u32,
    ) -> Result<Word, ShaderError> {
        let incoming: Vec<(Word, Word)> = self
            .layouts
            .iter()
            .zip(&self.labels)
            .map(|(&layout, &label)| (fb.const_u32(value(layout)), label))
            .collect();
        fb.phi(ScalarType::U32, &incoming)
    }

    fn select_f32(
        &self,
        fb: &mut FnBuilder<'_>,
        value: impl Fn(Option<BufferFormatLayout>) -> f32,
    ) -> Result<Word, ShaderError> {
        let incoming: Vec<(Word, Word)> = self
            .layouts
            .iter()
            .zip(&self.labels)
            .map(|(&layout, &label)| (fb.const_f32(value(layout)), label))
            .collect();
        fb.phi(ScalarType::F32, &incoming)
    }
}

fn switch_on_layout(fb: &mut FnBuilder<'_>, format: Word) -> Result<LayoutCases, ShaderError> {
    let numeric_bits = fb.const_u32(BUFFER_FORMAT_NUMERIC_BITS);
    let layout = fb.u32(|b, ty| b.shift_right_logical(ty, None, format, numeric_bits))?;
    let codes = BufferFormatLayout::ALL.map(BufferFormatLayout::code);
    let blocks = fb.switch_to_merge(layout, &codes)?;
    let mut labels = vec![blocks.default];
    labels.extend(blocks.labels);
    for &label in &labels {
        fb.begin_block(label)?;
        fb.branch(blocks.merge)?;
    }
    fb.begin_block(blocks.merge)?;
    let mut layouts = vec![None];
    layouts.extend(BufferFormatLayout::ALL.map(Some));
    Ok(LayoutCases {
        layouts,
        labels,
        merge: blocks.merge,
    })
}

fn select_layout_field(
    fb: &mut FnBuilder<'_>,
    cases: &LayoutCases,
    component: u8,
) -> Result<LayoutField, ShaderError> {
    let field_u32 = |layout, get: fn(BufferComponentField) -> u32| {
        component_field(layout, component).map_or(0, get)
    };
    let scale = |layout, numeric| {
        component_field(layout, component).map_or(0.0, |field| normalized_scale(field, numeric))
    };
    Ok(LayoutField {
        word: cases.select_u32(fb, |layout| field_u32(layout, |f| f.word))?,
        bit_offset: cases.select_u32(fb, |layout| field_u32(layout, |f| f.bit_offset))?,
        bits: cases.select_u32(fb, |layout| field_u32(layout, |f| f.bits))?,
        half_float_shift: cases.select_u32(fb, |layout| {
            field_u32(layout, BufferComponentField::half_float_shift)
        })?,
        unorm_scale: cases.select_f32(fb, |layout| scale(layout, BufferNumericFormat::Unorm))?,
        snorm_scale: cases.select_f32(fb, |layout| scale(layout, BufferNumericFormat::Snorm))?,
    })
}

fn resolve_field(
    fb: &mut FnBuilder<'_>,
    field: &LayoutField,
    is_normalized: Word,
    is_signed: Word,
) -> Result<ResolvedField, ShaderError> {
    let normalized =
        fb.f32(|b, ty| b.select(ty, None, is_signed, field.snorm_scale, field.unorm_scale))?;
    let unscaled = fb.const_f32(1.0);
    Ok(ResolvedField {
        word: field.word,
        bit_offset: field.bit_offset,
        bits: field.bits,
        half_float_shift: field.half_float_shift,
        scale: fb.f32(|b, ty| b.select(ty, None, is_normalized, normalized, unscaled))?,
    })
}

pub(crate) fn resolve_format(
    fb: &mut FnBuilder<'_>,
    format: Word,
) -> Result<ResolvedAtMerge, ShaderError> {
    let cases = switch_on_layout(fb, format)?;
    let layout_fields = (0..BufferFormatAccess::MAX_COMPONENTS)
        .map(|component| select_layout_field(fb, &cases, component))
        .collect::<Result<Vec<_>, _>>()?;
    let sub_dword_byte_mask = cases.select_u32(fb, |layout| {
        layout.map_or(0, BufferFormatLayout::sub_dword_byte_mask)
    })?;
    let first_bits = layout_fields.first().ok_or_else(|| fb.err())?.bits;

    let is_integer = numeric_matches(fb, format, BufferNumericFormat::is_integer)?;
    let is_signed = numeric_matches(fb, format, BufferNumericFormat::is_signed_field)?;
    let is_normalized = numeric_matches(fb, format, BufferNumericFormat::is_normalized)?;
    let is_float = numeric_matches(fb, format, |n| n == BufferNumericFormat::Float)?;
    let is_srgb = numeric_matches(fb, format, |n| n == BufferNumericFormat::Srgb)?;

    let raw_bits = fb.const_u32(RAW_FIELD_BITS);
    let mantissa_bits = fb.const_u32(SHARED_EXPONENT_MANTISSA_BITS);
    let has_full_words = fb.bool(|b, ty| b.i_equal(ty, None, first_bits, raw_bits))?;
    let is_shared_exponent = fb.bool(|b, ty| b.i_equal(ty, None, first_bits, mantissa_bits))?;
    let is_bit_pattern = fb.bool(|b, ty| b.logical_or(ty, None, is_integer, has_full_words))?;
    let is_scaled = fb.bool(|b, ty| b.logical_or(ty, None, is_bit_pattern, is_shared_exponent))?;
    let is_packed = fb.bool(|b, ty| b.logical_not(ty, None, is_scaled))?;
    let is_half_float = fb.bool(|b, ty| b.logical_and(ty, None, is_float, is_packed))?;

    let snorm_bound = fb.const_f32(-1.0);
    let unbounded = fb.const_f32(f32::MIN);
    let lower_bound = fb.f32(|b, ty| b.select(ty, None, is_normalized, snorm_bound, unbounded))?;
    let fields = layout_fields
        .iter()
        .map(|field| resolve_field(fb, field, is_normalized, is_signed))
        .collect::<Result<Vec<_>, _>>()?;
    let resolved = ResolvedFormat {
        format,
        sub_dword_byte_mask,
        is_integer,
        is_signed,
        is_bit_pattern,
        is_half_float,
        is_shared_exponent,
        is_srgb,
        lower_bound,
        fields,
    }
    .pack(fb)?;
    Ok(ResolvedAtMerge {
        resolved,
        merge: cases.merge,
    })
}
