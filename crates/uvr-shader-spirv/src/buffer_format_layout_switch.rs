// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{
    BUFFER_FORMAT_NUMERIC_BITS, BufferComponentField, BufferFormatLayout, BufferNumericFormat,
    ScalarType, ShaderError,
};

use crate::emit_fn_builder::FnBuilder;

pub(crate) struct FormatField {
    pub(crate) word: Word,
    pub(crate) bit_offset: Word,
    pub(crate) bits: Word,
    pub(crate) half_float_shift: Word,
    pub(crate) unorm_scale: Word,
    pub(crate) snorm_scale: Word,
}

pub(crate) struct FormatLayoutFields {
    pub(crate) fields: Vec<FormatField>,
    pub(crate) sub_dword_byte_mask: Word,
}

struct LayoutCases {
    layouts: Vec<Option<BufferFormatLayout>>,
    labels: Vec<Word>,
}

const RAW_FIELD_BITS: u32 = u32::BITS;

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
    Ok(LayoutCases { layouts, labels })
}

pub(crate) fn select_layout_fields(
    fb: &mut FnBuilder<'_>,
    format: Word,
    components: u8,
) -> Result<FormatLayoutFields, ShaderError> {
    let cases = switch_on_layout(fb, format)?;
    let mut fields = Vec::with_capacity(usize::from(components));
    for component in 0..components {
        let field_u32 = |layout, get: fn(BufferComponentField) -> u32| {
            component_field(layout, component).map_or(0, get)
        };
        let scale = |layout, numeric| {
            component_field(layout, component).map_or(0.0, |field| normalized_scale(field, numeric))
        };
        fields.push(FormatField {
            word: cases.select_u32(fb, |layout| field_u32(layout, |f| f.word))?,
            bit_offset: cases.select_u32(fb, |layout| field_u32(layout, |f| f.bit_offset))?,
            bits: cases.select_u32(fb, |layout| field_u32(layout, |f| f.bits))?,
            half_float_shift: cases.select_u32(fb, |layout| {
                field_u32(layout, BufferComponentField::half_float_shift)
            })?,
            unorm_scale: cases
                .select_f32(fb, |layout| scale(layout, BufferNumericFormat::Unorm))?,
            snorm_scale: cases
                .select_f32(fb, |layout| scale(layout, BufferNumericFormat::Snorm))?,
        });
    }
    let sub_dword_byte_mask = cases.select_u32(fb, |layout| {
        layout.map_or(0, BufferFormatLayout::sub_dword_byte_mask)
    })?;
    Ok(FormatLayoutFields {
        fields,
        sub_dword_byte_mask,
    })
}

pub(crate) fn select_sub_dword_mask(
    fb: &mut FnBuilder<'_>,
    format: Word,
) -> Result<Word, ShaderError> {
    let cases = switch_on_layout(fb, format)?;
    cases.select_u32(fb, |layout| {
        layout.map_or(0, BufferFormatLayout::sub_dword_byte_mask)
    })
}

pub(crate) fn select_word_write_masks(
    fb: &mut FnBuilder<'_>,
    format: Word,
    components: u8,
) -> Result<Vec<Word>, ShaderError> {
    let cases = switch_on_layout(fb, format)?;
    (0..u32::from(components))
        .map(|word| {
            cases.select_u32(fb, |layout| {
                layout.map_or(0, |layout| layout.word_write_mask(components, word))
            })
        })
        .collect()
}
