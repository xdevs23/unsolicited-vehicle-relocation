// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{BufferFormatAccess, ScalarType, ShaderError};

use crate::emit_fn_builder::FnBuilder;

const SHARED_MEMBERS: [ScalarType; 9] = [
    ScalarType::U32,
    ScalarType::U32,
    ScalarType::Bool,
    ScalarType::Bool,
    ScalarType::Bool,
    ScalarType::Bool,
    ScalarType::Bool,
    ScalarType::Bool,
    ScalarType::F32,
];
const FIELD_MEMBERS: [ScalarType; 5] = [
    ScalarType::U32,
    ScalarType::U32,
    ScalarType::U32,
    ScalarType::U32,
    ScalarType::F32,
];

pub(crate) struct ResolvedField {
    pub(crate) word: Word,
    pub(crate) bit_offset: Word,
    pub(crate) bits: Word,
    pub(crate) half_float_shift: Word,
    pub(crate) scale: Word,
}

pub(crate) struct ResolvedFormat {
    pub(crate) format: Word,
    pub(crate) sub_dword_byte_mask: Word,
    pub(crate) is_integer: Word,
    pub(crate) is_signed: Word,
    pub(crate) is_bit_pattern: Word,
    pub(crate) is_half_float: Word,
    pub(crate) is_shared_exponent: Word,
    pub(crate) is_srgb: Word,
    pub(crate) lower_bound: Word,
    pub(crate) fields: Vec<ResolvedField>,
}

fn member_scalars(components: u8) -> impl Iterator<Item = ScalarType> {
    SHARED_MEMBERS
        .into_iter()
        .chain(std::iter::repeat_n(FIELD_MEMBERS, usize::from(components)).flatten())
}

pub(crate) fn resolved_format_ty(fb: &mut FnBuilder<'_>) -> Word {
    let members: Vec<Word> = member_scalars(BufferFormatAccess::MAX_COMPONENTS)
        .map(|scalar| fb.types.scalar_ty(fb.builder, scalar))
        .collect();
    fb.builder.type_struct(members)
}

impl ResolvedFormat {
    pub(crate) fn pack(&self, fb: &mut FnBuilder<'_>) -> Result<Word, ShaderError> {
        let ty = resolved_format_ty(fb);
        let shared = [
            self.format,
            self.sub_dword_byte_mask,
            self.is_integer,
            self.is_signed,
            self.is_bit_pattern,
            self.is_half_float,
            self.is_shared_exponent,
            self.is_srgb,
            self.lower_bound,
        ];
        let fields = self.fields.iter().flat_map(|field| {
            [
                field.word,
                field.bit_offset,
                field.bits,
                field.half_float_shift,
                field.scale,
            ]
        });
        fb.builder
            .composite_construct(ty, None, shared.into_iter().chain(fields))
            .map_err(|_| fb.err())
    }

    pub(crate) fn unpack(
        fb: &mut FnBuilder<'_>,
        resolved: Word,
        components: u8,
    ) -> Result<Self, ShaderError> {
        let members = (0u32..)
            .zip(member_scalars(components))
            .map(|(member, scalar)| {
                fb.emit(scalar, |b, ty| {
                    b.composite_extract(ty, None, resolved, [member])
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let &[
            format,
            sub_dword_byte_mask,
            is_integer,
            is_signed,
            is_bit_pattern,
            is_half_float,
            is_shared_exponent,
            is_srgb,
            lower_bound,
            ref field_members @ ..,
        ] = members.as_slice()
        else {
            return Err(fb.err());
        };
        let (field_members, _) = field_members.as_chunks::<{ FIELD_MEMBERS.len() }>();
        let fields = field_members
            .iter()
            .map(
                |&[word, bit_offset, bits, half_float_shift, scale]| ResolvedField {
                    word,
                    bit_offset,
                    bits,
                    half_float_shift,
                    scale,
                },
            )
            .collect();
        Ok(Self {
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
        })
    }
}
