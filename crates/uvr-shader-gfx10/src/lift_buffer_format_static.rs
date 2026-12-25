// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, BufferComponentField, BufferFormatAccess, BufferFormatLayout,
    BufferNumericFormat, ComparePredicate, FormatRegisterWidth, IrOp, IrType, ResourceRef,
    ScalarType, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_buffer_format::{
    merge_half_registers, split_half_registers, write_format_register,
};
use crate::lift_mem::add_byte_stride;
use crate::lift_vop_ext::emit_bin;

#[derive(Clone, Copy)]
pub(crate) struct StaticFormat {
    pub(crate) layout: BufferFormatLayout,
    pub(crate) numeric: BufferNumericFormat,
}

pub(crate) struct StaticFormatAccess {
    pub(crate) buffer: ResourceRef,
    pub(crate) byte_offset: ValueId,
    pub(crate) format: StaticFormat,
    pub(crate) access: BufferFormatAccess,
    pub(crate) coherent: bool,
}

struct SubDwordLane {
    aligned_offset: ValueId,
    bit_shift: Option<ValueId>,
}

struct Emit<'c, 'a> {
    ctx: &'c mut LiftContext<'a>,
    block: BlockId,
}

impl Emit<'_, '_> {
    fn const_u32(&mut self, value: u32) -> ValueId {
        self.ctx.ssa.emit_const(ScalarType::U32, u64::from(value))
    }

    fn const_f32(&mut self, value: f32) -> ValueId {
        self.ctx
            .ssa
            .emit_const(ScalarType::F32, u64::from(value.to_bits()))
    }

    fn bin(&mut self, scalar: ScalarType, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        emit_bin(self.ctx, self.block, scalar, op, lhs, rhs)
    }

    fn unary(&mut self, scalar: ScalarType, op: UnaryOp, value: ValueId) -> ValueId {
        self.ctx.ssa.emit(
            self.block,
            IrType::Scalar(scalar),
            IrOp::Unary { op, value },
        )
    }

    fn select(
        &mut self,
        scalar: ScalarType,
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    ) -> ValueId {
        self.ctx.ssa.emit(
            self.block,
            IrType::Scalar(scalar),
            IrOp::Select {
                cond,
                if_true,
                if_false,
            },
        )
    }

    fn is_nan_f32(&mut self, value: ValueId) -> ValueId {
        self.ctx.ssa.emit(
            self.block,
            IrType::Scalar(ScalarType::Bool),
            IrOp::Compare {
                predicate: ComparePredicate::UnorderedNe,
                lhs: value,
                rhs: value,
            },
        )
    }

    fn convert(&mut self, scalar: ScalarType, value: ValueId) -> ValueId {
        self.ctx
            .ssa
            .emit(self.block, IrType::Scalar(scalar), IrOp::Convert { value })
    }

    fn reinterpret(&mut self, scalar: ScalarType, value: ValueId) -> ValueId {
        self.ctx.ensure_scalar(self.block, value, scalar)
    }

    fn locate_element(&mut self, byte_offset: ValueId, layout: BufferFormatLayout) -> SubDwordLane {
        let byte_mask = layout.sub_dword_byte_mask();
        if byte_mask == 0 {
            return SubDwordLane {
                aligned_offset: byte_offset,
                bit_shift: None,
            };
        }
        let dword_mask = self.const_u32(!3);
        let aligned_offset = self.bin(ScalarType::U32, BinaryOp::BitAnd, byte_offset, dword_mask);
        let byte_mask = self.const_u32(byte_mask);
        let byte = self.bin(ScalarType::U32, BinaryOp::BitAnd, byte_offset, byte_mask);
        let bits_per_byte_log2 = self.const_u32(3);
        let bit_shift = self.bin(ScalarType::U32, BinaryOp::Shl, byte, bits_per_byte_log2);
        SubDwordLane {
            aligned_offset,
            bit_shift: Some(bit_shift),
        }
    }

    fn extract_field(
        &mut self,
        word: ValueId,
        field: BufferComponentField,
        bit_shift: Option<ValueId>,
        signed: bool,
    ) -> ValueId {
        if field.bits == u32::BITS {
            return word;
        }
        let field_offset = self.const_u32(field.bit_offset);
        let offset = match bit_shift {
            None => field_offset,
            Some(shift) if field.bit_offset == 0 => shift,
            Some(shift) => self.bin(ScalarType::U32, BinaryOp::Add, shift, field_offset),
        };
        let count = self.const_u32(field.bits);
        let scalar = if signed {
            ScalarType::I32
        } else {
            ScalarType::U32
        };
        let value = self.reinterpret(scalar, word);
        self.ctx.ssa.emit(
            self.block,
            IrType::Scalar(scalar),
            IrOp::BitFieldExtract {
                value,
                offset,
                count,
                signed,
            },
        )
    }

    fn decode_field(
        &mut self,
        raw: ValueId,
        field: BufferComponentField,
        numeric: BufferNumericFormat,
    ) -> ValueId {
        match numeric {
            BufferNumericFormat::Uint | BufferNumericFormat::Sint => raw,
            BufferNumericFormat::Uscaled | BufferNumericFormat::Sscaled => {
                self.convert(ScalarType::F32, raw)
            }
            BufferNumericFormat::Unorm | BufferNumericFormat::Snorm | BufferNumericFormat::Srgb => {
                let value = self.convert(ScalarType::F32, raw);
                let max = field.normalized_max(numeric).unwrap_or(1.0);
                let scale = self.const_f32(max.recip());
                let scaled = self.bin(ScalarType::F32, BinaryOp::Mul, value, scale);
                if numeric != BufferNumericFormat::Snorm {
                    return scaled;
                }
                let minus_one = self.const_f32(-1.0);
                self.bin(ScalarType::F32, BinaryOp::Max, scaled, minus_one)
            }
            BufferNumericFormat::Float if field.bits == u32::BITS => {
                self.reinterpret(ScalarType::F32, raw)
            }
            BufferNumericFormat::Float => {
                let half_bits = if field.half_float_shift() == 0 {
                    raw
                } else {
                    let shift = self.const_u32(field.half_float_shift());
                    self.bin(ScalarType::U32, BinaryOp::Shl, raw, shift)
                };
                let half = self.reinterpret(ScalarType::F16, half_bits);
                self.convert(ScalarType::F32, half)
            }
        }
    }

    fn half_register_bits(&mut self, value: ValueId, numeric: BufferNumericFormat) -> ValueId {
        if numeric.is_integer() {
            let bits = self.reinterpret(ScalarType::U32, value);
            let mask = self.const_u32(0xFFFF);
            return self.bin(ScalarType::U32, BinaryOp::BitAnd, bits, mask);
        }
        let value = self.reinterpret(ScalarType::F32, value);
        let half = self.convert(ScalarType::F16, value);
        self.reinterpret(ScalarType::U32, half)
    }

    fn pack_half_registers(
        &mut self,
        values: &[ValueId],
        numeric: BufferNumericFormat,
    ) -> Vec<ValueId> {
        values
            .chunks(2)
            .map(|pair| {
                let low = self.half_register_bits(pair[0], numeric);
                let Some(&high) = pair.get(1) else {
                    return low;
                };
                let high = self.half_register_bits(high, numeric);
                merge_half_registers(self.ctx, self.block, low, high)
            })
            .collect()
    }

    fn store_source(
        &mut self,
        bits: ValueId,
        numeric: BufferNumericFormat,
        width: FormatRegisterWidth,
    ) -> ValueId {
        match (width, numeric) {
            (_, BufferNumericFormat::Uint) => bits,
            (FormatRegisterWidth::Dword, BufferNumericFormat::Sint) => {
                self.reinterpret(ScalarType::I32, bits)
            }
            (FormatRegisterWidth::Half, BufferNumericFormat::Sint) => {
                let half = BufferComponentField {
                    word: 0,
                    bit_offset: 0,
                    bits: 16,
                };
                self.extract_field(bits, half, None, true)
            }
            (FormatRegisterWidth::Dword, _) => self.reinterpret(ScalarType::F32, bits),
            (FormatRegisterWidth::Half, _) => {
                let half = self.reinterpret(ScalarType::F16, bits);
                self.convert(ScalarType::F32, half)
            }
        }
    }

    fn clamp(
        &mut self,
        scalar: ScalarType,
        value: ValueId,
        low: ValueId,
        high: ValueId,
    ) -> ValueId {
        let raised = self.bin(scalar, BinaryOp::Max, value, low);
        self.bin(scalar, BinaryOp::Min, raised, high)
    }

    fn clamp_f32_nan_zero(&mut self, value: ValueId, low: ValueId, high: ValueId) -> ValueId {
        let is_nan = self.is_nan_f32(value);
        let zero = self.const_f32(0.0);
        let clamped = self.clamp(ScalarType::F32, value, low, high);
        self.select(ScalarType::F32, is_nan, zero, clamped)
    }

    fn encode_field(
        &mut self,
        value: ValueId,
        field: BufferComponentField,
        numeric: BufferNumericFormat,
    ) -> ValueId {
        if field.bits == u32::BITS {
            return self.reinterpret(ScalarType::U32, value);
        }
        let encoded = match numeric {
            BufferNumericFormat::Uint => {
                let max = self.const_u32(field.max_unsigned());
                return self.bin(ScalarType::U32, BinaryOp::Min, value, max);
            }
            BufferNumericFormat::Sint => {
                let max = field.max_signed();
                let [low, high] = [!max, max]
                    .map(|bits| self.ctx.ssa.emit_const(ScalarType::I32, u64::from(bits)));
                self.clamp(ScalarType::I32, value, low, high)
            }
            BufferNumericFormat::Float => return self.encode_small_float(value, field),
            _ => {
                let signed = numeric.is_signed_field();
                let max = field.normalized_max(numeric).unwrap_or(1.0);
                let normalized = matches!(
                    numeric,
                    BufferNumericFormat::Unorm
                        | BufferNumericFormat::Snorm
                        | BufferNumericFormat::Srgb
                );
                let (low, high) = match (normalized, signed) {
                    (true, true) => (-1.0, 1.0),
                    (true, false) => (0.0, 1.0),
                    (false, true) => (-max - 1.0, max),
                    (false, false) => (0.0, max),
                };
                let low = self.const_f32(low);
                let high = self.const_f32(high);
                let mut scaled = self.clamp_f32_nan_zero(value, low, high);
                if normalized {
                    let max = self.const_f32(max);
                    let wide = self.bin(ScalarType::F32, BinaryOp::Mul, scaled, max);
                    scaled = self.unary(ScalarType::F32, UnaryOp::RoundEven, wide);
                }
                let integer = if signed {
                    ScalarType::I32
                } else {
                    ScalarType::U32
                };
                self.convert(integer, scaled)
            }
        };
        let bits = self.reinterpret(ScalarType::U32, encoded);
        let mask = self.const_u32(field.max_unsigned());
        self.bin(ScalarType::U32, BinaryOp::BitAnd, bits, mask)
    }

    fn encode_small_float(&mut self, value: ValueId, field: BufferComponentField) -> ValueId {
        let shift = field.half_float_shift();
        if shift == 0 {
            let half = self.convert(ScalarType::F16, value);
            return self.reinterpret(ScalarType::U32, half);
        }
        let is_nan = self.is_nan_f32(value);
        let zero = self.const_f32(0.0);
        let non_negative = self.bin(ScalarType::F32, BinaryOp::Max, value, zero);
        let half = self.convert(ScalarType::F16, non_negative);
        let bits = self.reinterpret(ScalarType::U32, half);
        let qnan = self.const_u32(0x7E00);
        let safe_bits = self.select(ScalarType::U32, is_nan, qnan, bits);
        let shift = self.const_u32(shift);
        self.bin(ScalarType::U32, BinaryOp::ShrLogical, safe_bits, shift)
    }

    fn encode_words(
        &mut self,
        target: &StaticFormatAccess,
        registers: &[ValueId],
    ) -> [Option<ValueId>; 4] {
        let StaticFormat { layout, numeric } = target.format;
        let components = split_half_registers(self.ctx, self.block, registers, target.access);
        let mut words: [Option<ValueId>; 4] = [None; 4];
        for (component, &bits) in components.iter().enumerate() {
            let Ok(comp_idx) = u8::try_from(component) else {
                break;
            };
            let Some(field) = layout.component_field(comp_idx) else {
                continue;
            };
            let source = self.store_source(bits, numeric, target.access.width);
            let encoded = self.encode_field(source, field, numeric);
            let placed = if field.bit_offset == 0 {
                encoded
            } else {
                let offset = self.const_u32(field.bit_offset);
                self.bin(ScalarType::U32, BinaryOp::Shl, encoded, offset)
            };
            let word_idx = usize::try_from(field.word).unwrap_or(0);
            words[word_idx] = Some(match words[word_idx] {
                Some(existing) => self.bin(ScalarType::U32, BinaryOp::BitOr, existing, placed),
                None => placed,
            });
        }
        words
    }

    fn store_masked_word(
        &mut self,
        target: &StaticFormatAccess,
        byte_offset: ValueId,
        bit_shift: Option<ValueId>,
        raw_mask: u32,
        value: ValueId,
        predicate: Option<ValueId>,
    ) {
        let base_mask = self.const_u32(raw_mask);
        let (mask, placed) = match bit_shift {
            None => (base_mask, value),
            Some(shift) => (
                self.bin(ScalarType::U32, BinaryOp::Shl, base_mask, shift),
                self.bin(ScalarType::U32, BinaryOp::Shl, value, shift),
            ),
        };
        let clear_mask = self.unary(ScalarType::U32, UnaryOp::Not, mask);
        self.ctx.ssa.emit_void(
            self.block,
            IrOp::BufferMaskedStore {
                buffer: target.buffer,
                byte_offset,
                clear_mask,
                value: placed,
                predicate,
                coherent: target.coherent,
            },
        );
    }
}

pub(crate) fn emit_static_load(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    target: &StaticFormatAccess,
    vdata: u8,
) {
    let StaticFormat { layout, numeric } = target.format;
    let access = target.access;
    let mut emit = Emit { ctx, block };
    let element = emit.locate_element(target.byte_offset, layout);
    let mut words: [Option<ValueId>; 4] = [None; 4];
    let mut values = Vec::with_capacity(usize::from(access.components));
    for component in 0..access.components {
        let Some(field) = layout.component_field(component) else {
            let is_alpha = component + 1 == BufferFormatAccess::MAX_COMPONENTS;
            let fill = emit.const_u32(if is_alpha { numeric.one_bits() } else { 0 });
            values.push(fill);
            continue;
        };
        let word_idx = usize::try_from(field.word).unwrap_or(0);
        let word = if let Some(loaded) = words[word_idx] {
            loaded
        } else {
            let byte_offset =
                add_byte_stride(emit.ctx, block, element.aligned_offset, field.word * 4);
            let loaded = emit.ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::BufferLoad {
                    buffer: target.buffer,
                    byte_offset,
                    coherent: target.coherent,
                },
            );
            words[word_idx] = Some(loaded);
            loaded
        };
        let raw = emit.extract_field(word, field, element.bit_shift, numeric.is_signed_field());
        values.push(emit.decode_field(raw, field, numeric));
    }
    let registers = match access.width {
        FormatRegisterWidth::Dword => values,
        FormatRegisterWidth::Half => emit.pack_half_registers(&values, numeric),
    };
    for (index, value) in (0..access.register_dwords()).zip(registers) {
        write_format_register(ctx, block, vdata, index, value, access);
    }
}

pub(crate) fn emit_static_store(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    target: &StaticFormatAccess,
    registers: &[ValueId],
    predicate: Option<ValueId>,
) {
    let layout = target.format.layout;
    let mut emit = Emit { ctx, block };
    let element = emit.locate_element(target.byte_offset, layout);
    let words = emit.encode_words(target, registers);
    for (word_index, word_value) in (0u32..).zip(words) {
        let mask = layout.word_write_mask(target.access.components, word_index);
        let Some(value) = word_value.filter(|_| mask != 0) else {
            continue;
        };
        let byte_offset = add_byte_stride(emit.ctx, block, element.aligned_offset, word_index * 4);
        if mask == u32::MAX && element.bit_shift.is_none() {
            emit.ctx.ssa.emit_void(
                block,
                IrOp::BufferStore {
                    buffer: target.buffer,
                    byte_offset,
                    value,
                    predicate,
                    coherent: target.coherent,
                },
            );
        } else {
            emit.store_masked_word(
                target,
                byte_offset,
                element.bit_shift,
                mask,
                value,
                predicate,
            );
        }
    }
}
