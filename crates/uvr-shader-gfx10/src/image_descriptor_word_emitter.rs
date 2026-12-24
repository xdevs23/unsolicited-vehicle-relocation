// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rustc_hash::FxHashMap;
use uvr_shader_core::{
    BinaryOp, ComparePredicate, ImageDim, IrBlock, IrInst, IrOp, IrType, ResourceRef, ScalarType,
    UnaryOp, ValueId,
};

use crate::image_descriptor_fields::{
    BUFFER_ADDRESS_HIGH_MASK, BUFFER_STRIDE_BITS_MASK, BUFFER_STRIDE_MASK, BUFFER_STRIDE_SHIFT,
    DescriptorField, DescriptorWord, FieldSource,
};

const QUERY_LANES: u8 = 4;

#[derive(Clone, Copy)]
enum AddressHalf {
    Low,
    High,
}

#[derive(Clone, Copy)]
pub(crate) enum ResolvedKind {
    Image { dim: ImageDim, is_cube: bool },
    Buffer,
}

#[derive(Clone, Copy)]
pub(crate) struct ResolvedWord {
    pub(crate) word: DescriptorWord,
    pub(crate) demanded_bits: u32,
    pub(crate) address_bits: u32,
    pub(crate) kind: ResolvedKind,
}

impl ResolvedWord {
    pub(crate) fn is_guest_address(&self) -> bool {
        self.word == DescriptorWord::Zero
            && self.address_bits != 0
            && matches!(self.kind, ResolvedKind::Buffer)
    }
}

#[derive(Default)]
pub(crate) struct WordEmitter {
    out: Vec<IrInst>,
    next_id: u32,
    guest_address: Option<(ResourceRef, ValueId)>,
    size_query: Option<(ResourceRef, ValueId)>,
    buffer_stride: Option<(ResourceRef, ValueId)>,
    buffer_byte_len: Option<(ResourceRef, ValueId)>,
}

impl WordEmitter {
    pub(crate) fn numbered_from(next_id: u32) -> Self {
        Self {
            next_id,
            ..Self::default()
        }
    }

    fn emit(&mut self, result_type: IrType, op: IrOp) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        self.out.push(IrInst {
            result: Some(id),
            result_type,
            op,
        });
        id
    }

    fn emit_u32(&mut self, op: IrOp) -> ValueId {
        self.emit(IrType::Scalar(ScalarType::U32), op)
    }

    fn constant(&mut self, bits: u32) -> ValueId {
        self.emit_u32(IrOp::Const {
            bits: u64::from(bits),
        })
    }

    fn with_constant(&mut self, op: BinaryOp, lhs: ValueId, rhs: u32) -> ValueId {
        let rhs = self.constant(rhs);
        self.emit_u32(IrOp::Binary { op, lhs, rhs })
    }

    fn size_query(&mut self, texture: ResourceRef, dim: ImageDim, lod: ValueId) -> ValueId {
        if let Some((queried, size)) = self.size_query
            && queried == texture
        {
            return size;
        }
        let size = self.emit(
            IrType::Vector {
                lanes: QUERY_LANES,
                scalar: ScalarType::U32,
            },
            IrOp::ImageQuerySize { texture, dim, lod },
        );
        self.size_query = Some((texture, size));
        size
    }

    fn buffer_stride_query(&mut self, buffer: ResourceRef) -> ValueId {
        if let Some((queried, stride)) = self.buffer_stride
            && queried == buffer
        {
            return stride;
        }
        let stride = self.emit_u32(IrOp::BufferStride {
            buffer,
            fallback_stride: 0,
        });
        self.buffer_stride = Some((buffer, stride));
        stride
    }

    fn guest_address_half(&mut self, buffer: ResourceRef, half: AddressHalf) -> ValueId {
        let address = match self.guest_address {
            Some((queried, address)) if queried == buffer => address,
            _ => self.emit(
                IrType::Scalar(ScalarType::U64),
                IrOp::BufferGuestAddress { buffer },
            ),
        };
        self.guest_address = Some((buffer, address));
        let value = match half {
            AddressHalf::Low => address,
            AddressHalf::High => {
                let rhs = self.emit(
                    IrType::Scalar(ScalarType::U64),
                    IrOp::Const {
                        bits: u64::from(u32::BITS),
                    },
                );
                self.emit(
                    IrType::Scalar(ScalarType::U64),
                    IrOp::Binary {
                        op: BinaryOp::ShrLogical,
                        lhs: address,
                        rhs,
                    },
                )
            }
        };
        self.emit_u32(IrOp::Convert { value })
    }

    fn buffer_stride_field(&mut self, buffer: ResourceRef) -> ValueId {
        let stride = self.buffer_stride_query(buffer);
        let masked = self.with_constant(BinaryOp::BitAnd, stride, BUFFER_STRIDE_BITS_MASK);
        self.with_constant(BinaryOp::Shl, masked, BUFFER_STRIDE_SHIFT)
    }

    fn buffer_byte_length_query(&mut self, buffer: ResourceRef) -> ValueId {
        if let Some((queried, len)) = self.buffer_byte_len
            && queried == buffer
        {
            return len;
        }
        let len = self.emit_u32(IrOp::BufferByteLength { buffer });
        self.buffer_byte_len = Some((buffer, len));
        len
    }

    fn field(
        &mut self,
        field: DescriptorField,
        dim: ImageDim,
        is_cube: bool,
        size_of_texture: impl FnOnce(&mut Self) -> ValueId,
    ) -> ValueId {
        let source = field.source(dim, is_cube);
        let query_lane = match source {
            FieldSource::Fixed(value) => return self.constant(value << field.shift()),
            FieldSource::LastIndex { query_lane } | FieldSource::SampleCountLog2 { query_lane } => {
                query_lane
            }
        };
        let vector = size_of_texture(self);
        let count = self.emit_u32(IrOp::Extract {
            vector,
            index: query_lane,
        });
        let count = self.with_constant(BinaryOp::Max, count, 1);
        let value = match source {
            FieldSource::SampleCountLog2 { .. } => self.emit_u32(IrOp::Unary {
                op: UnaryOp::FindLsb,
                value: count,
            }),
            _ => self.with_constant(BinaryOp::Sub, count, 1),
        };
        let value = match field.dropped_low_bits() {
            0 => value,
            dropped => self.with_constant(BinaryOp::ShrLogical, value, dropped),
        };
        match field.shift() {
            0 => value,
            shift => self.with_constant(BinaryOp::Shl, value, shift),
        }
    }

    fn buffer_word(
        &mut self,
        word: DescriptorWord,
        demanded_bits: u32,
        address_bits: u32,
        buffer: ResourceRef,
    ) -> ValueId {
        match word {
            DescriptorWord::Zero => self.guest_address_half(buffer, AddressHalf::Low),
            DescriptorWord::One => {
                let address_high = (address_bits & BUFFER_ADDRESS_HIGH_MASK != 0)
                    .then(|| self.guest_address_half(buffer, AddressHalf::High));
                let stride = (demanded_bits & BUFFER_STRIDE_MASK != 0)
                    .then(|| self.buffer_stride_field(buffer));
                match (address_high, stride) {
                    (Some(lhs), Some(rhs)) => self.emit_u32(IrOp::Binary {
                        op: BinaryOp::BitOr,
                        lhs,
                        rhs,
                    }),
                    (Some(field), None) | (None, Some(field)) => field,
                    (None, None) => self.constant(0),
                }
            }
            DescriptorWord::Two if demanded_bits != 0 => {
                let byte_len = self.buffer_byte_length_query(buffer);
                let stride = self.buffer_stride_query(buffer);
                let safe_stride = self.with_constant(BinaryOp::Max, stride, 1);
                let records = self.emit_u32(IrOp::Binary {
                    op: BinaryOp::Div,
                    lhs: byte_len,
                    rhs: safe_stride,
                });
                let zero = self.constant(0);
                let is_raw = self.emit(
                    IrType::Scalar(ScalarType::Bool),
                    IrOp::Compare {
                        predicate: ComparePredicate::Eq,
                        lhs: stride,
                        rhs: zero,
                    },
                );
                self.emit_u32(IrOp::Select {
                    cond: is_raw,
                    if_true: byte_len,
                    if_false: records,
                })
            }
            _ => self.constant(0),
        }
    }

    fn word(
        &mut self,
        resolved: ResolvedWord,
        resource: ResourceRef,
        lod: Option<ValueId>,
    ) -> ValueId {
        let ResolvedWord {
            word,
            demanded_bits,
            address_bits,
            kind,
        } = resolved;
        if word == DescriptorWord::Zero && !resolved.is_guest_address() {
            return match resource {
                ResourceRef::Binding(binding) => self.constant(binding),
                ResourceRef::Heap { index, .. } => index,
            };
        }
        match kind {
            ResolvedKind::Buffer => self.buffer_word(word, demanded_bits, address_bits, resource),
            ResolvedKind::Image { dim, is_cube } => {
                let lod = lod.unwrap_or_else(|| self.constant(0));
                let fields: Vec<ValueId> = word
                    .fields_within(demanded_bits)
                    .map(|field| {
                        self.field(field, dim, is_cube, |emitter| {
                            emitter.size_query(resource, dim, lod)
                        })
                    })
                    .collect();
                fields
                    .into_iter()
                    .reduce(|lhs, rhs| {
                        self.emit_u32(IrOp::Binary {
                            op: BinaryOp::BitOr,
                            lhs,
                            rhs,
                        })
                    })
                    .unwrap_or_else(|| self.constant(0))
            }
        }
    }

    pub(crate) fn replace_reads(
        &mut self,
        block: &mut IrBlock,
        reads: &BTreeMap<ValueId, ResolvedWord>,
        replacements: &mut FxHashMap<ValueId, ValueId>,
    ) {
        self.size_query = None;
        self.guest_address = None;
        self.buffer_stride = None;
        self.buffer_byte_len = None;
        let original = std::mem::take(&mut block.instructions);
        self.out.reserve(original.len());
        for inst in original {
            if let Some(read) = inst.result
                && let Some(&resolved) = reads.get(&read)
            {
                let (resource, lod) = match inst.op {
                    IrOp::ImageQuerySize { texture, lod, .. } => (texture, Some(lod)),
                    IrOp::BufferByteLength { buffer } => (buffer, None),
                    _ => {
                        self.out.push(inst);
                        continue;
                    }
                };
                let value = self.word(resolved, resource, lod);
                replacements.extend([(read, value)]);
            } else {
                self.out.push(inst);
            }
        }
        block.instructions = std::mem::take(&mut self.out);
    }
}
