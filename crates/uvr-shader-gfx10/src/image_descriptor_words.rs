// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::FxHashMap;
use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, ImageDim, IrBlock, IrInst, IrModule, IrOp, IrType,
    ResourceRef, ScalarType, UnaryOp, ValueId,
};

use crate::dense_val::DenseValSet;
use crate::image_descriptor_demand::DescriptorWordDemand;
use crate::image_descriptor_dims::{DescriptorAccess, DescriptorAccesses};
use crate::image_descriptor_fields::{
    BUFFER_STRIDE_BITS_MASK, BUFFER_STRIDE_MASK, BUFFER_STRIDE_SHIFT, DescriptorFetchShape,
    DescriptorField, DescriptorWord, FieldSource, dim_of_slice_reads,
};
use crate::ir_dce::eliminate_dead_instructions;
use crate::lift::LiftContext;
use crate::lift_bindings::ResourceChoices;
use crate::ssa::RegKey;
use crate::ssa_rewrite::map_uses_in_op;
use crate::texel_reads::ValueUsers;
use crate::texel_walk::ValueDefs;

const QUERY_LANES: u8 = 4;

#[derive(Default)]
pub(crate) struct ImageDescriptorWords {
    word_by_read: BTreeMap<ValueId, (DescriptorWord, DescriptorFetchShape)>,
    cube_bindings: BTreeSet<u32>,
    cube_heap_indices: Vec<ValueId>,
}

impl ImageDescriptorWords {
    pub(crate) fn record_cube_resource(&mut self, resource: &ResourceChoices) {
        match resource {
            ResourceChoices::Bindings(bindings) => {
                self.cube_bindings.extend(bindings.iter().copied());
            }
            ResourceChoices::Heap(index) => self.cube_heap_indices.push(*index),
        }
    }
}

impl LiftContext<'_> {
    pub(crate) fn write_descriptor_words(
        &mut self,
        block: BlockId,
        first_sgpr: u8,
        resource: ResourceRef,
        shape: DescriptorFetchShape,
    ) {
        match shape {
            DescriptorFetchShape::Resource8 => {
                let lod = self.ssa.emit_const(ScalarType::U32, 0);
                for word in DescriptorWord::ALL {
                    let read = self.ssa.emit(
                        block,
                        IrType::Scalar(ScalarType::U32),
                        IrOp::ImageQuerySize {
                            texture: resource,
                            dim: ImageDim::D2,
                            lod,
                        },
                    );
                    self.image_descriptor_words
                        .word_by_read
                        .extend([(read, (word, shape))]);
                    let sgpr = first_sgpr.wrapping_add(word.sgpr_offset());
                    self.ssa.write_reg(RegKey::Sgpr(sgpr), block, read);
                }
            }
            DescriptorFetchShape::BufferOnly => {
                for word in DescriptorWord::BUFFER_WORDS {
                    let read = self.ssa.emit(
                        block,
                        IrType::Scalar(ScalarType::U32),
                        IrOp::BufferByteLength { buffer: resource },
                    );
                    self.image_descriptor_words
                        .word_by_read
                        .extend([(read, (word, shape))]);
                    let sgpr = first_sgpr.wrapping_add(word.sgpr_offset());
                    self.ssa.write_reg(RegKey::Sgpr(sgpr), block, read);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ResolvedKind {
    Image { dim: ImageDim, is_cube: bool },
    Buffer,
}

#[derive(Clone, Copy)]
struct ResolvedWord {
    word: DescriptorWord,
    demanded_bits: u32,
    kind: ResolvedKind,
}

fn resolved_reads(
    module: &IrModule,
    words: &ImageDescriptorWords,
    masked_writes: &DenseValSet,
) -> BTreeMap<ValueId, ResolvedWord> {
    let defs = ValueDefs::of_module(module, masked_writes);
    let users = ValueUsers::of_defs(&defs);
    let live_reads: Vec<(ValueId, DescriptorWord, DescriptorFetchShape)> = words
        .word_by_read
        .iter()
        .filter(|&(&read, _)| defs.inst(read).is_some())
        .map(|(&read, &(word, shape))| (read, word, shape))
        .collect();
    if live_reads.is_empty() {
        return BTreeMap::new();
    }
    let demand = DescriptorWordDemand::of_reads(
        &defs,
        &users,
        live_reads.iter().map(|&(read, word, _)| (read, word)),
    );
    let accesses = DescriptorAccesses::of_module(
        module,
        |value| words.word_by_read.contains_key(&value),
        &words.cube_bindings,
        &words.cube_heap_indices,
    );
    let slice_bits = |texture: ResourceRef| {
        live_reads
            .iter()
            .filter(|&&(read, word, _)| {
                word == DescriptorWord::Four
                    && defs
                        .inst(read)
                        .is_some_and(|inst| queried_resource(&inst.op) == Some(texture))
            })
            .fold(0, |bits, &(read, _, _)| bits | demand.bits_of(read))
    };
    live_reads
        .iter()
        .copied()
        .filter_map(|(read, word, shape)| {
            let resource = queried_resource(&defs.inst(read)?.op)?;
            let demanded_bits = demand.bits_of(read);
            let kind = match shape {
                DescriptorFetchShape::BufferOnly => match accesses.access_of(resource) {
                    Some(DescriptorAccess::Image { dim, is_cube }) => {
                        ResolvedKind::Image { dim, is_cube }
                    }
                    Some(DescriptorAccess::Buffer) | None => ResolvedKind::Buffer,
                },
                DescriptorFetchShape::Resource8 => match accesses.access_of(resource) {
                    Some(DescriptorAccess::Image { dim, is_cube }) => {
                        ResolvedKind::Image { dim, is_cube }
                    }
                    Some(DescriptorAccess::Buffer) => ResolvedKind::Buffer,
                    None => ResolvedKind::Image {
                        dim: dim_of_slice_reads(slice_bits(resource)),
                        is_cube: false,
                    },
                },
            };
            Some((
                read,
                ResolvedWord {
                    word,
                    demanded_bits,
                    kind,
                },
            ))
        })
        .collect()
}

const fn queried_resource(op: &IrOp) -> Option<ResourceRef> {
    match *op {
        IrOp::ImageQuerySize { texture, .. } => Some(texture),
        IrOp::BufferByteLength { buffer } => Some(buffer),
        _ => None,
    }
}

struct WordEmitter {
    out: Vec<IrInst>,
    next_id: u32,
    size_query: Option<(ResourceRef, ValueId)>,
    buffer_stride: Option<(ResourceRef, ValueId)>,
    buffer_byte_len: Option<(ResourceRef, ValueId)>,
}

impl WordEmitter {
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
        buffer: ResourceRef,
    ) -> ValueId {
        match word {
            DescriptorWord::One if demanded_bits & BUFFER_STRIDE_MASK != 0 => {
                let stride = self.buffer_stride_query(buffer);
                let masked = self.with_constant(BinaryOp::BitAnd, stride, BUFFER_STRIDE_BITS_MASK);
                self.with_constant(BinaryOp::Shl, masked, BUFFER_STRIDE_SHIFT)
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
            kind,
        } = resolved;
        match kind {
            ResolvedKind::Buffer => self.buffer_word(word, demanded_bits, resource),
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

    fn replace_reads(
        &mut self,
        block: &mut IrBlock,
        reads: &BTreeMap<ValueId, ResolvedWord>,
        replacements: &mut FxHashMap<ValueId, ValueId>,
    ) {
        self.size_query = None;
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

impl ImageDescriptorWords {
    pub(crate) fn resolve_reads(&self, module: &mut IrModule, masked_writes: &DenseValSet) {
        let reads = resolved_reads(module, self, masked_writes);
        if reads.is_empty() {
            return;
        }
        let next_id = module
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|inst| inst.result)
            .max()
            .map_or(0, |id| id.0.saturating_add(1));
        let mut emitter = WordEmitter {
            out: Vec::new(),
            next_id,
            size_query: None,
            buffer_stride: None,
            buffer_byte_len: None,
        };
        let mut replacements = FxHashMap::default();
        for block in &mut module.blocks {
            emitter.replace_reads(block, &reads, &mut replacements);
        }
        for inst in module
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.instructions)
        {
            map_uses_in_op(&mut inst.op, &mut |used| {
                if let Some(&value) = replacements.get(used) {
                    *used = value;
                }
            });
        }
        eliminate_dead_instructions(module);
    }
}
