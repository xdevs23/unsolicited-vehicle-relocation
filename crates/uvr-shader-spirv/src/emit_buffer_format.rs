// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use rspirv::dr::Builder;
use spirv::Word;
use uvr_shader_core::{
    BUFFER_ELEMENT_STRIDE_BITS, BufferFormatAccess, EmissionErrorKind, IndexUniformity, IrType,
    RESOURCE_HEAP_BINDING, ResourceRef, ScalarType, ShaderError, ShaderStage, ValueId,
};

use crate::emit_buffer_format_decode::emit_format_decode_fn;
use crate::emit_buffer_format_encode::{emit_format_encode_fn, emit_word_write_masks_fn};
use crate::emit_buffer_format_resolve::TypedBufferDescriptor;
use crate::emit_fn_builder::FnBuilder;
use crate::emit_ops::Emitter;
use crate::resolved_buffer_format::ResolvedFormat;
use crate::types::{EmittedValue, TypeCache};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BufferFormatFn {
    Decode(BufferFormatAccess),
    Encode(BufferFormatAccess),
    WordMasks(BufferFormatAccess),
}

pub(crate) fn emit_buffer_format_fns(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    needed: &BTreeSet<BufferFormatFn>,
) -> Result<BTreeMap<BufferFormatFn, Word>, ShaderError> {
    let mut fb = FnBuilder {
        builder,
        types,
        stage,
    };
    needed
        .iter()
        .map(|&helper| {
            let fn_id = match helper {
                BufferFormatFn::Decode(access) => emit_format_decode_fn(&mut fb, access)?,
                BufferFormatFn::Encode(access) => emit_format_encode_fn(&mut fb, access)?,
                BufferFormatFn::WordMasks(access) => emit_word_write_masks_fn(&mut fb, access)?,
            };
            Ok((helper, fn_id))
        })
        .collect()
}

#[derive(Clone, Copy)]
struct HeapBuffer {
    var: Word,
    idx_ty: IrType,
    raw_idx: Word,
    uniformity: IndexUniformity,
}

#[derive(Clone, Copy)]
enum FormatStoreTarget {
    Storage(Word),
    Heap(HeapBuffer),
}

struct FormatStoreLane {
    target: FormatStoreTarget,
    descriptor: TypedBufferDescriptor,
    byte_offset: Word,
    value: Word,
    access: BufferFormatAccess,
}

impl Emitter<'_> {
    pub(crate) const fn fn_builder(&mut self) -> FnBuilder<'_> {
        FnBuilder {
            builder: &mut self.builder,
            types: &mut self.types,
            stage: self.stage,
        }
    }

    fn u32_op(
        &mut self,
        build: impl FnOnce(&mut Builder, Word) -> Result<Word, rspirv::dr::Error>,
    ) -> Result<Word, ShaderError> {
        let ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        build(&mut self.builder, ty).map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn bool_op(
        &mut self,
        build: impl FnOnce(&mut Builder, Word) -> Result<Word, rspirv::dr::Error>,
    ) -> Result<Word, ShaderError> {
        let ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        build(&mut self.builder, ty).map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn element_format(&mut self, element: Word) -> Result<Word, ShaderError> {
        let shift = self
            .types
            .const_u32(&mut self.builder, BUFFER_ELEMENT_STRIDE_BITS);
        self.u32_op(|b, ty| b.shift_right_logical(ty, None, element, shift))
    }

    pub(crate) fn element_stride_or(
        &mut self,
        element: Word,
        fallback_stride: u32,
    ) -> Result<Word, ShaderError> {
        let mask = self
            .types
            .const_u32(&mut self.builder, (1 << BUFFER_ELEMENT_STRIDE_BITS) - 1);
        let zero = self.types.const_u32(&mut self.builder, 0);
        let fallback = self.types.const_u32(&mut self.builder, fallback_stride);
        let stride = self.u32_op(|b, ty| b.bitwise_and(ty, None, element, mask))?;
        let has_stride = self.bool_op(|b, ty| b.i_not_equal(ty, None, stride, zero))?;
        self.u32_op(|b, ty| b.select(ty, None, has_stride, stride, fallback))
    }

    fn call_format_fn(
        &mut self,
        helper: BufferFormatFn,
        result_ty: Word,
        args: &[Word],
    ) -> Result<Word, ShaderError> {
        let Some(&fn_id) = self.buffer_format_fns.get(&helper) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        self.builder
            .function_call(result_ty, None, fn_id, args.iter().copied())
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn word_address(&mut self, byte_offset: Word, word: u32) -> Result<Word, ShaderError> {
        if word == 0 {
            return Ok(byte_offset);
        }
        let delta = self.types.const_u32(&mut self.builder, word * 4);
        self.u32_op(|b, ty| b.i_add(ty, None, byte_offset, delta))
    }

    fn split_u32_lanes(&mut self, value: Word, lanes: u8) -> Result<Vec<Word>, ShaderError> {
        if lanes == 1 {
            return Ok(vec![value]);
        }
        (0..u32::from(lanes))
            .map(|word| self.u32_op(|b, ty| b.composite_extract(ty, None, value, [word])))
            .collect()
    }

    fn decode_format_load(
        &mut self,
        descriptor: TypedBufferDescriptor,
        byte_offset: Word,
        access: BufferFormatAccess,
        mut load_word: impl FnMut(&mut Self, Word) -> Result<Word, ShaderError>,
    ) -> Result<Word, ShaderError> {
        let words_ty = BufferFormatAccess::dwords(access.components).value_type();
        let words = (0..u32::from(access.components))
            .map(|word| {
                let address = self.word_address(byte_offset, word)?;
                load_word(self, address)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let words = match words.as_slice() {
            &[single] => single,
            many => {
                let ty = self.types.ir_type(&mut self.builder, words_ty)?;
                self.builder
                    .composite_construct(ty, None, many.iter().copied())
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            }
        };
        let value_ty = self.types.ir_type(&mut self.builder, access.value_type())?;
        self.call_format_fn(
            BufferFormatFn::Decode(access),
            value_ty,
            &[descriptor.resolved, byte_offset, words],
        )
    }

    fn resource_heap_var(&self) -> Result<Word, ShaderError> {
        self.resources.resource_heap_buffers.ok_or_else(|| {
            self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: RESOURCE_HEAP_BINDING,
            })
        })
    }

    pub(crate) fn emit_buffer_format_load(
        &mut self,
        buffer: ResourceRef,
        byte_offset: ValueId,
        access: BufferFormatAccess,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, offset) = self.lookup(byte_offset)?;
        match buffer {
            ResourceRef::Binding(binding_index) => {
                let Some(&var) = self.resources.read_buffers.get(&binding_index) else {
                    return Err(self.err(EmissionErrorKind::InvalidBindingIndex { binding_index }));
                };
                let descriptor = self.bound_typed_descriptor(binding_index)?;
                self.emit_lane_1(offset, |this, offset| {
                    this.decode_format_load(descriptor, offset, access, |s, address| {
                        s.load_buffer_u32_word(var, address)
                    })
                })
            }
            ResourceRef::Heap { index, uniformity } => {
                let var = self.resource_heap_var()?;
                let (idx_ty, idx) = self.lookup(index)?;
                self.emit_lane_2(idx, offset, |this, raw_idx, offset| {
                    let descriptor = this.heap_typed_descriptor(idx_ty, raw_idx)?;
                    let offset = this.add_resource_heap_offset_shift(idx_ty, raw_idx, offset)?;
                    this.decode_format_load(descriptor, offset, access, |s, address| {
                        s.load_resource_heap_buffer_u32(var, idx_ty, raw_idx, uniformity, address)
                    })
                })
            }
        }
    }

    fn format_store_ptr(
        &mut self,
        target: FormatStoreTarget,
        address: Word,
    ) -> Result<Word, ShaderError> {
        match target {
            FormatStoreTarget::Storage(var) => self.ssbo_u32_ptr(var, address),
            FormatStoreTarget::Heap(heap) => self.resource_heap_buffer_u32_ptr(
                heap.var,
                heap.idx_ty,
                heap.raw_idx,
                heap.uniformity,
                address,
            ),
        }
    }

    fn store_format_word(
        &mut self,
        target: FormatStoreTarget,
        address: Word,
        value: Word,
    ) -> Result<(), ShaderError> {
        let ptr = self.format_store_ptr(target, address)?;
        self.builder
            .store(ptr, value, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn store_masked_format_word(
        &mut self,
        target: FormatStoreTarget,
        address: Word,
        mask: Word,
        placed: Word,
    ) -> Result<(), ShaderError> {
        let zero = self.types.const_u32(&mut self.builder, 0);
        let full = self.types.const_u32(&mut self.builder, u32::MAX);
        let is_full = self.bool_op(|b, ty| b.i_equal(ty, None, mask, full))?;
        let is_nonzero = self.bool_op(|b, ty| b.i_not_equal(ty, None, mask, zero))?;
        let not_full = self.bool_op(|b, ty| b.logical_not(ty, None, is_full))?;
        let is_partial = self.bool_op(|b, ty| b.logical_and(ty, None, is_nonzero, not_full))?;
        self.emit_predicated(Some(is_partial), |this| {
            let ptr = this.format_store_ptr(target, address)?;
            let keep = this.u32_op(|b, ty| b.not(ty, None, mask))?;
            this.emit_masked_cas_store(ptr, keep, placed)
        })?;
        self.emit_predicated(Some(is_full), |this| {
            this.store_format_word(target, address, placed)
        })
    }

    fn raw_byte_limit(&mut self, lane: &FormatStoreLane) -> Result<Word, ShaderError> {
        let raw_bytes = u32::from(lane.access.register_dwords()) * 4;
        let raw_limit = self.types.const_u32(&mut self.builder, raw_bytes);
        let stride = self.element_stride_or(lane.descriptor.element, raw_bytes)?;
        let fits = self.bool_op(|b, ty| b.u_less_than(ty, None, stride, raw_limit))?;
        self.u32_op(|b, ty| b.select(ty, None, fits, stride, raw_limit))
    }

    fn store_format_lane(&mut self, lane: &FormatStoreLane) -> Result<(), ShaderError> {
        let access = lane.access;
        let resolved = lane.descriptor.resolved;
        let words_ty = self.types.ir_type(
            &mut self.builder,
            BufferFormatAccess::dwords(access.components).value_type(),
        )?;
        let encoded = self.call_format_fn(
            BufferFormatFn::Encode(access),
            words_ty,
            &[resolved, lane.value],
        )?;
        let typed_masks =
            self.call_format_fn(BufferFormatFn::WordMasks(access), words_ty, &[resolved])?;
        let ResolvedFormat {
            format,
            sub_dword_byte_mask,
            ..
        } = ResolvedFormat::unpack(&mut self.fn_builder(), resolved, 0)?;
        let words = self.split_u32_lanes(encoded, access.components)?;
        let masks = self.split_u32_lanes(typed_masks, access.components)?;

        let zero = self.types.const_u32(&mut self.builder, 0);
        let three = self.types.const_u32(&mut self.builder, 3);
        let full = self.types.const_u32(&mut self.builder, u32::MAX);
        let is_raw = self.bool_op(|b, ty| b.i_equal(ty, None, format, zero))?;

        let first_mask = self.u32_op(|b, ty| b.select(ty, None, is_raw, full, masks[0]))?;
        let byte =
            self.u32_op(|b, ty| b.bitwise_and(ty, None, lane.byte_offset, sub_dword_byte_mask))?;
        let shift = self.u32_op(|b, ty| b.shift_left_logical(ty, None, byte, three))?;
        let shifted_mask =
            self.u32_op(|b, ty| b.shift_left_logical(ty, None, first_mask, shift))?;
        let masked_first = self.u32_op(|b, ty| b.bitwise_and(ty, None, words[0], first_mask))?;
        let placed_first =
            self.u32_op(|b, ty| b.shift_left_logical(ty, None, masked_first, shift))?;
        self.store_masked_format_word(lane.target, lane.byte_offset, shifted_mask, placed_first)?;

        if access.components == 1 {
            return Ok(());
        }
        let raw_limit = self.raw_byte_limit(lane)?;
        for (word, (value, typed_mask)) in (0u32..).zip(words.into_iter().zip(masks)).skip(1) {
            let end = self.types.const_u32(&mut self.builder, (word + 1) * 4);
            let raw_stored =
                self.bool_op(|b, ty| b.u_greater_than_equal(ty, None, raw_limit, end))?;
            let raw_mask = self.u32_op(|b, ty| b.select(ty, None, raw_stored, full, zero))?;
            let mask = self.u32_op(|b, ty| b.select(ty, None, is_raw, raw_mask, typed_mask))?;
            let placed = self.u32_op(|b, ty| b.bitwise_and(ty, None, value, mask))?;
            let address = self.word_address(lane.byte_offset, word)?;
            self.store_masked_format_word(lane.target, address, mask, placed)?;
        }
        Ok(())
    }

    pub(crate) fn emit_buffer_masked_store(
        &mut self,
        buffer: ResourceRef,
        byte_offset: ValueId,
        clear_mask: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let (_, offset) = self.lookup(byte_offset)?;
        let (_, clear_mask) = self.lookup(clear_mask)?;
        let (_, value) = self.lookup(value)?;
        let predicate = predicate
            .map(|id| self.lookup(id).map(|(_, emitted)| emitted))
            .transpose()?;
        let predicate = self.mask_opt_pred_with_padded_active(predicate)?;
        let mut dual = offset.is_dual()
            || clear_mask.is_dual()
            || value.is_dual()
            || predicate.is_some_and(EmittedValue::is_dual);
        let heap = match buffer {
            ResourceRef::Binding(_) => None,
            ResourceRef::Heap { index, uniformity } => {
                let (idx_ty, idx) = self.lookup(index)?;
                dual |= idx.is_dual();
                Some((self.resource_heap_var()?, idx_ty, idx, uniformity))
            }
        };
        let halves: &[fn(EmittedValue) -> Word] = if dual {
            &[EmittedValue::lo, EmittedValue::hi]
        } else {
            &[EmittedValue::lo]
        };
        for half in halves {
            self.emit_predicated(predicate.map(half), |this| {
                let ptr = match (buffer, heap) {
                    (ResourceRef::Binding(binding_index), _) => {
                        let Some(&var) = this.resources.write_buffers.get(&binding_index) else {
                            return Err(
                                this.err(EmissionErrorKind::InvalidBindingIndex { binding_index })
                            );
                        };
                        this.ssbo_u32_ptr(var, half(offset))?
                    }
                    (ResourceRef::Heap { .. }, Some((var, idx_ty, idx, uniformity))) => {
                        let raw_idx = half(idx);
                        let shifted =
                            this.add_resource_heap_offset_shift(idx_ty, raw_idx, half(offset))?;
                        this.resource_heap_buffer_u32_ptr(
                            var, idx_ty, raw_idx, uniformity, shifted,
                        )?
                    }
                    (ResourceRef::Heap { .. }, None) => {
                        return Err(this.err(EmissionErrorKind::UnsupportedOperation));
                    }
                };
                this.emit_masked_cas_store(ptr, half(clear_mask), half(value))
            })?;
        }
        Ok(())
    }

    pub(crate) fn emit_buffer_format_store(
        &mut self,
        buffer: ResourceRef,
        byte_offset: ValueId,
        access: BufferFormatAccess,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let (_, offset) = self.lookup(byte_offset)?;
        let (_, value) = self.lookup(value)?;
        let predicate = predicate
            .map(|id| self.lookup(id).map(|(_, emitted)| emitted))
            .transpose()?;
        let predicate = self.mask_opt_pred_with_padded_active(predicate)?;
        let mut dual =
            offset.is_dual() || value.is_dual() || predicate.is_some_and(EmittedValue::is_dual);
        let heap = match buffer {
            ResourceRef::Binding(_) => None,
            ResourceRef::Heap { index, uniformity } => {
                let (idx_ty, idx) = self.lookup(index)?;
                dual |= idx.is_dual();
                Some((self.resource_heap_var()?, idx_ty, idx, uniformity))
            }
        };
        let halves: &[fn(EmittedValue) -> Word] = if dual {
            &[EmittedValue::lo, EmittedValue::hi]
        } else {
            &[EmittedValue::lo]
        };
        for half in halves {
            let (target, descriptor, byte_offset) = match (buffer, heap) {
                (ResourceRef::Binding(binding_index), _) => {
                    let Some(&var) = self.resources.write_buffers.get(&binding_index) else {
                        return Err(
                            self.err(EmissionErrorKind::InvalidBindingIndex { binding_index })
                        );
                    };
                    let descriptor = self.bound_typed_descriptor(binding_index)?;
                    (FormatStoreTarget::Storage(var), descriptor, half(offset))
                }
                (ResourceRef::Heap { .. }, Some((var, idx_ty, idx, uniformity))) => {
                    let raw_idx = half(idx);
                    let descriptor = self.heap_typed_descriptor(idx_ty, raw_idx)?;
                    let shifted =
                        self.add_resource_heap_offset_shift(idx_ty, raw_idx, half(offset))?;
                    let heap = HeapBuffer {
                        var,
                        idx_ty,
                        raw_idx,
                        uniformity,
                    };
                    (FormatStoreTarget::Heap(heap), descriptor, shifted)
                }
                (ResourceRef::Heap { .. }, None) => {
                    return Err(self.err(EmissionErrorKind::UnsupportedOperation));
                }
            };
            let lane = FormatStoreLane {
                target,
                descriptor,
                byte_offset,
                value: half(value),
                access,
            };
            self.emit_predicated(predicate.map(half), |this| this.store_format_lane(&lane))?;
        }
        Ok(())
    }
}
