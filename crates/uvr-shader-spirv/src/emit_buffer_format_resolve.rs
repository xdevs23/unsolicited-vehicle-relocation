// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use spirv::Word;
use uvr_shader_core::{EmissionErrorKind, IrType, ShaderError};

use crate::buffer_format_layout_switch::{ResolvedAtMerge, resolve_format};
use crate::emit_ops::Emitter;

#[derive(Debug, Clone, Copy)]
pub struct TypedBufferDescriptor {
    pub(crate) element: Word,
    pub(crate) resolved: Word,
}

#[derive(Debug, Default)]
pub struct TypedDescriptorCache {
    pub(crate) bound: BTreeMap<u32, TypedBufferDescriptor>,
    pub(crate) block_heap: BTreeMap<Word, TypedBufferDescriptor>,
}

impl Emitter<'_> {
    pub(crate) fn resolve_typed_descriptor(
        &mut self,
        element: Word,
    ) -> Result<TypedBufferDescriptor, ShaderError> {
        let format = self.element_format(element)?;
        let ResolvedAtMerge { resolved, merge } = resolve_format(&mut self.fn_builder(), format)?;
        self.current_label = merge;
        Ok(TypedBufferDescriptor { element, resolved })
    }

    pub(crate) fn bound_typed_descriptor(
        &self,
        binding_index: u32,
    ) -> Result<TypedBufferDescriptor, ShaderError> {
        self.typed_descriptors
            .bound
            .get(&binding_index)
            .copied()
            .ok_or_else(|| self.err(EmissionErrorKind::UnsupportedOperation))
    }

    pub(crate) fn heap_typed_descriptor(
        &mut self,
        idx_ty: IrType,
        raw_idx: Word,
    ) -> Result<TypedBufferDescriptor, ShaderError> {
        if let Some(&descriptor) = self.typed_descriptors.block_heap.get(&raw_idx) {
            return Ok(descriptor);
        }
        let element = self.load_resource_heap_element(idx_ty, raw_idx)?;
        let descriptor = self.resolve_typed_descriptor(element)?;
        self.typed_descriptors
            .block_heap
            .extend([(raw_idx, descriptor)]);
        Ok(descriptor)
    }
}
