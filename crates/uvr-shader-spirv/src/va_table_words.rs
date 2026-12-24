// SPDX-License-Identifier: MIT

use rspirv::dr::Builder;
use spirv::{StorageClass, Word};
use uvr_shader_core::{EmissionErrorKind, ScalarType, ShaderError, ShaderStage};

use crate::types::TypeCache;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum VaTableSection {
    GuestSpans,
    HeapSlots,
}

pub(crate) struct VaSearchBuilder<'a> {
    pub(crate) builder: &'a mut Builder,
    pub(crate) types: &'a mut TypeCache,
    pub(crate) stage: ShaderStage,
    pub(crate) table_var: Word,
    pub(crate) section: VaTableSection,
}

impl VaSearchBuilder<'_> {
    pub(crate) const fn err(&self) -> ShaderError {
        ShaderError::EmissionFailed {
            stage: self.stage,
            reason: EmissionErrorKind::BuilderFailed,
        }
    }

    pub(crate) fn begin_block(&mut self, label: Word) -> Result<(), ShaderError> {
        let entered = self
            .builder
            .begin_block(Some(label))
            .map_err(|_| self.err())?;
        debug_assert_eq!(entered, label);
        Ok(())
    }

    pub(crate) fn offset_u32(&mut self, base: Word, offset: u32) -> Result<Word, ShaderError> {
        if offset == 0 {
            return Ok(base);
        }
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let c_off = self.types.const_u32(self.builder, offset);
        self.builder
            .i_add(u32_ty, None, base, c_off)
            .map_err(|_| self.err())
    }

    pub(crate) fn load_u32(&mut self, word_idx: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(self.builder, 0);
        let ptr_ty = self
            .types
            .pointer_ty(self.builder, StorageClass::StorageBuffer, u32_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, self.table_var, [c0, word_idx])
            .map_err(|_| self.err())?;
        self.builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|_| self.err())
    }

    pub(crate) fn load_u64(&mut self, word_idx: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let u64_ty = self.types.scalar_ty(self.builder, ScalarType::U64);
        let c1 = self.types.const_u32(self.builder, 1);
        let c32 = self.types.const_u64(self.builder, 32);
        let lo = self.load_u32(word_idx)?;
        let hi_idx = self
            .builder
            .i_add(u32_ty, None, word_idx, c1)
            .map_err(|_| self.err())?;
        let hi = self.load_u32(hi_idx)?;
        let lo64 = self
            .builder
            .u_convert(u64_ty, None, lo)
            .map_err(|_| self.err())?;
        let hi64 = self
            .builder
            .u_convert(u64_ty, None, hi)
            .map_err(|_| self.err())?;
        let hi_shifted = self
            .builder
            .shift_left_logical(u64_ty, None, hi64, c32)
            .map_err(|_| self.err())?;
        self.builder
            .bitwise_or(u64_ty, None, lo64, hi_shifted)
            .map_err(|_| self.err())
    }

    pub(crate) fn load_clamped_count(
        &mut self,
        header_dword: u32,
        max_entries: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c_count_idx = self.types.const_u32(self.builder, header_dword);
        let raw_count = self.load_u32(c_count_idx)?;
        let use_raw = self
            .builder
            .u_less_than(bool_ty, None, raw_count, max_entries)
            .map_err(|_| self.err())?;
        self.builder
            .select(u32_ty, None, use_raw, raw_count, max_entries)
            .map_err(|_| self.err())
    }
}
