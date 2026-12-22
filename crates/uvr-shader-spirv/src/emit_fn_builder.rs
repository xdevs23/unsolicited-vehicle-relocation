// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use spirv::{FunctionControl, GlslStd450Op as GLOp, SelectionControl, Word};
use uvr_shader_core::{EmissionErrorKind, ScalarType, ShaderError, ShaderStage};

use crate::types::TypeCache;

pub(crate) struct FnBuilder<'a> {
    pub(crate) builder: &'a mut Builder,
    pub(crate) types: &'a mut TypeCache,
    pub(crate) stage: ShaderStage,
}

type BuildResult = Result<Word, rspirv::dr::Error>;

impl FnBuilder<'_> {
    pub(crate) const fn err(&self) -> ShaderError {
        ShaderError::EmissionFailed {
            stage: self.stage,
            reason: EmissionErrorKind::BuilderFailed,
        }
    }

    pub(crate) fn emit(
        &mut self,
        scalar: ScalarType,
        build: impl FnOnce(&mut Builder, Word) -> BuildResult,
    ) -> Result<Word, ShaderError> {
        let ty = self.types.scalar_ty(self.builder, scalar);
        build(self.builder, ty).map_err(|_| self.err())
    }

    pub(crate) fn u32(
        &mut self,
        build: impl FnOnce(&mut Builder, Word) -> BuildResult,
    ) -> Result<Word, ShaderError> {
        self.emit(ScalarType::U32, build)
    }

    pub(crate) fn i32(
        &mut self,
        build: impl FnOnce(&mut Builder, Word) -> BuildResult,
    ) -> Result<Word, ShaderError> {
        self.emit(ScalarType::I32, build)
    }

    pub(crate) fn f32(
        &mut self,
        build: impl FnOnce(&mut Builder, Word) -> BuildResult,
    ) -> Result<Word, ShaderError> {
        self.emit(ScalarType::F32, build)
    }

    pub(crate) fn bool(
        &mut self,
        build: impl FnOnce(&mut Builder, Word) -> BuildResult,
    ) -> Result<Word, ShaderError> {
        self.emit(ScalarType::Bool, build)
    }

    pub(crate) fn glsl(
        &mut self,
        scalar: ScalarType,
        op: GLOp,
        operands: &[Word],
    ) -> Result<Word, ShaderError> {
        let ext = self.types.glsl_ext();
        let operands: Vec<Operand> = operands.iter().copied().map(Operand::IdRef).collect();
        self.emit(scalar, |b, ty| {
            b.ext_inst(ty, None, ext, op as u32, operands)
        })
    }

    pub(crate) fn unpack_half(&mut self, bits: Word) -> Result<Word, ShaderError> {
        let ext = self.types.glsl_ext();
        let pair_ty = self.types.vector_ty(self.builder, 2, ScalarType::F32)?;
        let pair = self
            .builder
            .ext_inst(
                pair_ty,
                None,
                ext,
                GLOp::UnpackHalf2x16 as u32,
                [Operand::IdRef(bits)],
            )
            .map_err(|_| self.err())?;
        self.f32(|b, ty| b.composite_extract(ty, None, pair, [0]))
    }

    pub(crate) fn pack_halves(&mut self, low: Word, high: Word) -> Result<Word, ShaderError> {
        let pair_ty = self.types.vector_ty(self.builder, 2, ScalarType::F32)?;
        let pair = self
            .builder
            .composite_construct(pair_ty, None, [low, high])
            .map_err(|_| self.err())?;
        self.glsl(ScalarType::U32, GLOp::PackHalf2x16, &[pair])
    }

    pub(crate) fn const_u32(&mut self, value: u32) -> Word {
        self.types.const_u32(self.builder, value)
    }

    pub(crate) fn const_f32(&mut self, value: f32) -> Word {
        self.types.const_f32(self.builder, value)
    }

    pub(crate) fn u32_vector_ty(&mut self, lanes: u8) -> Result<Word, ShaderError> {
        if lanes == 1 {
            Ok(self.types.scalar_ty(self.builder, ScalarType::U32))
        } else {
            self.types.vector_ty(self.builder, lanes, ScalarType::U32)
        }
    }

    pub(crate) fn split_u32_vector(
        &mut self,
        value: Word,
        lanes: u8,
    ) -> Result<Vec<Word>, ShaderError> {
        if lanes == 1 {
            return Ok(vec![value]);
        }
        (0..u32::from(lanes))
            .map(|lane| self.u32(|b, ty| b.composite_extract(ty, None, value, [lane])))
            .collect()
    }

    pub(crate) fn join_u32_vector(&mut self, lanes: &[Word]) -> Result<Word, ShaderError> {
        if let &[single] = lanes {
            return Ok(single);
        }
        let count = u8::try_from(lanes.len()).map_err(|_| self.err())?;
        let ty = self.u32_vector_ty(count)?;
        self.builder
            .composite_construct(ty, None, lanes.iter().copied())
            .map_err(|_| self.err())
    }

    pub(crate) fn begin(
        &mut self,
        result_ty: Word,
        param_types: &[Word],
    ) -> Result<(Word, Vec<Word>), ShaderError> {
        let fn_ty = self
            .builder
            .type_function(result_ty, param_types.iter().copied());
        let fn_id = self
            .builder
            .begin_function(result_ty, None, FunctionControl::NONE, fn_ty)
            .map_err(|_| self.err())?;
        let params = param_types
            .iter()
            .map(|&ty| self.builder.function_parameter(ty).map_err(|_| self.err()))
            .collect::<Result<Vec<_>, _>>()?;
        let entry = self.builder.id();
        self.begin_block(entry)?;
        Ok((fn_id, params))
    }

    pub(crate) fn begin_block(&mut self, label: Word) -> Result<(), ShaderError> {
        let entered = self
            .builder
            .begin_block(Some(label))
            .map_err(|_| self.err())?;
        debug_assert_eq!(entered, label);
        Ok(())
    }

    pub(crate) fn finish(&mut self, value: Word) -> Result<(), ShaderError> {
        self.builder.ret_value(value).map_err(|_| self.err())?;
        self.builder.end_function().map_err(|_| self.err())
    }

    pub(crate) fn switch_to_merge(
        &mut self,
        selector: Word,
        cases: &[u32],
    ) -> Result<SwitchBlocks, ShaderError> {
        let merge = self.builder.id();
        let default = self.builder.id();
        let labels: Vec<Word> = cases.iter().map(|_| self.builder.id()).collect();
        self.builder
            .selection_merge(merge, SelectionControl::NONE)
            .map_err(|_| self.err())?;
        let targets: Vec<(Operand, Word)> = cases
            .iter()
            .zip(&labels)
            .map(|(&case, &label)| (Operand::LiteralBit32(case), label))
            .collect();
        self.builder
            .switch(selector, default, targets)
            .map_err(|_| self.err())?;
        Ok(SwitchBlocks {
            merge,
            default,
            labels,
        })
    }

    pub(crate) fn branch(&mut self, target: Word) -> Result<(), ShaderError> {
        self.builder.branch(target).map_err(|_| self.err())
    }

    pub(crate) fn phi(
        &mut self,
        scalar: ScalarType,
        incoming: &[(Word, Word)],
    ) -> Result<Word, ShaderError> {
        if let Some(&(first, _)) = incoming.first()
            && incoming.iter().all(|&(value, _)| value == first)
        {
            return Ok(first);
        }
        self.emit(scalar, |b, ty| b.phi(ty, None, incoming.iter().copied()))
    }
}

pub(crate) struct SwitchBlocks {
    pub(crate) merge: Word,
    pub(crate) default: Word,
    pub(crate) labels: Vec<Word>,
}
