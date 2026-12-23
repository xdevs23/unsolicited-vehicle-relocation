// SPDX-License-Identifier: MIT

use rspirv::dr::Builder;
use spirv::{GlslStd450Op as GLOp, StorageClass, Word};
use uvr_shader_core::{
    CodeDataTable, EmissionErrorKind, IrErrorKind, IrModule, IrOp, IrType, ScalarType, ShaderError,
    ShaderStage, ValueId,
};

use crate::emit_ops::Emitter;
use crate::types::{EmittedValue, TypeCache};

const MAX_COMPOSITE_ELEMENTS: usize = u16::MAX as usize - 3;
const CHUNK_SHIFT: u32 = 10;
const CHUNK_WORDS: usize = 1 << CHUNK_SHIFT;
const CHUNK_MASK: u32 = (1 << CHUNK_SHIFT) - 1;

#[derive(Debug, Clone, Copy)]
pub(crate) struct CodeDataVar {
    var: Word,
    base_byte: u32,
    word_count: u32,
    chunked: bool,
}

fn reads_code_data(module: &IrModule) -> bool {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .any(|inst| matches!(inst.op, IrOp::LoadCodeData { .. }))
}

fn declare_flat_table(
    builder: &mut Builder,
    types: &mut TypeCache,
    table: &CodeDataTable,
    word_count: u32,
) -> CodeDataVar {
    let u32_ty = types.scalar_ty(builder, ScalarType::U32);
    let length = types.const_u32(builder, word_count);
    let array_id = builder.id();
    let array_ty = builder.type_array_id(Some(array_id), u32_ty, length);
    let words: Vec<Word> = table
        .words()
        .iter()
        .map(|&word| types.const_u32(builder, word))
        .collect();
    let initializer = builder.constant_composite(array_ty, words);
    let ptr_ty = types.pointer_ty(builder, StorageClass::Private, array_ty);
    CodeDataVar {
        var: builder.variable(ptr_ty, None, StorageClass::Private, Some(initializer)),
        base_byte: table.base_byte(),
        word_count,
        chunked: false,
    }
}

fn declare_chunked_table(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    table: &CodeDataTable,
    word_count: u32,
) -> Result<CodeDataVar, ShaderError> {
    let row_count = table.words().len().div_ceil(CHUNK_WORDS);
    if row_count > MAX_COMPOSITE_ELEMENTS {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedOperation,
        });
    }
    let row_count_u32 = u32::try_from(row_count).map_err(|_| ShaderError::EmissionFailed {
        stage,
        reason: EmissionErrorKind::UnsupportedOperation,
    })?;
    let chunk_words_u32 = u32::try_from(CHUNK_WORDS).map_err(|_| ShaderError::EmissionFailed {
        stage,
        reason: EmissionErrorKind::UnsupportedOperation,
    })?;
    let u32_ty = types.scalar_ty(builder, ScalarType::U32);
    let zero = types.const_u32(builder, 0);
    let col_len = types.const_u32(builder, chunk_words_u32);
    let row_id = builder.id();
    let row_ty = builder.type_array_id(Some(row_id), u32_ty, col_len);
    let row_len = types.const_u32(builder, row_count_u32);
    let outer_id = builder.id();
    let outer_ty = builder.type_array_id(Some(outer_id), row_ty, row_len);

    let mut rows = Vec::with_capacity(row_count);
    for chunk in table.words().chunks(CHUNK_WORDS) {
        let mut elems = Vec::with_capacity(CHUNK_WORDS);
        for &word in chunk {
            elems.push(types.const_u32(builder, word));
        }
        elems.resize(CHUNK_WORDS, zero);
        rows.push(builder.constant_composite(row_ty, elems));
    }
    let initializer = builder.constant_composite(outer_ty, rows);
    let ptr_ty = types.pointer_ty(builder, StorageClass::Private, outer_ty);
    Ok(CodeDataVar {
        var: builder.variable(ptr_ty, None, StorageClass::Private, Some(initializer)),
        base_byte: table.base_byte(),
        word_count,
        chunked: true,
    })
}

fn declare_table(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    table: &CodeDataTable,
) -> Result<CodeDataVar, ShaderError> {
    let word_count =
        u32::try_from(table.words().len()).map_err(|_| ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedOperation,
        })?;
    if table.words().len() <= MAX_COMPOSITE_ELEMENTS {
        Ok(declare_flat_table(builder, types, table, word_count))
    } else {
        declare_chunked_table(builder, types, stage, table, word_count)
    }
}

pub(crate) fn declare_code_data(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    interface_vars: &mut Vec<Word>,
) -> Result<Option<CodeDataVar>, ShaderError> {
    let Some(table) = module
        .code_data
        .as_ref()
        .filter(|_| reads_code_data(module))
    else {
        return Ok(None);
    };
    let declared = declare_table(builder, types, module.stage, table)?;
    interface_vars.push(declared.var);
    Ok(Some(declared))
}

impl Emitter<'_> {
    fn load_code_data_word(
        &mut self,
        table: CodeDataVar,
        byte_offset: Word,
    ) -> Result<Word, ShaderError> {
        let builder_failed = self.err(EmissionErrorKind::BuilderFailed);
        let failed = |_| builder_failed.clone();
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::Private, u32_ty);
        let zero = self.types.const_u32(&mut self.builder, 0);
        let word_shift = self.types.const_u32(&mut self.builder, 2);
        let base_byte = self.types.const_u32(&mut self.builder, table.base_byte);
        let word_count = self.types.const_u32(&mut self.builder, table.word_count);
        let last_word = self
            .types
            .const_u32(&mut self.builder, table.word_count.saturating_sub(1));

        let relative = self
            .builder
            .i_sub(u32_ty, None, byte_offset, base_byte)
            .map_err(failed)?;
        let word_index = self
            .builder
            .shift_right_logical(u32_ty, None, relative, word_shift)
            .map_err(failed)?;
        let in_table = self
            .builder
            .u_less_than(bool_ty, None, word_index, word_count)
            .map_err(failed)?;
        let clamped = self.glsl_ext_inst(u32_ty, GLOp::UMin, &[word_index, last_word])?;
        let ptr = if table.chunked {
            let row_shift = self.types.const_u32(&mut self.builder, CHUNK_SHIFT);
            let col_mask = self.types.const_u32(&mut self.builder, CHUNK_MASK);
            let row = self
                .builder
                .shift_right_logical(u32_ty, None, clamped, row_shift)
                .map_err(failed)?;
            let col = self
                .builder
                .bitwise_and(u32_ty, None, clamped, col_mask)
                .map_err(failed)?;
            self.builder
                .access_chain(ptr_ty, None, table.var, [row, col])
                .map_err(failed)?
        } else {
            self.builder
                .access_chain(ptr_ty, None, table.var, [clamped])
                .map_err(failed)?
        };
        let word = self
            .builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(failed)?;
        self.builder
            .select(u32_ty, None, in_table, word, zero)
            .map_err(failed)
    }

    pub(crate) fn emit_code_data_load(
        &mut self,
        byte_offset: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(table) = self.resources.code_data else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let (offset_type, offset) = self.lookup(byte_offset)?;
        let word_type = IrType::Scalar(ScalarType::U32);
        if offset_type != word_type || result_type != word_type {
            return Err(ShaderError::InvalidIr {
                block: self.current_block,
                reason: IrErrorKind::TypeMismatch,
            });
        }
        self.emit_lane_1(offset, |this, half| this.load_code_data_word(table, half))
    }
}
