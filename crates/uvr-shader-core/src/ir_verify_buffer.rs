// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{
    BlockId, BufferFormatAccess, CodeDataTable, IrInst, IrOp, IrType, ScalarType, ValueId,
};
use crate::ir_verify::DefSite;
use crate::ir_verify_error::IrVerifyError;
use crate::ir_verify_ops::{
    check_non_void, require_pred_bool, require_resource_ref, require_scalar_int, require_type,
    verify_atomic_operands,
};

fn verify_format_access(
    block: BlockId,
    inst_index: usize,
    access: BufferFormatAccess,
) -> Result<(), IrVerifyError> {
    if (1..=BufferFormatAccess::MAX_COMPONENTS).contains(&access.components) {
        Ok(())
    } else {
        Err(IrVerifyError::InvalidOperandCount { block, inst_index })
    }
}

fn verify_buffer_or_shared_atomics(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    match &inst.op {
        IrOp::BufferAtomic {
            byte_offset,
            value,
            predicate,
            ..
        }
        | IrOp::SharedAtomic {
            byte_offset,
            value,
            predicate,
            ..
        } => {
            require_scalar_int(defs, block, idx, *byte_offset)?;
            verify_atomic_operands(defs, block, idx, inst, *value, None, *predicate)
        }
        IrOp::BufferAtomicCompareExchange {
            byte_offset,
            comparator,
            value,
            predicate,
            ..
        }
        | IrOp::SharedAtomicCompareExchange {
            byte_offset,
            comparator,
            value,
            predicate,
        } => {
            require_scalar_int(defs, block, idx, *byte_offset)?;
            verify_atomic_operands(
                defs,
                block,
                idx,
                inst,
                *value,
                Some(*comparator),
                *predicate,
            )
        }
        _ => Ok(()),
    }
}

pub(crate) fn verify_code_data_load(
    code_data: Option<&CodeDataTable>,
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    let IrOp::LoadCodeData { byte_offset } = inst.op else {
        return Ok(());
    };
    let word_ty = IrType::Scalar(ScalarType::U32);
    if inst.result_type != word_ty {
        return Err(IrVerifyError::TypeMismatch {
            block,
            inst_index: idx,
            expected: word_ty,
            actual: inst.result_type,
        });
    }
    require_type(defs, block, idx, byte_offset, word_ty)?;
    if code_data.is_none() {
        return Err(IrVerifyError::MissingCodeData {
            block,
            inst_index: idx,
        });
    }
    Ok(())
}

pub(crate) fn verify_buffer_or_shared_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    if let IrOp::BufferStride { buffer, .. }
    | IrOp::BufferByteLength { buffer }
    | IrOp::BufferGuestAddress { buffer }
    | IrOp::BufferLoad { buffer, .. }
    | IrOp::BufferFormatLoad { buffer, .. }
    | IrOp::BufferFormatStore { buffer, .. }
    | IrOp::BufferMaskedStore { buffer, .. }
    | IrOp::BufferStore { buffer, .. }
    | IrOp::BufferAtomic { buffer, .. }
    | IrOp::BufferAtomicCompareExchange { buffer, .. } = &inst.op
    {
        require_resource_ref(defs, block, idx, *buffer)?;
    }
    match &inst.op {
        IrOp::BufferByteLength { .. } | IrOp::BufferGuestAddress { .. } => {
            let expected = IrType::Scalar(match inst.op {
                IrOp::BufferGuestAddress { .. } => ScalarType::U64,
                _ => ScalarType::U32,
            });
            if inst.result_type != expected {
                return Err(IrVerifyError::TypeMismatch {
                    block,
                    inst_index: idx,
                    expected,
                    actual: inst.result_type,
                });
            }
            Ok(())
        }
        IrOp::BufferLoad { byte_offset, .. } | IrOp::SharedLoad { byte_offset } => {
            require_scalar_int(defs, block, idx, *byte_offset)
        }
        IrOp::BufferFormatLoad {
            byte_offset,
            access,
            ..
        } => {
            verify_format_access(block, idx, *access)?;
            require_scalar_int(defs, block, idx, *byte_offset)?;
            if inst.result_type != access.value_type() {
                return Err(IrVerifyError::TypeMismatch {
                    block,
                    inst_index: idx,
                    expected: access.value_type(),
                    actual: inst.result_type,
                });
            }
            Ok(())
        }
        IrOp::BufferFormatStore {
            byte_offset,
            access,
            value,
            predicate,
            ..
        } => {
            verify_format_access(block, idx, *access)?;
            require_scalar_int(defs, block, idx, *byte_offset)?;
            require_type(defs, block, idx, *value, access.value_type())?;
            require_pred_bool(defs, block, idx, *predicate)
        }
        IrOp::BufferMaskedStore {
            byte_offset,
            clear_mask,
            value,
            predicate,
            ..
        } => {
            let u32_t = IrType::Scalar(ScalarType::U32);
            require_scalar_int(defs, block, idx, *byte_offset)?;
            require_type(defs, block, idx, *clear_mask, u32_t)?;
            require_type(defs, block, idx, *value, u32_t)?;
            require_pred_bool(defs, block, idx, *predicate)
        }
        IrOp::BufferStore {
            byte_offset,
            value,
            predicate,
            ..
        }
        | IrOp::SharedStore {
            byte_offset,
            value,
            predicate,
        } => {
            require_scalar_int(defs, block, idx, *byte_offset)?;
            check_non_void(defs, block, idx, *value)?;
            require_pred_bool(defs, block, idx, *predicate)
        }
        _ => verify_buffer_or_shared_atomics(defs, block, idx, inst),
    }
}
