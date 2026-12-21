// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{
    BinaryOp, BlockId, ComparePredicate, IrInst, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};
use crate::ir_cfg::{is_float_scalar, is_int_scalar, type_bit_width, type_lanes, type_scalar};
use crate::ir_verify::DefSite;
use crate::ir_verify_error::IrVerifyError;
use crate::ir_verify_ops::{
    require_scalar_int, require_type, verify_side_effect_and_resource_types,
};
use crate::stage::ShaderStage;

fn verify_unary_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    op: UnaryOp,
    value: ValueId,
    result_type: IrType,
) -> Result<(), IrVerifyError> {
    require_type(defs, block, inst_index, value, result_type)?;
    let Some(scalar) = type_scalar(result_type) else {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: result_type,
        });
    };
    let ok = match op {
        UnaryOp::Neg | UnaryOp::Abs => is_float_scalar(scalar) || is_int_scalar(scalar),
        UnaryOp::Not => is_int_scalar(scalar) || scalar == ScalarType::Bool,
        UnaryOp::Sqrt
        | UnaryOp::Rsq
        | UnaryOp::Rcp
        | UnaryOp::Exp2
        | UnaryOp::Log2
        | UnaryOp::Sin
        | UnaryOp::Cos
        | UnaryOp::Floor
        | UnaryOp::Ceil
        | UnaryOp::Trunc
        | UnaryOp::Fract
        | UnaryOp::RoundEven
        | UnaryOp::Saturate => is_float_scalar(scalar),
        UnaryOp::BitCount
        | UnaryOp::FindLsb
        | UnaryOp::FindMsb
        | UnaryOp::Clz
        | UnaryOp::BitReverse => is_int_scalar(scalar),
    };
    if !ok {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: result_type,
        });
    }
    Ok(())
}

fn verify_binary_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    result_type: IrType,
) -> Result<(), IrVerifyError> {
    require_type(defs, block, inst_index, lhs, result_type)?;
    require_type(defs, block, inst_index, rhs, result_type)?;
    let Some(scalar) = type_scalar(result_type) else {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: result_type,
        });
    };
    let ok = match op {
        BinaryOp::Add
        | BinaryOp::Sub
        | BinaryOp::Mul
        | BinaryOp::Div
        | BinaryOp::Rem
        | BinaryOp::Min
        | BinaryOp::Max => is_float_scalar(scalar) || is_int_scalar(scalar),
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            is_int_scalar(scalar) || scalar == ScalarType::Bool
        }
        BinaryOp::Shl | BinaryOp::ShrLogical | BinaryOp::ShrArith | BinaryOp::MulHigh => {
            is_int_scalar(scalar)
        }
        BinaryOp::MulLegacy => is_float_scalar(scalar),
    };
    if !ok {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: result_type,
        });
    }
    Ok(())
}

fn verify_compare_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    pred: ComparePredicate,
    lhs: ValueId,
    rhs: ValueId,
    result_type: IrType,
) -> Result<(), IrVerifyError> {
    let Some(lhs_def) = defs.get(&lhs) else {
        return Err(IrVerifyError::UndefinedValue { block, value: lhs });
    };
    require_type(defs, block, inst_index, rhs, lhs_def.ty)?;
    let expected_res = match lhs_def.ty {
        IrType::Scalar(_) => IrType::Scalar(ScalarType::Bool),
        IrType::Vector { lanes, .. } => IrType::Vector {
            lanes,
            scalar: ScalarType::Bool,
        },
        IrType::Void => {
            return Err(IrVerifyError::InvalidScalarKind {
                block,
                inst_index,
                actual: lhs_def.ty,
            });
        }
    };
    if result_type != expected_res {
        return Err(IrVerifyError::TypeMismatch {
            block,
            inst_index,
            expected: expected_res,
            actual: result_type,
        });
    }
    if type_scalar(lhs_def.ty) == Some(ScalarType::Bool)
        && !matches!(
            pred,
            ComparePredicate::Eq
                | ComparePredicate::Ne
                | ComparePredicate::OrderedEq
                | ComparePredicate::OrderedNe
                | ComparePredicate::UnorderedEq
                | ComparePredicate::UnorderedNe
        )
    {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: lhs_def.ty,
        });
    }
    Ok(())
}

fn verify_vector_op_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    match &inst.op {
        IrOp::Construct { elements } => {
            let IrType::Vector { lanes, scalar } = inst.result_type else {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: inst.result_type,
                });
            };
            if elements.len() != usize::from(lanes) {
                return Err(IrVerifyError::InvalidOperandCount {
                    block,
                    inst_index: idx,
                });
            }
            for &elem in elements {
                require_type(defs, block, idx, elem, IrType::Scalar(scalar))?;
            }
            Ok(())
        }
        IrOp::Extract { vector, index } => {
            let Some(def) = defs.get(vector) else {
                return Err(IrVerifyError::UndefinedValue {
                    block,
                    value: *vector,
                });
            };
            let IrType::Vector { lanes, scalar } = def.ty else {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: def.ty,
                });
            };
            if *index >= u32::from(lanes) {
                return Err(IrVerifyError::InvalidExtractIndex {
                    block,
                    inst_index: idx,
                    index: *index,
                    lanes,
                });
            }
            if inst.result_type != IrType::Scalar(scalar) {
                return Err(IrVerifyError::TypeMismatch {
                    block,
                    inst_index: idx,
                    expected: IrType::Scalar(scalar),
                    actual: inst.result_type,
                });
            }
            Ok(())
        }
        IrOp::Insert {
            vector,
            element,
            index,
        } => {
            require_type(defs, block, idx, *vector, inst.result_type)?;
            let IrType::Vector { lanes, scalar } = inst.result_type else {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: inst.result_type,
                });
            };
            if *index >= u32::from(lanes) {
                return Err(IrVerifyError::InvalidExtractIndex {
                    block,
                    inst_index: idx,
                    index: *index,
                    lanes,
                });
            }
            require_type(defs, block, idx, *element, IrType::Scalar(scalar))
        }
        _ => Ok(()),
    }
}

fn verify_select_and_cast_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    match &inst.op {
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            require_type(defs, block, idx, *if_true, inst.result_type)?;
            require_type(defs, block, idx, *if_false, inst.result_type)?;
            let Some(cdef) = defs.get(cond) else {
                return Err(IrVerifyError::UndefinedValue {
                    block,
                    value: *cond,
                });
            };
            let valid_cond = match (cdef.ty, inst.result_type) {
                (IrType::Scalar(ScalarType::Bool), _) => true,
                (
                    IrType::Vector {
                        lanes: cl,
                        scalar: ScalarType::Bool,
                    },
                    IrType::Vector { lanes: rl, .. },
                ) => cl == rl,
                _ => false,
            };
            if !valid_cond {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: cdef.ty,
                });
            }
            Ok(())
        }
        IrOp::Convert { value } => {
            let Some(def) = defs.get(value) else {
                return Err(IrVerifyError::UndefinedValue {
                    block,
                    value: *value,
                });
            };
            if type_scalar(def.ty) == Some(ScalarType::Bool) {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: def.ty,
                });
            }
            if type_scalar(inst.result_type) == Some(ScalarType::Bool) {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: inst.result_type,
                });
            }
            if type_lanes(def.ty) != type_lanes(inst.result_type) {
                return Err(IrVerifyError::TypeMismatch {
                    block,
                    inst_index: idx,
                    expected: inst.result_type,
                    actual: def.ty,
                });
            }
            Ok(())
        }
        IrOp::Bitcast { value } => {
            let Some(def) = defs.get(value) else {
                return Err(IrVerifyError::UndefinedValue {
                    block,
                    value: *value,
                });
            };
            if type_scalar(def.ty) == Some(ScalarType::Bool) {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: def.ty,
                });
            }
            if type_scalar(inst.result_type) == Some(ScalarType::Bool) {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: inst.result_type,
                });
            }
            if type_bit_width(def.ty) != type_bit_width(inst.result_type) {
                return Err(IrVerifyError::TypeMismatch {
                    block,
                    inst_index: idx,
                    expected: inst.result_type,
                    actual: def.ty,
                });
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub(crate) fn verify_inst_types(
    stage: ShaderStage,
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    match &inst.op {
        IrOp::Unary { op, value } => {
            verify_unary_types(defs, block, idx, *op, *value, inst.result_type)
        }
        IrOp::Binary { op, lhs, rhs } => {
            verify_binary_types(defs, block, idx, *op, *lhs, *rhs, inst.result_type)
        }
        IrOp::Fma { a, b, c } => {
            require_type(defs, block, idx, *a, inst.result_type)?;
            require_type(defs, block, idx, *b, inst.result_type)?;
            require_type(defs, block, idx, *c, inst.result_type)?;
            if !type_scalar(inst.result_type).is_some_and(is_float_scalar) {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: inst.result_type,
                });
            }
            Ok(())
        }
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            ..
        } => {
            require_type(defs, block, idx, *value, inst.result_type)?;
            if !type_scalar(inst.result_type).is_some_and(is_int_scalar) {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: inst.result_type,
                });
            }
            require_scalar_int(defs, block, idx, *offset)?;
            require_scalar_int(defs, block, idx, *count)
        }
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            require_type(defs, block, idx, *base, inst.result_type)?;
            require_type(defs, block, idx, *insert, inst.result_type)?;
            if !type_scalar(inst.result_type).is_some_and(is_int_scalar) {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: inst.result_type,
                });
            }
            require_scalar_int(defs, block, idx, *offset)?;
            require_scalar_int(defs, block, idx, *count)
        }
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => verify_compare_types(defs, block, idx, *predicate, *lhs, *rhs, inst.result_type),
        IrOp::Select { .. } | IrOp::Convert { .. } | IrOp::Bitcast { .. } => {
            verify_select_and_cast_types(defs, block, idx, inst)
        }
        IrOp::Construct { .. } | IrOp::Extract { .. } | IrOp::Insert { .. } => {
            verify_vector_op_types(defs, block, idx, inst)
        }
        IrOp::Phi { incoming } => {
            for &(_, val) in incoming {
                require_type(defs, block, idx, val, inst.result_type)?;
            }
            Ok(())
        }
        IrOp::BranchConditional { cond, .. } => {
            require_type(defs, block, idx, *cond, IrType::Scalar(ScalarType::Bool))
        }
        _ => verify_side_effect_and_resource_types(stage, defs, block, idx, inst),
    }
}
