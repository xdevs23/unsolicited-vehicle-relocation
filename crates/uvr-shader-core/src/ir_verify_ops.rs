// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{BlockId, IrInst, IrOp, IrType, ResourceRef, ScalarType, SubgroupOp, ValueId};
use crate::ir_cfg::is_int_scalar;
use crate::ir_verify::DefSite;
use crate::ir_verify_error::IrVerifyError;
use crate::ir_verify_image::verify_image_types;
use crate::stage::ShaderStage;

pub(crate) fn require_type(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    val: ValueId,
    expected: IrType,
) -> Result<(), IrVerifyError> {
    let Some(def) = defs.get(&val) else {
        return Err(IrVerifyError::UndefinedValue { block, value: val });
    };
    if def.ty != expected {
        return Err(IrVerifyError::TypeMismatch {
            block,
            inst_index,
            expected,
            actual: def.ty,
        });
    }
    Ok(())
}

pub(crate) fn require_pred_bool(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    pred: Option<ValueId>,
) -> Result<(), IrVerifyError> {
    if let Some(p) = pred {
        require_type(defs, block, inst_index, p, IrType::Scalar(ScalarType::Bool))?;
    }
    Ok(())
}

pub(crate) fn require_resource_ref(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    resource: ResourceRef,
) -> Result<(), IrVerifyError> {
    if let ResourceRef::Heap { index, .. } = resource {
        let Some(def) = defs.get(&index) else {
            return Err(IrVerifyError::UndefinedValue {
                block,
                value: index,
            });
        };
        if !matches!(def.ty, IrType::Scalar(ScalarType::U32 | ScalarType::I32)) {
            return Err(IrVerifyError::InvalidScalarKind {
                block,
                inst_index,
                actual: def.ty,
            });
        }
    }
    Ok(())
}

pub(crate) fn require_scalar_int(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    val: ValueId,
) -> Result<(), IrVerifyError> {
    let Some(def) = defs.get(&val) else {
        return Err(IrVerifyError::UndefinedValue { block, value: val });
    };
    if !matches!(def.ty, IrType::Scalar(s) if is_int_scalar(s)) {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: def.ty,
        });
    }
    Ok(())
}

pub(crate) fn check_non_void(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    val: ValueId,
) -> Result<(), IrVerifyError> {
    let Some(def) = defs.get(&val) else {
        return Err(IrVerifyError::UndefinedValue { block, value: val });
    };
    if def.ty == IrType::Void {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: def.ty,
        });
    }
    Ok(())
}

fn require_non_void(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    val: ValueId,
) -> Result<IrType, IrVerifyError> {
    check_non_void(defs, block, inst_index, val)?;
    defs.get(&val)
        .map(|d| d.ty)
        .ok_or(IrVerifyError::UndefinedValue { block, value: val })
}

pub(crate) fn verify_atomic_operands(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
    value: ValueId,
    comparator: Option<ValueId>,
    predicate: Option<ValueId>,
) -> Result<(), IrVerifyError> {
    let val_ty = require_non_void(defs, block, idx, value)?;
    if let Some(cmp) = comparator {
        require_type(defs, block, idx, cmp, val_ty)?;
    }
    if inst.result.is_some() && inst.result_type != val_ty {
        return Err(IrVerifyError::TypeMismatch {
            block,
            inst_index: idx,
            expected: val_ty,
            actual: inst.result_type,
        });
    }
    require_pred_bool(defs, block, idx, predicate)
}

fn verify_subgroup_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    op: SubgroupOp,
    args: &[ValueId],
    result_type: IrType,
) -> Result<(), IrVerifyError> {
    match op {
        SubgroupOp::LaneId => {
            if !args.is_empty() {
                return Err(IrVerifyError::InvalidOperandCount {
                    block,
                    inst_index: idx,
                });
            }
            if !matches!(result_type, IrType::Scalar(s) if is_int_scalar(s)) {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: result_type,
                });
            }
            Ok(())
        }
        SubgroupOp::Ballot => {
            if args.len() != 1 {
                return Err(IrVerifyError::InvalidOperandCount {
                    block,
                    inst_index: idx,
                });
            }
            require_type(defs, block, idx, args[0], IrType::Scalar(ScalarType::Bool))?;
            let valid_res = matches!(
                result_type,
                IrType::Scalar(s) | IrType::Vector { lanes: 2, scalar: s } if is_int_scalar(s)
            );
            if !valid_res {
                return Err(IrVerifyError::InvalidScalarKind {
                    block,
                    inst_index: idx,
                    actual: result_type,
                });
            }
            Ok(())
        }
        SubgroupOp::Any | SubgroupOp::All => {
            if args.len() != 1 {
                return Err(IrVerifyError::InvalidOperandCount {
                    block,
                    inst_index: idx,
                });
            }
            require_type(defs, block, idx, args[0], IrType::Scalar(ScalarType::Bool))?;
            if result_type != IrType::Scalar(ScalarType::Bool) {
                return Err(IrVerifyError::TypeMismatch {
                    block,
                    inst_index: idx,
                    expected: IrType::Scalar(ScalarType::Bool),
                    actual: result_type,
                });
            }
            Ok(())
        }
        SubgroupOp::Broadcast
        | SubgroupOp::Shuffle
        | SubgroupOp::IntraHalfShuffle
        | SubgroupOp::QuadBroadcast => {
            if args.len() != 2 {
                return Err(IrVerifyError::InvalidOperandCount {
                    block,
                    inst_index: idx,
                });
            }
            require_type(defs, block, idx, args[0], result_type)?;
            require_scalar_int(defs, block, idx, args[1])
        }
        SubgroupOp::BroadcastFirst => {
            if args.is_empty() || args.len() > 2 {
                return Err(IrVerifyError::InvalidOperandCount {
                    block,
                    inst_index: idx,
                });
            }
            require_type(defs, block, idx, args[0], result_type)?;
            if let Some(&pred) = args.get(1) {
                require_type(defs, block, idx, pred, IrType::Scalar(ScalarType::Bool))?;
            }
            Ok(())
        }
        SubgroupOp::QuadSwapX | SubgroupOp::QuadSwapY | SubgroupOp::QuadSwapDiagonal => {
            if args.len() != 1 {
                return Err(IrVerifyError::InvalidOperandCount {
                    block,
                    inst_index: idx,
                });
            }
            require_type(defs, block, idx, args[0], result_type)
        }
    }
}

fn verify_stage_and_mesh_types(
    stage: ShaderStage,
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    match &inst.op {
        IrOp::StoreOutput {
            value, predicate, ..
        }
        | IrOp::StoreBuiltIn {
            value, predicate, ..
        } => {
            check_non_void(defs, block, idx, *value)?;
            require_pred_bool(defs, block, idx, *predicate)
        }
        IrOp::SetMeshOutputs {
            vertex_count,
            primitive_count,
        } => {
            if stage != ShaderStage::Mesh {
                return Err(IrVerifyError::InvalidStageOp {
                    block,
                    inst_index: idx,
                    stage,
                });
            }
            require_scalar_int(defs, block, idx, *vertex_count)?;
            require_scalar_int(defs, block, idx, *primitive_count)
        }
        IrOp::StoreMeshPosition { value, predicate }
        | IrOp::StoreMeshOutput {
            value, predicate, ..
        }
        | IrOp::StoreMeshPrimitive {
            packed_indices: value,
            predicate,
        } => {
            if stage != ShaderStage::Mesh {
                return Err(IrVerifyError::InvalidStageOp {
                    block,
                    inst_index: idx,
                    stage,
                });
            }
            check_non_void(defs, block, idx, *value)?;
            require_pred_bool(defs, block, idx, *predicate)
        }
        IrOp::IsHelperInvocation => {
            if stage != ShaderStage::Fragment {
                return Err(IrVerifyError::InvalidStageOp {
                    block,
                    inst_index: idx,
                    stage,
                });
            }
            if inst.result_type != IrType::Scalar(ScalarType::Bool) {
                return Err(IrVerifyError::TypeMismatch {
                    block,
                    inst_index: idx,
                    expected: IrType::Scalar(ScalarType::Bool),
                    actual: inst.result_type,
                });
            }
            Ok(())
        }
        IrOp::Demote { predicate } => {
            if stage != ShaderStage::Fragment {
                return Err(IrVerifyError::InvalidStageOp {
                    block,
                    inst_index: idx,
                    stage,
                });
            }
            require_pred_bool(defs, block, idx, *predicate)
        }
        _ => Ok(()),
    }
}

fn verify_global_mem_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    let u64_t = IrType::Scalar(ScalarType::U64);
    match &inst.op {
        IrOp::GlobalLoad { addr } => require_type(defs, block, idx, *addr, u64_t),
        IrOp::GlobalStore {
            addr,
            value,
            predicate,
        } => {
            require_type(defs, block, idx, *addr, u64_t)?;
            check_non_void(defs, block, idx, *value)?;
            require_pred_bool(defs, block, idx, *predicate)
        }
        IrOp::GlobalAtomic {
            addr,
            value,
            predicate,
            ..
        } => {
            require_type(defs, block, idx, *addr, u64_t)?;
            verify_atomic_operands(defs, block, idx, inst, *value, None, *predicate)
        }
        IrOp::GlobalAtomicCompareExchange {
            addr,
            expected,
            desired,
            predicate,
        } => {
            require_type(defs, block, idx, *addr, u64_t)?;
            verify_atomic_operands(
                defs,
                block,
                idx,
                inst,
                *desired,
                Some(*expected),
                *predicate,
            )
        }
        _ => Ok(()),
    }
}

fn verify_buffer_or_shared_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    if let IrOp::BufferStride { buffer, .. }
    | IrOp::BufferLoad { buffer, .. }
    | IrOp::BufferStore { buffer, .. }
    | IrOp::BufferAtomic { buffer, .. }
    | IrOp::BufferAtomicCompareExchange { buffer, .. } = &inst.op
    {
        require_resource_ref(defs, block, idx, *buffer)?;
    }
    match &inst.op {
        IrOp::BufferLoad { byte_offset, .. } | IrOp::SharedLoad { byte_offset } => {
            require_scalar_int(defs, block, idx, *byte_offset)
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

pub(crate) fn verify_side_effect_and_resource_types(
    stage: ShaderStage,
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    match &inst.op {
        IrOp::Subgroup { op, args } => {
            verify_subgroup_types(defs, block, idx, *op, args, inst.result_type)
        }
        IrOp::BufferLoad { .. }
        | IrOp::BufferStride { .. }
        | IrOp::SharedLoad { .. }
        | IrOp::BufferStore { .. }
        | IrOp::SharedStore { .. }
        | IrOp::BufferAtomic { .. }
        | IrOp::SharedAtomic { .. }
        | IrOp::BufferAtomicCompareExchange { .. }
        | IrOp::SharedAtomicCompareExchange { .. } => {
            verify_buffer_or_shared_types(defs, block, idx, inst)
        }
        IrOp::GlobalLoad { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::GlobalAtomicCompareExchange { .. } => {
            verify_global_mem_types(defs, block, idx, inst)
        }
        IrOp::ImageSample { .. }
        | IrOp::ImageGather { .. }
        | IrOp::ImageQuerySize { .. }
        | IrOp::ImageQueryLod { .. }
        | IrOp::ImageLoad { .. }
        | IrOp::ImageStore { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. } => verify_image_types(defs, block, idx, inst),
        _ => verify_stage_and_mesh_types(stage, defs, block, idx, inst),
    }
}
