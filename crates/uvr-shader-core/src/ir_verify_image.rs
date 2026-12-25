// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{
    BlockId, ImageDim, ImageOffset, ImageSampleLod, IrInst, IrOp, IrType, SamplerRef, ScalarType,
    ValueId,
};
use crate::ir_cfg::{is_float_scalar, is_int_scalar, type_lanes, type_scalar};
use crate::ir_verify::DefSite;
use crate::ir_verify_error::IrVerifyError;
use crate::ir_verify_ops::{
    check_non_void, require_pred_bool, require_resource_ref, require_scalar_int,
    verify_atomic_operands,
};

fn require_scalar_float(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    val: ValueId,
) -> Result<(), IrVerifyError> {
    let Some(def) = defs.get(&val) else {
        return Err(IrVerifyError::UndefinedValue { block, value: val });
    };
    if !matches!(def.ty, crate::ir::IrType::Scalar(s) if is_float_scalar(s)) {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: def.ty,
        });
    }
    Ok(())
}

fn require_lanes_and_kind(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    val: ValueId,
    expected_lanes: u8,
    expect_float: bool,
) -> Result<(), IrVerifyError> {
    let Some(def) = defs.get(&val) else {
        return Err(IrVerifyError::UndefinedValue { block, value: val });
    };
    let kind_ok = type_scalar(def.ty).is_some_and(if expect_float {
        is_float_scalar
    } else {
        is_int_scalar
    });
    if type_lanes(def.ty) != Some(expected_lanes) || !kind_ok {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: def.ty,
        });
    }
    Ok(())
}

fn require_sampler_ref(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    sampler: SamplerRef,
) -> Result<(), IrVerifyError> {
    if let SamplerRef::Heap { index, .. } = sampler {
        require_scalar_int(defs, block, inst_index, index)?;
    }
    Ok(())
}

fn require_image_atomic_scalar(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    inst_index: usize,
    val: ValueId,
) -> Result<(), IrVerifyError> {
    let Some(def) = defs.get(&val) else {
        return Err(IrVerifyError::UndefinedValue { block, value: val });
    };
    if !matches!(
        def.ty,
        IrType::Scalar(ScalarType::U32 | ScalarType::I32 | ScalarType::U64 | ScalarType::I64)
    ) {
        return Err(IrVerifyError::InvalidScalarKind {
            block,
            inst_index,
            actual: def.ty,
        });
    }
    Ok(())
}

fn verify_image_rw_coords(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    dim: ImageDim,
    coords: ValueId,
    sample: Option<ValueId>,
) -> Result<(), IrVerifyError> {
    require_lanes_and_kind(defs, block, idx, coords, dim.coord_lanes(), false)?;
    if let Some(s) = sample {
        require_scalar_int(defs, block, idx, s)?;
    }
    Ok(())
}

fn verify_image_sample_and_gather(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    match &inst.op {
        IrOp::ImageSample {
            texture,
            sampler,
            dim,
            coords,
            lod,
            dref,
            min_lod,
            ..
        } => {
            require_resource_ref(defs, block, idx, *texture)?;
            require_sampler_ref(defs, block, idx, *sampler)?;
            require_lanes_and_kind(defs, block, idx, *coords, dim.coord_lanes(), true)?;
            match *lod {
                ImageSampleLod::Implicit => {}
                ImageSampleLod::Explicit(v) | ImageSampleLod::Bias(v) => {
                    require_scalar_float(defs, block, idx, v)?;
                }
                ImageSampleLod::Grad { dx, dy } => {
                    require_lanes_and_kind(defs, block, idx, dx, dim.grad_lanes(), true)?;
                    require_lanes_and_kind(defs, block, idx, dy, dim.grad_lanes(), true)?;
                }
            }
            if let Some(d) = *dref {
                require_scalar_float(defs, block, idx, d)?;
            }
            if let Some(min_lod_id) = *min_lod {
                let Some(def) = defs.get(&min_lod_id) else {
                    return Err(IrVerifyError::UndefinedValue {
                        block,
                        value: min_lod_id,
                    });
                };
                let expected = IrType::Scalar(ScalarType::F32);
                if def.ty != expected {
                    return Err(IrVerifyError::TypeMismatch {
                        block,
                        inst_index: idx,
                        expected,
                        actual: def.ty,
                    });
                }
            }
            Ok(())
        }
        IrOp::ImageGather {
            texture,
            sampler,
            dim,
            coords,
            dref,
            offset,
            ..
        } => {
            require_resource_ref(defs, block, idx, *texture)?;
            require_sampler_ref(defs, block, idx, *sampler)?;
            require_lanes_and_kind(defs, block, idx, *coords, dim.coord_lanes(), true)?;
            if let Some(d) = *dref {
                require_scalar_float(defs, block, idx, d)?;
            }
            if let ImageOffset::Dynamic(off) = *offset {
                require_lanes_and_kind(defs, block, idx, off, 2, false)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub(crate) fn verify_image_types(
    defs: &BTreeMap<ValueId, DefSite>,
    block: BlockId,
    idx: usize,
    inst: &IrInst,
) -> Result<(), IrVerifyError> {
    match &inst.op {
        IrOp::ImageSample { .. } | IrOp::ImageGather { .. } => {
            verify_image_sample_and_gather(defs, block, idx, inst)
        }
        IrOp::ImageQuerySize { texture, lod, .. } => {
            require_resource_ref(defs, block, idx, *texture)?;
            require_scalar_int(defs, block, idx, *lod)
        }
        IrOp::ImageQueryLod {
            texture,
            sampler,
            dim,
            coords,
        } => {
            require_resource_ref(defs, block, idx, *texture)?;
            require_sampler_ref(defs, block, idx, *sampler)?;
            require_lanes_and_kind(defs, block, idx, *coords, dim.coord_lanes(), true)
        }
        IrOp::ImageLoad {
            texture,
            dim,
            coords,
            sample,
            lod,
            ..
        } => {
            require_resource_ref(defs, block, idx, *texture)?;
            verify_image_rw_coords(defs, block, idx, *dim, *coords, *sample)?;
            if let Some(lod) = lod {
                if matches!(dim, ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
                    return Err(IrVerifyError::InvalidOperandCount {
                        block,
                        inst_index: idx,
                    });
                }
                require_scalar_int(defs, block, idx, *lod)?;
            }
            Ok(())
        }
        IrOp::ImageStore {
            texture,
            dim,
            coords,
            sample,
            value,
            predicate,
            ..
        } => {
            require_resource_ref(defs, block, idx, *texture)?;
            verify_image_rw_coords(defs, block, idx, *dim, *coords, *sample)?;
            check_non_void(defs, block, idx, *value)?;
            require_pred_bool(defs, block, idx, *predicate)
        }
        IrOp::ImageAtomic {
            texture,
            dim,
            coords,
            sample,
            value,
            predicate,
            ..
        } => {
            require_resource_ref(defs, block, idx, *texture)?;
            verify_image_rw_coords(defs, block, idx, *dim, *coords, *sample)?;
            require_image_atomic_scalar(defs, block, idx, *value)?;
            verify_atomic_operands(defs, block, idx, inst, *value, None, *predicate)
        }
        IrOp::ImageAtomicCompareExchange {
            texture,
            dim,
            coords,
            sample,
            comparator,
            value,
            predicate,
        } => {
            require_resource_ref(defs, block, idx, *texture)?;
            verify_image_rw_coords(defs, block, idx, *dim, *coords, *sample)?;
            require_image_atomic_scalar(defs, block, idx, *value)?;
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
