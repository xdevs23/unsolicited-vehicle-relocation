// SPDX-License-Identifier: MIT

use uvr_shader_core::{ImageOffset, ImageSampleLod, IrOp, SamplerRef, ValueId};

fn map_opt_val(val: &mut Option<ValueId>, map: &mut impl FnMut(&mut ValueId)) {
    if let Some(inner) = val {
        map(inner);
    }
}

fn map_sampler_ref(sampler: &mut SamplerRef, map: &mut impl FnMut(&mut ValueId)) {
    if let SamplerRef::Heap { index, .. } = sampler {
        map(index);
    }
}

fn map_image_sample(
    sampler: &mut SamplerRef,
    coords: &mut ValueId,
    lod: &mut ImageSampleLod,
    dref: &mut Option<ValueId>,
    min_lod: &mut Option<ValueId>,
    map: &mut impl FnMut(&mut ValueId),
) {
    map_sampler_ref(sampler, map);
    map(coords);
    match lod {
        ImageSampleLod::Implicit => {}
        ImageSampleLod::Explicit(v) | ImageSampleLod::Bias(v) => map(v),
        ImageSampleLod::Grad { dx, dy } => {
            map(dx);
            map(dy);
        }
    }
    map_opt_val(dref, map);
    map_opt_val(min_lod, map);
}

fn map_image_gather(
    sampler: &mut SamplerRef,
    coords: &mut ValueId,
    dref: &mut Option<ValueId>,
    offset: &mut ImageOffset,
    map: &mut impl FnMut(&mut ValueId),
) {
    map_sampler_ref(sampler, map);
    map(coords);
    map_opt_val(dref, map);
    if let ImageOffset::Dynamic(off) = offset {
        map(off);
    }
}

fn map_image_rw(
    coords: &mut ValueId,
    sample: &mut Option<ValueId>,
    comparator: Option<&mut ValueId>,
    value: &mut ValueId,
    predicate: &mut Option<ValueId>,
    map: &mut impl FnMut(&mut ValueId),
) {
    map(coords);
    map_opt_val(sample, map);
    if let Some(cmp) = comparator {
        map(cmp);
    }
    map(value);
    map_opt_val(predicate, map);
}

fn map_mem_rw(
    byte_offset: &mut ValueId,
    comparator: Option<&mut ValueId>,
    value: &mut ValueId,
    predicate: &mut Option<ValueId>,
    map: &mut impl FnMut(&mut ValueId),
) {
    map(byte_offset);
    if let Some(cmp) = comparator {
        map(cmp);
    }
    map(value);
    map_opt_val(predicate, map);
}

fn map_image_op(op: &mut IrOp, map: &mut impl FnMut(&mut ValueId)) {
    match op {
        IrOp::ImageQueryLod {
            sampler, coords, ..
        } => {
            map_sampler_ref(sampler, map);
            map(coords);
        }
        IrOp::ImageSample {
            sampler,
            coords,
            lod,
            dref,
            min_lod,
            ..
        } => map_image_sample(sampler, coords, lod, dref, min_lod, map),
        IrOp::ImageGather {
            sampler,
            coords,
            dref,
            offset,
            ..
        } => map_image_gather(sampler, coords, dref, offset, map),
        IrOp::ImageLoad { coords, sample, .. } => {
            map(coords);
            map_opt_val(sample, map);
        }
        IrOp::ImageStore {
            coords,
            sample,
            value,
            predicate,
            ..
        }
        | IrOp::ImageAtomic {
            coords,
            sample,
            value,
            predicate,
            ..
        } => map_image_rw(coords, sample, None, value, predicate, map),
        IrOp::ImageAtomicCompareExchange {
            coords,
            sample,
            comparator,
            value,
            predicate,
            ..
        } => map_image_rw(coords, sample, Some(comparator), value, predicate, map),
        _ => {}
    }
}

fn map_mem_and_image_op(op: &mut IrOp, map: &mut impl FnMut(&mut ValueId)) {
    match op {
        IrOp::StoreOutput {
            value, predicate, ..
        }
        | IrOp::StoreBuiltIn {
            value, predicate, ..
        }
        | IrOp::StoreMeshPosition { value, predicate }
        | IrOp::StoreMeshOutput {
            value, predicate, ..
        }
        | IrOp::StoreMeshPrimitive {
            packed_indices: value,
            predicate,
        } => {
            map(value);
            map_opt_val(predicate, map);
        }
        IrOp::BufferStore {
            byte_offset,
            value,
            predicate,
            ..
        }
        | IrOp::BufferAtomic {
            byte_offset,
            value,
            predicate,
            ..
        }
        | IrOp::SharedStore {
            byte_offset,
            value,
            predicate,
        }
        | IrOp::SharedAtomic {
            byte_offset,
            value,
            predicate,
            ..
        }
        | IrOp::GlobalStore {
            addr: byte_offset,
            value,
            predicate,
        }
        | IrOp::GlobalAtomic {
            addr: byte_offset,
            value,
            predicate,
            ..
        } => map_mem_rw(byte_offset, None, value, predicate, map),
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
        }
        | IrOp::GlobalAtomicCompareExchange {
            addr: byte_offset,
            expected: comparator,
            desired: value,
            predicate,
        } => map_mem_rw(byte_offset, Some(comparator), value, predicate, map),
        _ => map_image_op(op, map),
    }
}

pub fn map_uses_in_op(op: &mut IrOp, map: &mut impl FnMut(&mut ValueId)) {
    match op {
        IrOp::Const { .. }
        | IrOp::BufferStride { .. }
        | IrOp::LoadRootConstant { .. }
        | IrOp::LoadInput { .. }
        | IrOp::LoadBuiltIn { .. }
        | IrOp::IsHelperInvocation
        | IrOp::Barrier { .. }
        | IrOp::LoopMerge { .. }
        | IrOp::Branch { .. }
        | IrOp::Return
        | IrOp::Unreachable => {}
        IrOp::Unary { value, .. }
        | IrOp::Convert { value }
        | IrOp::Bitcast { value }
        | IrOp::Extract { vector: value, .. }
        | IrOp::BranchConditional { cond: value, .. }
        | IrOp::BufferLoad {
            byte_offset: value, ..
        }
        | IrOp::GlobalLoad { addr: value }
        | IrOp::SharedLoad { byte_offset: value }
        | IrOp::ImageQuerySize { lod: value, .. } => map(value),
        IrOp::Demote { predicate } => map_opt_val(predicate, map),
        IrOp::Binary { lhs, rhs, .. }
        | IrOp::Compare { lhs, rhs, .. }
        | IrOp::Insert {
            vector: lhs,
            element: rhs,
            ..
        }
        | IrOp::SetMeshOutputs {
            vertex_count: lhs,
            primitive_count: rhs,
        } => {
            map(lhs);
            map(rhs);
        }
        IrOp::Fma { a, b, c }
        | IrOp::Select {
            cond: a,
            if_true: b,
            if_false: c,
        }
        | IrOp::BitFieldExtract {
            value: a,
            offset: b,
            count: c,
            ..
        } => {
            map(a);
            map(b);
            map(c);
        }
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            map(base);
            map(insert);
            map(offset);
            map(count);
        }
        IrOp::Construct { elements } | IrOp::Subgroup { args: elements, .. } => {
            for elem in elements {
                map(elem);
            }
        }
        IrOp::Phi { incoming } => {
            for (_, v) in incoming {
                map(v);
            }
        }
        IrOp::StoreOutput { .. }
        | IrOp::StoreBuiltIn { .. }
        | IrOp::StoreMeshPosition { .. }
        | IrOp::StoreMeshOutput { .. }
        | IrOp::StoreMeshPrimitive { .. }
        | IrOp::BufferStore { .. }
        | IrOp::BufferAtomic { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::SharedStore { .. }
        | IrOp::SharedAtomic { .. }
        | IrOp::BufferAtomicCompareExchange { .. }
        | IrOp::GlobalAtomicCompareExchange { .. }
        | IrOp::SharedAtomicCompareExchange { .. }
        | IrOp::ImageSample { .. }
        | IrOp::ImageGather { .. }
        | IrOp::ImageQueryLod { .. }
        | IrOp::ImageLoad { .. }
        | IrOp::ImageStore { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. } => map_mem_and_image_op(op, map),
    }
}
