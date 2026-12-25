// SPDX-License-Identifier: MIT

use uvr_shader_core::{ImageOffset, ImageSampleLod, IrOp, ResourceRef, SamplerRef, ValueId};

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

fn map_resource_ref(resource: &mut ResourceRef, map: &mut impl FnMut(&mut ValueId)) {
    if let ResourceRef::Heap { index, .. } = resource {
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
        IrOp::ImageQuerySize { texture, lod, .. } => {
            map_resource_ref(texture, map);
            map(lod);
        }
        IrOp::ImageQueryLod {
            texture,
            sampler,
            coords,
            ..
        } => {
            map_resource_ref(texture, map);
            map_sampler_ref(sampler, map);
            map(coords);
        }
        IrOp::ImageSample {
            texture,
            sampler,
            coords,
            lod,
            dref,
            min_lod,
            ..
        } => {
            map_resource_ref(texture, map);
            map_image_sample(sampler, coords, lod, dref, min_lod, map);
        }
        IrOp::ImageGather {
            texture,
            sampler,
            coords,
            dref,
            offset,
            ..
        } => {
            map_resource_ref(texture, map);
            map_image_gather(sampler, coords, dref, offset, map);
        }
        IrOp::ImageLoad {
            texture,
            coords,
            sample,
            lod,
            ..
        } => {
            map_resource_ref(texture, map);
            map(coords);
            map_opt_val(sample, map);
            map_opt_val(lod, map);
        }
        IrOp::ImageStore {
            texture,
            coords,
            sample,
            value,
            predicate,
            ..
        }
        | IrOp::ImageAtomic {
            texture,
            coords,
            sample,
            value,
            predicate,
            ..
        } => {
            map_resource_ref(texture, map);
            map_image_rw(coords, sample, None, value, predicate, map);
        }
        IrOp::ImageAtomicCompareExchange {
            texture,
            coords,
            sample,
            comparator,
            value,
            predicate,
            ..
        } => {
            map_resource_ref(texture, map);
            map_image_rw(coords, sample, Some(comparator), value, predicate, map);
        }
        _ => {}
    }
}

fn map_output_op(op: &mut IrOp, map: &mut impl FnMut(&mut ValueId)) {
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
        _ => map_image_op(op, map),
    }
}

fn map_mem_and_image_op(op: &mut IrOp, map: &mut impl FnMut(&mut ValueId)) {
    match op {
        IrOp::BufferLoad {
            buffer,
            byte_offset,
            ..
        }
        | IrOp::BufferFormatLoad {
            buffer,
            byte_offset,
            ..
        } => {
            map_resource_ref(buffer, map);
            map(byte_offset);
        }
        IrOp::BufferStride { buffer, .. }
        | IrOp::BufferByteLength { buffer }
        | IrOp::BufferGuestAddress { buffer } => {
            map_resource_ref(buffer, map);
        }
        IrOp::BufferStore {
            buffer,
            byte_offset,
            value,
            predicate,
            ..
        }
        | IrOp::BufferFormatStore {
            buffer,
            byte_offset,
            value,
            predicate,
            ..
        }
        | IrOp::BufferAtomic {
            buffer,
            byte_offset,
            value,
            predicate,
            ..
        } => {
            map_resource_ref(buffer, map);
            map_mem_rw(byte_offset, None, value, predicate, map);
        }
        IrOp::SharedStore {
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
            ..
        }
        | IrOp::GlobalAtomic {
            addr: byte_offset,
            value,
            predicate,
            ..
        } => map_mem_rw(byte_offset, None, value, predicate, map),
        IrOp::BufferMaskedStore {
            buffer,
            byte_offset,
            clear_mask: extra,
            value,
            predicate,
            ..
        }
        | IrOp::BufferAtomicCompareExchange {
            buffer,
            byte_offset,
            comparator: extra,
            value,
            predicate,
        } => {
            map_resource_ref(buffer, map);
            map_mem_rw(byte_offset, Some(extra), value, predicate, map);
        }
        IrOp::SharedAtomicCompareExchange {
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
        _ => map_output_op(op, map),
    }
}

pub fn map_uses_in_op(op: &mut IrOp, map: &mut impl FnMut(&mut ValueId)) {
    match op {
        IrOp::Const { .. }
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
        | IrOp::GlobalLoad { addr: value, .. }
        | IrOp::LoadCodeData { byte_offset: value }
        | IrOp::SharedLoad { byte_offset: value } => map(value),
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
        IrOp::Phi { incoming } => incoming.iter_mut().for_each(|(_, v)| map(v)),
        IrOp::BufferLoad { .. }
        | IrOp::BufferFormatLoad { .. }
        | IrOp::BufferFormatStore { .. }
        | IrOp::BufferMaskedStore { .. }
        | IrOp::BufferStride { .. }
        | IrOp::BufferByteLength { .. }
        | IrOp::BufferGuestAddress { .. }
        | IrOp::StoreOutput { .. }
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
        | IrOp::ImageQuerySize { .. }
        | IrOp::ImageQueryLod { .. }
        | IrOp::ImageLoad { .. }
        | IrOp::ImageStore { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. } => map_mem_and_image_op(op, map),
    }
}
