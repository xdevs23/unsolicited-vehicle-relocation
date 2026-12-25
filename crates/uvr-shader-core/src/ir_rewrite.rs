// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{
    BlockId, ImageOffset, ImageSampleLod, IrModule, IrOp, ResourceRef, SamplerRef, ValueId,
};

fn remap_opt(val: &mut Option<ValueId>, map: &mut impl FnMut(ValueId) -> ValueId) {
    if let Some(id) = val {
        *id = map(*id);
    }
}

fn remap_sampler(sampler: &mut SamplerRef, map: &mut impl FnMut(ValueId) -> ValueId) {
    if let SamplerRef::Heap { index, .. } = sampler {
        *index = map(*index);
    }
}

fn remap_resource(resource: &mut ResourceRef, map: &mut impl FnMut(ValueId) -> ValueId) {
    if let ResourceRef::Heap { index, .. } = resource {
        *index = map(*index);
    }
}

fn remap_mem_rw(
    addr: &mut ValueId,
    comparator: Option<&mut ValueId>,
    value: &mut ValueId,
    predicate: &mut Option<ValueId>,
    map: &mut impl FnMut(ValueId) -> ValueId,
) {
    *addr = map(*addr);
    if let Some(cmp) = comparator {
        *cmp = map(*cmp);
    }
    *value = map(*value);
    remap_opt(predicate, map);
}

fn remap_image_op_uses(op: &mut IrOp, map: &mut impl FnMut(ValueId) -> ValueId) {
    match op {
        IrOp::ImageQuerySize { texture, lod, .. } => {
            remap_resource(texture, map);
            *lod = map(*lod);
        }
        IrOp::ImageQueryLod {
            texture,
            sampler,
            coords,
            ..
        } => {
            remap_resource(texture, map);
            remap_sampler(sampler, map);
            *coords = map(*coords);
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
            remap_resource(texture, map);
            remap_sampler(sampler, map);
            *coords = map(*coords);
            match lod {
                ImageSampleLod::Implicit => {}
                ImageSampleLod::Explicit(v) | ImageSampleLod::Bias(v) => *v = map(*v),
                ImageSampleLod::Grad { dx, dy } => {
                    *dx = map(*dx);
                    *dy = map(*dy);
                }
            }
            remap_opt(dref, map);
            remap_opt(min_lod, map);
        }
        IrOp::ImageGather {
            texture,
            sampler,
            coords,
            dref,
            offset,
            ..
        } => {
            remap_resource(texture, map);
            remap_sampler(sampler, map);
            *coords = map(*coords);
            remap_opt(dref, map);
            if let ImageOffset::Dynamic(off) = offset {
                *off = map(*off);
            }
        }
        _ => remap_image_rw_uses(op, map),
    }
}

fn remap_image_rw_uses(op: &mut IrOp, map: &mut impl FnMut(ValueId) -> ValueId) {
    match op {
        IrOp::ImageLoad {
            texture,
            coords,
            sample,
            lod,
            ..
        } => {
            remap_resource(texture, map);
            *coords = map(*coords);
            remap_opt(sample, map);
            remap_opt(lod, map);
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
            remap_resource(texture, map);
            *coords = map(*coords);
            remap_opt(sample, map);
            *value = map(*value);
            remap_opt(predicate, map);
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
            remap_resource(texture, map);
            *coords = map(*coords);
            remap_opt(sample, map);
            *comparator = map(*comparator);
            *value = map(*value);
            remap_opt(predicate, map);
        }
        _ => {}
    }
}

fn remap_output_op_uses(op: &mut IrOp, map: &mut impl FnMut(ValueId) -> ValueId) {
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
            *value = map(*value);
            remap_opt(predicate, map);
        }
        _ => {}
    }
}

fn remap_mem_op_uses(op: &mut IrOp, map: &mut impl FnMut(ValueId) -> ValueId) {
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
            remap_resource(buffer, map);
            *byte_offset = map(*byte_offset);
        }
        IrOp::BufferStride { buffer, .. }
        | IrOp::BufferByteLength { buffer }
        | IrOp::BufferGuestAddress { buffer } => {
            remap_resource(buffer, map);
        }
        IrOp::BufferStore {
            buffer,
            byte_offset: addr,
            value,
            predicate,
            ..
        }
        | IrOp::BufferFormatStore {
            buffer,
            byte_offset: addr,
            value,
            predicate,
            ..
        }
        | IrOp::BufferAtomic {
            buffer,
            byte_offset: addr,
            value,
            predicate,
            ..
        } => {
            remap_resource(buffer, map);
            remap_mem_rw(addr, None, value, predicate, map);
        }
        IrOp::SharedStore {
            byte_offset: addr,
            value,
            predicate,
        }
        | IrOp::SharedAtomic {
            byte_offset: addr,
            value,
            predicate,
            ..
        }
        | IrOp::GlobalStore {
            addr,
            value,
            predicate,
            ..
        }
        | IrOp::GlobalAtomic {
            addr,
            value,
            predicate,
            ..
        } => remap_mem_rw(addr, None, value, predicate, map),
        IrOp::BufferMaskedStore {
            buffer,
            byte_offset: addr,
            clear_mask: extra,
            value,
            predicate,
            ..
        }
        | IrOp::BufferAtomicCompareExchange {
            buffer,
            byte_offset: addr,
            comparator: extra,
            value,
            predicate,
        } => {
            remap_resource(buffer, map);
            remap_mem_rw(addr, Some(extra), value, predicate, map);
        }
        IrOp::SharedAtomicCompareExchange {
            byte_offset: addr,
            comparator,
            value,
            predicate,
        }
        | IrOp::GlobalAtomicCompareExchange {
            addr,
            expected: comparator,
            desired: value,
            predicate,
        } => remap_mem_rw(addr, Some(comparator), value, predicate, map),
        _ => remap_output_op_uses(op, map),
    }
}

pub(crate) fn remap_op_uses(op: &mut IrOp, map: &mut impl FnMut(ValueId) -> ValueId) {
    match op {
        IrOp::Const { .. }
        | IrOp::LoadRootConstant { .. }
        | IrOp::LoadInput { .. }
        | IrOp::LoadBuiltIn(_)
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
        | IrOp::SharedLoad { byte_offset: value } => *value = map(*value),
        IrOp::Demote { predicate } => remap_opt(predicate, map),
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
            *lhs = map(*lhs);
            *rhs = map(*rhs);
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
            *a = map(*a);
            *b = map(*b);
            *c = map(*c);
        }
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            *base = map(*base);
            *insert = map(*insert);
            *offset = map(*offset);
            *count = map(*count);
        }
        IrOp::Construct { elements } | IrOp::Subgroup { args: elements, .. } => {
            for elem in elements {
                *elem = map(*elem);
            }
        }
        IrOp::Phi { incoming } => incoming.iter_mut().for_each(|(_, val)| *val = map(*val)),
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
        | IrOp::SharedStore { .. }
        | IrOp::SharedAtomic { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::BufferAtomicCompareExchange { .. }
        | IrOp::SharedAtomicCompareExchange { .. }
        | IrOp::GlobalAtomicCompareExchange { .. } => remap_mem_op_uses(op, map),
        IrOp::ImageSample { .. }
        | IrOp::ImageGather { .. }
        | IrOp::ImageQuerySize { .. }
        | IrOp::ImageQueryLod { .. }
        | IrOp::ImageLoad { .. }
        | IrOp::ImageStore { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. } => remap_image_op_uses(op, map),
    }
}

pub(crate) fn remap_op_blocks(op: &mut IrOp, map: &mut impl FnMut(BlockId) -> BlockId) {
    match op {
        IrOp::Phi { incoming } => {
            for (pred, _) in incoming {
                *pred = map(*pred);
            }
        }
        IrOp::LoopMerge {
            merge_block,
            continue_block,
        } => {
            *merge_block = map(*merge_block);
            *continue_block = map(*continue_block);
        }
        IrOp::Branch { target } => {
            *target = map(*target);
        }
        IrOp::BranchConditional {
            true_target,
            false_target,
            merge_block,
            ..
        } => {
            *true_target = map(*true_target);
            *false_target = map(*false_target);
            if let Some(merge) = merge_block {
                *merge = map(*merge);
            }
        }
        _ => {}
    }
}

pub(crate) fn resolve_replacement(
    replacements: &BTreeMap<ValueId, ValueId>,
    mut id: ValueId,
) -> ValueId {
    let mut steps = 0;
    while let Some(&next) = replacements.get(&id) {
        if next == id || steps > replacements.len() {
            break;
        }
        id = next;
        steps += 1;
    }
    id
}

pub(crate) fn substitute_values(
    module: &mut IrModule,
    replacements: &BTreeMap<ValueId, ValueId>,
) -> bool {
    if replacements.is_empty() {
        return false;
    }
    let mut changed = false;
    for block in &mut module.blocks {
        for inst in &mut block.instructions {
            remap_op_uses(&mut inst.op, &mut |id| {
                let resolved = resolve_replacement(replacements, id);
                if resolved != id {
                    changed = true;
                }
                resolved
            });
        }
    }
    changed
}
