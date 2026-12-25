// SPDX-License-Identifier: MIT

use crate::ir::{ImageOffset, ImageSampleLod, IrOp, ResourceRef, SamplerRef, ValueId};

fn visit_opt(val: Option<ValueId>, visit: &mut impl FnMut(ValueId)) {
    if let Some(id) = val {
        visit(id);
    }
}

fn visit_sampler_ref(sampler: SamplerRef, visit: &mut impl FnMut(ValueId)) {
    if let SamplerRef::Heap { index, .. } = sampler {
        visit(index);
    }
}

fn visit_resource_ref(resource: ResourceRef, visit: &mut impl FnMut(ValueId)) {
    if let ResourceRef::Heap { index, .. } = resource {
        visit(index);
    }
}

fn visit_image_sample(
    sampler: SamplerRef,
    coords: ValueId,
    lod: ImageSampleLod,
    dref: Option<ValueId>,
    min_lod: Option<ValueId>,
    visit: &mut impl FnMut(ValueId),
) {
    visit_sampler_ref(sampler, visit);
    visit(coords);
    match lod {
        ImageSampleLod::Implicit => {}
        ImageSampleLod::Explicit(v) | ImageSampleLod::Bias(v) => visit(v),
        ImageSampleLod::Grad { dx, dy } => {
            visit(dx);
            visit(dy);
        }
    }
    visit_opt(dref, visit);
    visit_opt(min_lod, visit);
}

fn visit_image_gather(
    sampler: SamplerRef,
    coords: ValueId,
    dref: Option<ValueId>,
    offset: ImageOffset,
    visit: &mut impl FnMut(ValueId),
) {
    visit_sampler_ref(sampler, visit);
    visit(coords);
    visit_opt(dref, visit);
    if let ImageOffset::Dynamic(off) = offset {
        visit(off);
    }
}

fn visit_mem_rw(
    addr: ValueId,
    comparator: Option<ValueId>,
    value: ValueId,
    predicate: Option<ValueId>,
    visit: &mut impl FnMut(ValueId),
) {
    visit(addr);
    visit_opt(comparator, visit);
    visit(value);
    visit_opt(predicate, visit);
}

fn visit_image_rw(
    coords: ValueId,
    sample: Option<ValueId>,
    comparator: Option<ValueId>,
    value: ValueId,
    predicate: Option<ValueId>,
    visit: &mut impl FnMut(ValueId),
) {
    visit(coords);
    visit_opt(sample, visit);
    visit_opt(comparator, visit);
    visit(value);
    visit_opt(predicate, visit);
}

fn visit_image_op_uses(op: &IrOp, visit: &mut impl FnMut(ValueId)) {
    match op {
        IrOp::ImageQuerySize { texture, lod, .. } => {
            visit_resource_ref(*texture, visit);
            visit(*lod);
        }
        IrOp::ImageQueryLod {
            texture,
            sampler,
            coords,
            ..
        } => {
            visit_resource_ref(*texture, visit);
            visit_sampler_ref(*sampler, visit);
            visit(*coords);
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
            visit_resource_ref(*texture, visit);
            visit_image_sample(*sampler, *coords, *lod, *dref, *min_lod, visit);
        }
        IrOp::ImageGather {
            texture,
            sampler,
            coords,
            dref,
            offset,
            ..
        } => {
            visit_resource_ref(*texture, visit);
            visit_image_gather(*sampler, *coords, *dref, *offset, visit);
        }
        IrOp::ImageLoad {
            texture,
            coords,
            sample,
            lod,
            ..
        } => {
            visit_resource_ref(*texture, visit);
            visit(*coords);
            visit_opt(*sample, visit);
            visit_opt(*lod, visit);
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
            visit_resource_ref(*texture, visit);
            visit_image_rw(*coords, *sample, None, *value, *predicate, visit);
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
            visit_resource_ref(*texture, visit);
            visit_image_rw(
                *coords,
                *sample,
                Some(*comparator),
                *value,
                *predicate,
                visit,
            );
        }
        _ => {}
    }
}

fn visit_output_op_uses(op: &IrOp, visit: &mut impl FnMut(ValueId)) {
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
            visit(*value);
            visit_opt(*predicate, visit);
        }
        _ => {}
    }
}

fn visit_mem_op_uses(op: &IrOp, visit: &mut impl FnMut(ValueId)) {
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
            visit_resource_ref(*buffer, visit);
            visit(*byte_offset);
        }
        IrOp::BufferStride { buffer, .. }
        | IrOp::BufferByteLength { buffer }
        | IrOp::BufferGuestAddress { buffer } => {
            visit_resource_ref(*buffer, visit);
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
            visit_resource_ref(*buffer, visit);
            visit_mem_rw(*addr, None, *value, *predicate, visit);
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
        } => visit_mem_rw(*addr, None, *value, *predicate, visit),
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
            visit_resource_ref(*buffer, visit);
            visit_mem_rw(*addr, Some(*extra), *value, *predicate, visit);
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
        } => visit_mem_rw(*addr, Some(*comparator), *value, *predicate, visit),
        _ => visit_output_op_uses(op, visit),
    }
}

impl IrOp {
    pub fn visit_uses(&self, visit: &mut impl FnMut(ValueId)) {
        match self {
            Self::Const { .. }
            | Self::LoadRootConstant { .. }
            | Self::LoadInput { .. }
            | Self::LoadBuiltIn(_)
            | Self::IsHelperInvocation
            | Self::Barrier { .. }
            | Self::LoopMerge { .. }
            | Self::Branch { .. }
            | Self::Return
            | Self::Unreachable => {}
            Self::Unary { value, .. }
            | Self::Convert { value }
            | Self::Bitcast { value }
            | Self::Extract { vector: value, .. }
            | Self::BranchConditional { cond: value, .. }
            | Self::GlobalLoad { addr: value, .. }
            | Self::LoadCodeData { byte_offset: value }
            | Self::SharedLoad { byte_offset: value } => visit(*value),
            Self::Demote { predicate } => visit_opt(*predicate, visit),
            Self::Binary { lhs, rhs, .. }
            | Self::Compare { lhs, rhs, .. }
            | Self::Insert {
                vector: lhs,
                element: rhs,
                ..
            }
            | Self::SetMeshOutputs {
                vertex_count: lhs,
                primitive_count: rhs,
            } => {
                visit(*lhs);
                visit(*rhs);
            }
            Self::Fma { a, b, c }
            | Self::Select {
                cond: a,
                if_true: b,
                if_false: c,
            }
            | Self::BitFieldExtract {
                value: a,
                offset: b,
                count: c,
                ..
            } => {
                visit(*a);
                visit(*b);
                visit(*c);
            }
            Self::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            } => {
                visit(*base);
                visit(*insert);
                visit(*offset);
                visit(*count);
            }
            Self::Construct { elements } | Self::Subgroup { args: elements, .. } => {
                for &elem in elements {
                    visit(elem);
                }
            }
            Self::Phi { incoming } => incoming.iter().for_each(|&(_, val)| visit(val)),
            Self::BufferLoad { .. }
            | Self::BufferFormatLoad { .. }
            | Self::BufferFormatStore { .. }
            | Self::BufferMaskedStore { .. }
            | Self::BufferStride { .. }
            | Self::BufferByteLength { .. }
            | Self::BufferGuestAddress { .. }
            | Self::StoreOutput { .. }
            | Self::StoreBuiltIn { .. }
            | Self::StoreMeshPosition { .. }
            | Self::StoreMeshOutput { .. }
            | Self::StoreMeshPrimitive { .. }
            | Self::BufferStore { .. }
            | Self::BufferAtomic { .. }
            | Self::SharedStore { .. }
            | Self::SharedAtomic { .. }
            | Self::GlobalStore { .. }
            | Self::GlobalAtomic { .. }
            | Self::BufferAtomicCompareExchange { .. }
            | Self::SharedAtomicCompareExchange { .. }
            | Self::GlobalAtomicCompareExchange { .. } => visit_mem_op_uses(self, visit),
            Self::ImageSample { .. }
            | Self::ImageGather { .. }
            | Self::ImageQuerySize { .. }
            | Self::ImageQueryLod { .. }
            | Self::ImageLoad { .. }
            | Self::ImageStore { .. }
            | Self::ImageAtomic { .. }
            | Self::ImageAtomicCompareExchange { .. } => visit_image_op_uses(self, visit),
        }
    }
}
