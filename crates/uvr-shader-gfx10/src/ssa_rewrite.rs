// SPDX-License-Identifier: MIT

use uvr_shader_core::{ImageOffset, ImageSampleLod, IrOp, ValueId};

fn sub_val(val: &mut ValueId, old: ValueId, new: ValueId) {
    if *val == old {
        *val = new;
    }
}

fn sub_opt_val(val: &mut Option<ValueId>, old: ValueId, new: ValueId) {
    if let Some(inner) = val {
        sub_val(inner, old, new);
    }
}

fn replace_uses_in_image_op(op: &mut IrOp, old: ValueId, new: ValueId) {
    match op {
        IrOp::ImageSample {
            coords, lod, dref, ..
        } => {
            sub_val(coords, old, new);
            match lod {
                ImageSampleLod::Implicit => {}
                ImageSampleLod::Explicit(v) | ImageSampleLod::Bias(v) => sub_val(v, old, new),
                ImageSampleLod::Grad { dx, dy } => {
                    sub_val(dx, old, new);
                    sub_val(dy, old, new);
                }
            }
            sub_opt_val(dref, old, new);
        }
        IrOp::ImageGather {
            coords,
            dref,
            offset,
            ..
        } => {
            sub_val(coords, old, new);
            sub_opt_val(dref, old, new);
            if let ImageOffset::Dynamic(off) = offset {
                sub_val(off, old, new);
            }
        }
        IrOp::ImageQuerySize { lod, .. } => sub_val(lod, old, new),
        IrOp::ImageLoad { coords, sample, .. } => {
            sub_val(coords, old, new);
            sub_opt_val(sample, old, new);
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
        } => {
            sub_val(coords, old, new);
            sub_opt_val(sample, old, new);
            sub_val(value, old, new);
            sub_opt_val(predicate, old, new);
        }
        IrOp::ImageAtomicCompareExchange {
            coords,
            sample,
            comparator,
            value,
            predicate,
            ..
        } => {
            sub_val(coords, old, new);
            sub_opt_val(sample, old, new);
            sub_val(comparator, old, new);
            sub_val(value, old, new);
            sub_opt_val(predicate, old, new);
        }
        _ => {}
    }
}

fn replace_uses_in_mem_op(op: &mut IrOp, old: ValueId, new: ValueId) {
    match op {
        IrOp::Demote { predicate } => sub_opt_val(predicate, old, new),
        IrOp::StoreOutput {
            value, predicate, ..
        }
        | IrOp::StoreBuiltIn {
            value, predicate, ..
        } => {
            sub_val(value, old, new);
            sub_opt_val(predicate, old, new);
        }
        IrOp::BufferLoad { byte_offset, .. } | IrOp::SharedLoad { byte_offset } => {
            sub_val(byte_offset, old, new);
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
        } => {
            sub_val(byte_offset, old, new);
            sub_val(value, old, new);
            sub_opt_val(predicate, old, new);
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
            sub_val(byte_offset, old, new);
            sub_val(comparator, old, new);
            sub_val(value, old, new);
            sub_opt_val(predicate, old, new);
        }
        _ => replace_uses_in_image_op(op, old, new),
    }
}

pub fn replace_uses_in_op(op: &mut IrOp, old: ValueId, new: ValueId) {
    match op {
        IrOp::Unary { value, .. } | IrOp::Convert { value } | IrOp::Bitcast { value } => {
            sub_val(value, old, new);
        }
        IrOp::Binary { lhs, rhs, .. } | IrOp::Compare { lhs, rhs, .. } => {
            sub_val(lhs, old, new);
            sub_val(rhs, old, new);
        }
        IrOp::Fma { a, b, c } => {
            sub_val(a, old, new);
            sub_val(b, old, new);
            sub_val(c, old, new);
        }
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            ..
        } => {
            sub_val(value, old, new);
            sub_val(offset, old, new);
            sub_val(count, old, new);
        }
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            sub_val(base, old, new);
            sub_val(insert, old, new);
            sub_val(offset, old, new);
            sub_val(count, old, new);
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            sub_val(cond, old, new);
            sub_val(if_true, old, new);
            sub_val(if_false, old, new);
        }
        IrOp::Construct { elements } => {
            for elem in elements {
                sub_val(elem, old, new);
            }
        }
        IrOp::Extract { vector, .. } => sub_val(vector, old, new),
        IrOp::Insert {
            vector, element, ..
        } => {
            sub_val(vector, old, new);
            sub_val(element, old, new);
        }
        IrOp::Phi { incoming } => {
            for (_, v) in incoming {
                sub_val(v, old, new);
            }
        }
        IrOp::Subgroup { args, .. } => {
            for arg in args {
                sub_val(arg, old, new);
            }
        }
        IrOp::BranchConditional { cond, .. } => sub_val(cond, old, new),
        _ => replace_uses_in_mem_op(op, old, new),
    }
}
