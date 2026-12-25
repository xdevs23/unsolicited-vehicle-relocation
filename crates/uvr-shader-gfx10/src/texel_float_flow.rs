// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    AtomicOp, BinaryOp, BuiltInKind, InterpolationMode, IrInst, IrOp, ScalarType, SubgroupOp,
    SubgroupReduceOp, ValueId,
};

use crate::dense_val::DenseValSet;
use crate::ir_dce::val_idx;
use crate::texel_numeric::{
    is_float, is_float_bit_add_sub, is_float_sentinel, is_float_special, is_half_float_special,
    is_plausible_float, is_shifted_float_special, is_shifted_half_special,
};
use crate::texel_reads::ValueUsers;
use crate::texel_shared::{CellId, SharedCells};
use crate::texel_walk::{RegisterBits, ValueDefs, moves_lane_value, scalar_of};

pub(crate) struct FloatFlow {
    origin_vals: DenseValSet,
    origin_cells: Vec<bool>,
    used_vals_all: DenseValSet,
    used_cells_all: Vec<bool>,
    used_vals_low: Option<DenseValSet>,
}

const fn is_computed_float_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Unary { .. }
            | IrOp::Binary { .. }
            | IrOp::Fma { .. }
            | IrOp::Convert { .. }
            | IrOp::ImageSample { .. }
            | IrOp::ImageGather { dref: Some(_), .. }
            | IrOp::ImageQueryLod { .. }
    ) || matches!(
        op,
        IrOp::LoadInput { interpolation, .. } if !matches!(interpolation, InterpolationMode::Flat)
    )
}

fn propagates_float_origin(
    defs: &ValueDefs<'_>,
    user: &IrInst,
    next: ValueId,
    val: ValueId,
) -> bool {
    match &user.op {
        IrOp::Bitcast { .. } | IrOp::Extract { .. } | IrOp::Construct { .. } | IrOp::Phi { .. } => {
            true
        }
        IrOp::Select {
            if_true, if_false, ..
        } => *if_true == val || (*if_false == val && !defs.masked_writes.contains(next)),
        IrOp::Convert { value } if *value == val => {
            let src_is_float = defs.scalar(val).is_some_and(is_float);
            let dst_is_float = scalar_of(user.result_type).is_some_and(is_float);
            !src_is_float && !dst_is_float
        }
        IrOp::Binary { op, lhs, rhs }
            if scalar_of(user.result_type).is_some_and(|s| !is_float(s)) =>
        {
            match op {
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Min
                | BinaryOp::Max
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor => *lhs == val || *rhs == val,
                BinaryOp::Shl | BinaryOp::ShrLogical | BinaryOp::ShrArith => *lhs == val,
                _ => false,
            }
        }
        IrOp::Subgroup { op, args } => moves_lane_value(*op) && args.first() == Some(&val),
        IrOp::BitFieldExtract {
            value,
            count,
            signed: false,
            ..
        } => *value == val && defs.constant(*count) == Some(16),
        _ => false,
    }
}

fn uses_value_as_float(
    defs: &ValueDefs<'_>,
    user: &IrInst,
    val: ValueId,
    val_scalar: ScalarType,
    texel: RegisterBits,
) -> bool {
    match user.op {
        IrOp::Unary { .. }
        | IrOp::Binary { .. }
        | IrOp::Fma { .. }
        | IrOp::Compare { .. }
        | IrOp::Subgroup {
            op: SubgroupOp::Reduce(_),
            ..
        } if is_float(val_scalar) => true,
        IrOp::Convert { value } if value == val && is_float(val_scalar) => true,
        IrOp::ImageSample { coords, .. }
        | IrOp::ImageGather { coords, .. }
        | IrOp::ImageQueryLod { coords, .. }
            if coords == val =>
        {
            true
        }
        IrOp::StoreBuiltIn {
            kind: BuiltInKind::FragDepth | BuiltInKind::Position,
            value,
            ..
        }
        | IrOp::StoreMeshPosition { value, .. }
        | IrOp::BufferAtomic {
            op: AtomicOp::FMin | AtomicOp::FMax,
            value,
            ..
        }
        | IrOp::SharedAtomic {
            op: AtomicOp::FMin | AtomicOp::FMax,
            value,
            ..
        }
        | IrOp::GlobalAtomic {
            op: AtomicOp::FMin | AtomicOp::FMax,
            value,
            ..
        }
        | IrOp::ImageAtomic {
            op: AtomicOp::FMin | AtomicOp::FMax,
            value,
            ..
        } if value == val => true,
        IrOp::Binary {
            op: op @ (BinaryOp::Add | BinaryOp::Sub),
            lhs,
            rhs,
        } if !is_float(val_scalar) && is_float_bit_add_sub(defs, op, lhs, rhs) => true,
        IrOp::Compare { lhs, rhs, .. } if !is_float(val_scalar) => {
            let other = if val == lhs { rhs } else { lhs };
            defs.constant(other).is_some_and(|bits| {
                is_float_special(bits)
                    || is_shifted_float_special(bits)
                    || (texel == RegisterBits::Low
                        && (is_half_float_special(bits) || is_shifted_half_special(bits)))
            })
        }
        _ => false,
    }
}

fn visit_float_bit_inputs(
    defs: &ValueDefs<'_>,
    inst: &IrInst,
    res: ValueId,
    visit: &mut impl FnMut(ValueId),
) {
    match &inst.op {
        IrOp::Bitcast { value } => visit(*value),
        IrOp::Extract { vector, .. } => visit(*vector),
        IrOp::Construct { elements } => {
            for &el in elements {
                visit(el);
            }
        }
        IrOp::Phi { incoming } => {
            for &(_, val) in incoming {
                visit(val);
            }
        }
        IrOp::Select {
            if_true, if_false, ..
        } => {
            visit(*if_true);
            if !defs.masked_writes.contains(res) {
                visit(*if_false);
            }
        }
        IrOp::Subgroup { op, args }
            if moves_lane_value(*op)
                || matches!(
                    op,
                    SubgroupOp::Reduce(SubgroupReduceOp::Min | SubgroupReduceOp::Max)
                ) =>
        {
            if let Some(&first) = args.first() {
                visit(first);
            }
        }
        IrOp::Convert { value } => {
            let src_is_float = defs.scalar(*value).is_some_and(is_float);
            let dst_is_float = scalar_of(inst.result_type).is_some_and(is_float);
            if !src_is_float && !dst_is_float {
                visit(*value);
            }
        }
        IrOp::Binary { op, lhs, rhs }
            if scalar_of(inst.result_type).is_some_and(|s| !is_float(s)) =>
        {
            match op {
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Min | BinaryOp::Max => {
                    visit(*lhs);
                    visit(*rhs);
                }
                BinaryOp::ShrArith | BinaryOp::ShrLogical | BinaryOp::Shl => visit(*lhs),
                _ => {}
            }
        }
        IrOp::BitFieldExtract {
            value,
            count,
            signed: false,
            ..
        } if defs.constant(*count) == Some(16) => visit(*value),
        _ => {}
    }
}

fn mark_val(set: &mut DenseValSet, work: &mut Vec<ValueId>, val: ValueId) {
    if !set.contains(val) {
        set.insert(val);
        work.push(val);
    }
}

fn mark_cell(flags: &mut [bool], work: &mut Vec<CellId>, cell: CellId) {
    if !flags[cell.0] {
        flags[cell.0] = true;
        work.push(cell);
    }
}

fn compute_float_origins(
    defs: &ValueDefs<'_>,
    users: &ValueUsers<'_>,
    cells: &SharedCells,
) -> (DenseValSet, Vec<bool>) {
    let mut written_cells: Vec<Vec<CellId>> = vec![Vec::new(); defs.value_count()];
    for (cell_id, cell) in cells.iter() {
        for val in cell.written_values() {
            let Some(slot) = val_idx(val) else {
                continue;
            };
            if slot >= written_cells.len() {
                written_cells.resize_with(slot + 1, Vec::new);
            }
            if written_cells[slot].last() != Some(&cell_id) {
                written_cells[slot].push(cell_id);
            }
        }
    }

    let mut val_set = DenseValSet::with_len(defs.value_count());
    let mut val_work = Vec::new();
    for inst in defs.instructions() {
        let Some(res) = inst.result else {
            continue;
        };
        let is_root = (scalar_of(inst.result_type).is_some_and(is_float)
            && is_computed_float_op(&inst.op))
            || matches!(
                inst.op,
                IrOp::Const { bits } if u32::try_from(bits).is_ok_and(is_float_sentinel)
            );
        if is_root {
            mark_val(&mut val_set, &mut val_work, res);
        }
    }

    let mut cell_flags = vec![false; cells.len()];
    let mut cell_work = Vec::new();
    for (cell_id, cell) in cells.iter() {
        let stores_float_const = cell.written_values().any(|val| {
            defs.constant(val)
                .is_some_and(|bits| is_plausible_float(bits) || is_float_sentinel(bits))
        });
        if cell.has_float_atomic || stores_float_const {
            mark_cell(&mut cell_flags, &mut cell_work, cell_id);
        }
    }

    while !val_work.is_empty() || !cell_work.is_empty() {
        while let Some(val) = val_work.pop() {
            if let Some(slot) = val_idx(val)
                && let Some(targets) = written_cells.get(slot)
            {
                for &cell_id in targets {
                    mark_cell(&mut cell_flags, &mut cell_work, cell_id);
                }
            }
            for &user in users.of_value(val) {
                if let Some(next) = user.result
                    && propagates_float_origin(defs, user, next, val)
                {
                    mark_val(&mut val_set, &mut val_work, next);
                }
            }
        }
        while let Some(cell_id) = cell_work.pop() {
            for &read_res in &cells.cell(cell_id).read_results {
                mark_val(&mut val_set, &mut val_work, read_res);
            }
        }
    }

    (val_set, cell_flags)
}

fn compute_float_uses(
    defs: &ValueDefs<'_>,
    cells: &SharedCells,
    texel: RegisterBits,
) -> (DenseValSet, Vec<bool>) {
    let mut val_set = DenseValSet::with_len(defs.value_count());
    let mut val_work = Vec::new();
    for inst in defs.instructions() {
        inst.op.visit_uses(&mut |val| {
            if let Some(val_scalar) = defs.scalar(val)
                && uses_value_as_float(defs, inst, val, val_scalar, texel)
            {
                mark_val(&mut val_set, &mut val_work, val);
            }
        });
    }

    let mut cell_flags = vec![false; cells.len()];
    let mut cell_work = Vec::new();
    while !val_work.is_empty() || !cell_work.is_empty() {
        while let Some(val) = val_work.pop() {
            let Some(def) = defs.inst(val) else {
                continue;
            };
            if let Some(cell_id) = cells.cell_of_inst(def) {
                mark_cell(&mut cell_flags, &mut cell_work, cell_id);
            }
            visit_float_bit_inputs(defs, def, val, &mut |input| {
                mark_val(&mut val_set, &mut val_work, input);
            });
        }
        while let Some(cell_id) = cell_work.pop() {
            for written in cells.cell(cell_id).written_values() {
                mark_val(&mut val_set, &mut val_work, written);
            }
        }
    }

    (val_set, cell_flags)
}

impl FloatFlow {
    pub(crate) fn compute(
        defs: &ValueDefs<'_>,
        users: &ValueUsers<'_>,
        cells: &SharedCells,
        has_d16_loads: bool,
    ) -> Self {
        let (origin_vals, origin_cells) = compute_float_origins(defs, users, cells);
        let (used_vals_all, used_cells_all) = compute_float_uses(defs, cells, RegisterBits::All);
        let used_vals_low =
            has_d16_loads.then(|| compute_float_uses(defs, cells, RegisterBits::Low).0);
        Self {
            origin_vals,
            origin_cells,
            used_vals_all,
            used_cells_all,
            used_vals_low,
        }
    }

    pub(crate) fn has_float_origin(&self, val: ValueId) -> bool {
        self.origin_vals.contains(val)
    }

    pub(crate) fn feeds_float(&self, val: ValueId, texel: RegisterBits) -> bool {
        if texel == RegisterBits::Low
            && let Some(low) = &self.used_vals_low
        {
            return low.contains(val);
        }
        self.used_vals_all.contains(val)
    }

    pub(crate) fn is_cell_vetoed(&self, cell: CellId) -> bool {
        self.origin_cells[cell.0] || self.used_cells_all[cell.0]
    }
}
