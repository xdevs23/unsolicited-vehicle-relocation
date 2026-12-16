// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{BlockId, IrBlock, IrInst, IrOp, IrType, ScalarType, ValueId, WaveSize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegKey {
    Sgpr(u8),
    Vgpr(u8),
    Ttmp(u8),
    Scc,
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    M0,
    CfgRoute(u32),
}

impl RegKey {
    #[must_use]
    pub const fn canonical_type(self) -> IrType {
        match self {
            Self::Scc => IrType::Scalar(ScalarType::Bool),
            Self::Sgpr(_)
            | Self::Vgpr(_)
            | Self::Ttmp(_)
            | Self::VccLo
            | Self::VccHi
            | Self::ExecLo
            | Self::ExecHi
            | Self::M0
            | Self::CfgRoute(_) => IrType::Scalar(ScalarType::U32),
        }
    }
}

pub struct SsaBuilder {
    pub blocks: Vec<IrBlock>,
    preds: Vec<Vec<BlockId>>,
    current_def: Vec<BTreeMap<RegKey, ValueId>>,
    sealed: Vec<bool>,
    incomplete_phis: Vec<Vec<(RegKey, ValueId)>>,
    value_types: Vec<IrType>,
    wave_size: WaveSize,
    exec_modified: bool,
}

impl SsaBuilder {
    pub fn new(preds: Vec<Vec<BlockId>>, wave_size: WaveSize) -> Self {
        let count = preds.len();
        let blocks = (0..count)
            .map(|idx| IrBlock {
                id: BlockId(u32::try_from(idx).unwrap_or(0)),
                instructions: Vec::new(),
            })
            .collect();
        Self {
            blocks,
            preds,
            current_def: vec![BTreeMap::new(); count],
            sealed: vec![false; count],
            incomplete_phis: vec![Vec::new(); count],
            value_types: Vec::new(),
            wave_size,
            exec_modified: false,
        }
    }

    #[must_use]
    pub const fn wave_size(&self) -> WaveSize {
        self.wave_size
    }

    #[must_use]
    pub const fn lane_mask_scalar(&self) -> ScalarType {
        match self.wave_size {
            WaveSize::Wave32 => ScalarType::U32,
            WaveSize::Wave64 => ScalarType::U64,
        }
    }

    #[must_use]
    pub const fn full_exec_bits(&self) -> u64 {
        match self.wave_size {
            WaveSize::Wave32 => 0xFFFF_FFFF,
            WaveSize::Wave64 => u64::MAX,
        }
    }

    #[must_use]
    pub const fn is_exec_modified(&self) -> bool {
        self.exec_modified
    }

    pub const fn set_exec_modified(&mut self, modified: bool) {
        self.exec_modified = modified;
    }

    #[must_use]
    pub fn value_type(&self, val: ValueId) -> IrType {
        self.value_types
            .get(usize::try_from(val.0).unwrap_or(0))
            .copied()
            .unwrap_or(IrType::Scalar(ScalarType::U32))
    }

    fn alloc_value(&mut self, ty: IrType) -> ValueId {
        let id = ValueId(u32::try_from(self.value_types.len()).unwrap_or(0));
        self.value_types.push(ty);
        id
    }

    pub fn emit(&mut self, block: BlockId, result_type: IrType, op: IrOp) -> ValueId {
        let id = self.alloc_value(result_type);
        let idx = usize::try_from(block.0).unwrap_or(0);
        self.blocks[idx].instructions.push(IrInst {
            result: Some(id),
            result_type,
            op,
        });
        id
    }

    pub fn emit_void(&mut self, block: BlockId, op: IrOp) {
        let idx = usize::try_from(block.0).unwrap_or(0);
        self.blocks[idx].instructions.push(IrInst {
            result: None,
            result_type: IrType::Void,
            op,
        });
    }

    pub fn emit_const(&mut self, block: BlockId, scalar: ScalarType, bits: u64) -> ValueId {
        self.emit(block, IrType::Scalar(scalar), IrOp::Const { bits })
    }

    fn insert_phi_at_top(&mut self, block: BlockId, ty: IrType) -> ValueId {
        let id = self.alloc_value(ty);
        let idx = usize::try_from(block.0).unwrap_or(0);
        let pos = self.blocks[idx]
            .instructions
            .iter()
            .take_while(|inst| matches!(inst.op, IrOp::Phi { .. }))
            .count();
        self.blocks[idx].instructions.insert(
            pos,
            IrInst {
                result: Some(id),
                result_type: ty,
                op: IrOp::Phi {
                    incoming: Vec::new(),
                },
            },
        );
        id
    }

    pub fn write_reg(&mut self, reg: RegKey, block: BlockId, value: ValueId) {
        debug_assert_eq!(self.value_type(value), reg.canonical_type());
        let idx = usize::try_from(block.0).unwrap_or(0);
        *self.current_def[idx].entry(reg).or_insert(value) = value;
    }

    pub fn read_reg(&mut self, reg: RegKey, block: BlockId) -> ValueId {
        let idx = usize::try_from(block.0).unwrap_or(0);
        if let Some(&val) = self.current_def[idx].get(&reg) {
            return val;
        }
        self.read_reg_recursive(reg, block)
    }

    fn read_reg_recursive(&mut self, reg: RegKey, block: BlockId) -> ValueId {
        let idx = usize::try_from(block.0).unwrap_or(0);
        let ty = reg.canonical_type();
        let val = if !self.sealed[idx] {
            let phi = self.insert_phi_at_top(block, ty);
            self.incomplete_phis[idx].push((reg, phi));
            phi
        } else if self.preds[idx].is_empty() {
            self.materialize_entry_default(reg)
        } else if self.preds[idx].len() == 1 {
            let pred = self.preds[idx][0];
            self.read_reg(reg, pred)
        } else {
            let phi = self.insert_phi_at_top(block, ty);
            self.write_reg(reg, block, phi);
            self.add_phi_operands(reg, block, phi)
        };
        self.write_reg(reg, block, val);
        val
    }

    fn materialize_entry_default(&mut self, reg: RegKey) -> ValueId {
        let entry = BlockId(0);
        let ty = reg.canonical_type();
        let bits = match reg {
            RegKey::ExecLo => 0xFFFF_FFFF,
            RegKey::ExecHi if self.wave_size == WaveSize::Wave64 => 0xFFFF_FFFF,
            _ => 0,
        };
        let id = self.alloc_value(ty);
        let pos = self.blocks[0]
            .instructions
            .iter()
            .take_while(|inst| matches!(inst.op, IrOp::Phi { .. } | IrOp::Const { .. }))
            .count();
        self.blocks[0].instructions.insert(
            pos,
            IrInst {
                result: Some(id),
                result_type: ty,
                op: IrOp::Const { bits },
            },
        );
        self.write_reg(reg, entry, id);
        id
    }

    fn add_phi_operands(&mut self, reg: RegKey, block: BlockId, phi: ValueId) -> ValueId {
        let idx = usize::try_from(block.0).unwrap_or(0);
        let preds = self.preds[idx].clone();
        let mut incoming = Vec::with_capacity(preds.len());
        for pred in preds {
            let val = self.read_reg(reg, pred);
            incoming.push((pred, val));
        }
        if let Some(inst) = self.blocks[idx]
            .instructions
            .iter_mut()
            .find(|inst| inst.result == Some(phi))
            && let IrOp::Phi {
                incoming: ref mut slots,
            } = inst.op
        {
            *slots = incoming;
        }
        self.try_remove_trivial_phi(block, phi)
    }

    fn collect_phi_users(&self, target: ValueId) -> Vec<(BlockId, ValueId)> {
        let mut users = Vec::new();
        for block in &self.blocks {
            for inst in &block.instructions {
                if let Some(user_id) = inst.result
                    && user_id != target
                    && let IrOp::Phi { incoming } = &inst.op
                    && incoming.iter().any(|&(_, val)| val == target)
                {
                    users.push((block.id, user_id));
                }
            }
        }
        users
    }

    fn try_remove_trivial_phi(&mut self, block: BlockId, phi: ValueId) -> ValueId {
        let idx = usize::try_from(block.0).unwrap_or(0);
        let mut same: Option<ValueId> = None;
        let incoming = self.blocks[idx].instructions.iter().find_map(|inst| {
            if inst.result == Some(phi)
                && let IrOp::Phi { incoming } = &inst.op
            {
                Some(incoming.clone())
            } else {
                None
            }
        });
        let Some(incoming) = incoming else {
            return phi;
        };

        for (_, op_val) in incoming {
            if op_val == phi || same == Some(op_val) {
                continue;
            }
            if same.is_some() {
                return phi;
            }
            same = Some(op_val);
        }

        let Some(mut replacement) = same else {
            return phi;
        };

        let phi_users = self.collect_phi_users(phi);
        self.blocks[idx]
            .instructions
            .retain(|inst| inst.result != Some(phi));
        self.replace_all_uses(phi, replacement);

        for (user_block, user_phi) in phi_users {
            let resolved = self.try_remove_trivial_phi(user_block, user_phi);
            if user_phi == replacement {
                replacement = resolved;
            }
        }
        replacement
    }

    fn replace_all_uses(&mut self, old: ValueId, new: ValueId) {
        for defs in &mut self.current_def {
            for val in defs.values_mut() {
                if *val == old {
                    *val = new;
                }
            }
        }
        for block in &mut self.blocks {
            for inst in &mut block.instructions {
                replace_uses_in_op(&mut inst.op, old, new);
            }
        }
    }

    pub fn seal_block(&mut self, block: BlockId) {
        let idx = usize::try_from(block.0).unwrap_or(0);
        if self.sealed[idx] {
            return;
        }
        let pending = std::mem::take(&mut self.incomplete_phis[idx]);
        self.sealed[idx] = true;
        for (reg, phi) in pending {
            let resolved = self.add_phi_operands(reg, block, phi);
            if resolved != phi
                && let Some(slot) = self.current_def[idx].get_mut(&reg)
                && *slot == phi
            {
                *slot = resolved;
            }
        }
    }
}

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
        | IrOp::SharedStore {
            byte_offset,
            value,
            predicate,
        } => {
            sub_val(byte_offset, old, new);
            sub_val(value, old, new);
            sub_opt_val(predicate, old, new);
        }
        IrOp::ImageSample { coords, lod, .. } => {
            sub_val(coords, old, new);
            sub_opt_val(lod, old, new);
        }
        IrOp::ImageLoad { coords, .. } => sub_val(coords, old, new),
        IrOp::ImageStore {
            coords,
            value,
            predicate,
            ..
        } => {
            sub_val(coords, old, new);
            sub_val(value, old, new);
            sub_opt_val(predicate, old, new);
        }
        _ => {}
    }
}

fn replace_uses_in_op(op: &mut IrOp, old: ValueId, new: ValueId) {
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
