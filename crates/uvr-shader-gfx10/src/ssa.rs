// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, BlockId, IrBlock, IrInst, IrOp, IrType, ScalarType, SubgroupOp, ValueId, WaveSize,
};

use crate::ssa_rewrite::map_uses_in_op;

fn block_idx(block: BlockId) -> usize {
    usize::try_from(block.0).unwrap_or(0)
}

fn val_idx(val: ValueId) -> usize {
    usize::try_from(val.0).unwrap_or(0)
}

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

struct PhiSlot {
    id: ValueId,
    ty: IrType,
    incoming: Vec<(BlockId, ValueId)>,
    alive: bool,
}

pub struct SsaBuilder {
    blocks: Vec<IrBlock>,
    block_phis: Vec<Vec<PhiSlot>>,
    entry_prefix: Vec<IrInst>,
    preds: Vec<Vec<BlockId>>,
    current_def: Vec<BTreeMap<RegKey, ValueId>>,
    sealed: Vec<bool>,
    incomplete_phis: Vec<Vec<(RegKey, ValueId)>>,
    value_types: Vec<IrType>,
    phi_loc: Vec<Option<(usize, usize)>>,
    redirects: Vec<Option<ValueId>>,
    phi_users: Vec<Vec<ValueId>>,
    const_values: BTreeMap<ValueId, u64>,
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
        let block_phis = (0..count).map(|_| Vec::new()).collect();
        Self {
            blocks,
            block_phis,
            entry_prefix: Vec::new(),
            preds,
            current_def: vec![BTreeMap::new(); count],
            sealed: vec![false; count],
            incomplete_phis: vec![Vec::new(); count],
            value_types: Vec::new(),
            phi_loc: Vec::new(),
            redirects: Vec::new(),
            phi_users: Vec::new(),
            const_values: BTreeMap::new(),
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
            .get(val_idx(val))
            .copied()
            .unwrap_or(IrType::Scalar(ScalarType::U32))
    }

    fn alloc_value(&mut self, ty: IrType) -> ValueId {
        let id = ValueId(u32::try_from(self.value_types.len()).unwrap_or(0));
        self.value_types.push(ty);
        self.phi_loc.push(None);
        self.redirects.push(None);
        self.phi_users.push(Vec::new());
        id
    }

    fn resolve_val(&self, mut val: ValueId) -> ValueId {
        while let Some(next) = self.redirects.get(val_idx(val)).copied().flatten() {
            val = next;
        }
        val
    }

    fn resolve_val_mut(&mut self, val: ValueId) -> ValueId {
        let Some(first) = self.redirects.get(val_idx(val)).copied().flatten() else {
            return val;
        };
        let root = self.resolve_val(first);
        if first != root {
            let mut cur = val;
            while let Some(next) = self.redirects.get(val_idx(cur)).copied().flatten() {
                self.redirects[val_idx(cur)] = Some(root);
                cur = next;
            }
        }
        root
    }

    fn is_live_phi(&self, val: ValueId) -> bool {
        self.phi_loc
            .get(val_idx(val))
            .copied()
            .flatten()
            .is_some_and(|(b_idx, p_idx)| self.block_phis[b_idx][p_idx].alive)
    }

    pub fn emit(&mut self, block: BlockId, result_type: IrType, op: IrOp) -> ValueId {
        let id = self.alloc_value(result_type);
        let idx = block_idx(block);
        self.blocks[idx].instructions.push(IrInst {
            result: Some(id),
            result_type,
            op,
        });
        id
    }

    pub fn emit_void(&mut self, block: BlockId, op: IrOp) {
        let idx = block_idx(block);
        self.blocks[idx].instructions.push(IrInst {
            result: None,
            result_type: IrType::Void,
            op,
        });
    }

    pub fn emit_const(&mut self, block: BlockId, scalar: ScalarType, bits: u64) -> ValueId {
        let id = self.emit(block, IrType::Scalar(scalar), IrOp::Const { bits });
        self.const_values.extend([(id, bits)]);
        id
    }

    #[must_use]
    pub fn const_bits(&self, val: ValueId) -> Option<u64> {
        self.const_values.get(&self.resolve_val(val)).copied()
    }

    fn alloc_phi(&mut self, block: BlockId, ty: IrType) -> ValueId {
        let id = self.alloc_value(ty);
        let b_idx = block_idx(block);
        let p_idx = self.block_phis[b_idx].len();
        self.block_phis[b_idx].push(PhiSlot {
            id,
            ty,
            incoming: Vec::new(),
            alive: true,
        });
        self.phi_loc[val_idx(id)] = Some((b_idx, p_idx));
        id
    }

    pub fn write_reg(&mut self, reg: RegKey, block: BlockId, value: ValueId) {
        debug_assert_eq!(self.value_type(value), reg.canonical_type());
        let resolved = self.resolve_val_mut(value);
        let idx = block_idx(block);
        *self.current_def[idx].entry(reg).or_insert(resolved) = resolved;
    }

    pub fn read_reg(&mut self, reg: RegKey, block: BlockId) -> ValueId {
        let idx = block_idx(block);
        if let Some(&val) = self.current_def[idx].get(&reg) {
            let resolved = self.resolve_val_mut(val);
            if resolved != val
                && let Some(slot) = self.current_def[idx].get_mut(&reg)
            {
                *slot = resolved;
            }
            return resolved;
        }
        self.read_reg_recursive(reg, block)
    }

    fn read_reg_recursive(&mut self, reg: RegKey, block: BlockId) -> ValueId {
        let idx = block_idx(block);
        let ty = reg.canonical_type();
        let val = if !self.sealed[idx] {
            let phi = self.alloc_phi(block, ty);
            self.incomplete_phis[idx].push((reg, phi));
            phi
        } else if self.preds[idx].is_empty() {
            self.materialize_entry_default(reg)
        } else if self.preds[idx].len() == 1 {
            let pred = self.preds[idx][0];
            self.read_reg(reg, pred)
        } else {
            let phi = self.alloc_phi(block, ty);
            self.write_reg(reg, block, phi);
            self.add_phi_operands(reg, block, phi)
        };
        self.write_reg(reg, block, val);
        val
    }

    fn push_entry_inst(&mut self, result_type: IrType, op: IrOp) -> ValueId {
        let id = self.alloc_value(result_type);
        self.entry_prefix.push(IrInst {
            result: Some(id),
            result_type,
            op,
        });
        id
    }

    fn materialize_entry_exec(&mut self, reg: RegKey) -> ValueId {
        let entry = BlockId(0);
        let bool_ty = IrType::Scalar(ScalarType::Bool);
        let u32_ty = IrType::Scalar(ScalarType::U32);
        let true_val = self.push_entry_inst(bool_ty, IrOp::Const { bits: 1 });
        match self.wave_size {
            WaveSize::Wave32 => {
                let ballot = self.push_entry_inst(
                    u32_ty,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![true_val],
                    },
                );
                self.write_reg(RegKey::ExecLo, entry, ballot);
                ballot
            }
            WaveSize::Wave64 => {
                let u64_ty = IrType::Scalar(ScalarType::U64);
                let shift_32 = self.push_entry_inst(u64_ty, IrOp::Const { bits: 32 });
                let ballot64 = self.push_entry_inst(
                    u64_ty,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![true_val],
                    },
                );
                let hi64 = self.push_entry_inst(
                    u64_ty,
                    IrOp::Binary {
                        op: BinaryOp::ShrLogical,
                        lhs: ballot64,
                        rhs: shift_32,
                    },
                );
                let lo = self.push_entry_inst(u32_ty, IrOp::Convert { value: ballot64 });
                let hi = self.push_entry_inst(u32_ty, IrOp::Convert { value: hi64 });
                if !self.current_def[0].contains_key(&RegKey::ExecLo) {
                    self.write_reg(RegKey::ExecLo, entry, lo);
                }
                if !self.current_def[0].contains_key(&RegKey::ExecHi) {
                    self.write_reg(RegKey::ExecHi, entry, hi);
                }
                if reg == RegKey::ExecLo { lo } else { hi }
            }
        }
    }

    fn materialize_entry_default(&mut self, reg: RegKey) -> ValueId {
        if matches!(reg, RegKey::ExecLo)
            || (matches!(reg, RegKey::ExecHi) && self.wave_size == WaveSize::Wave64)
        {
            return self.materialize_entry_exec(reg);
        }
        let id = self.push_entry_inst(reg.canonical_type(), IrOp::Const { bits: 0 });
        self.write_reg(reg, BlockId(0), id);
        id
    }

    fn add_phi_operands(&mut self, reg: RegKey, block: BlockId, phi: ValueId) -> ValueId {
        let idx = block_idx(block);
        let preds = self.preds[idx].clone();
        let mut incoming = Vec::with_capacity(preds.len());
        for pred in preds {
            let val = self.read_reg(reg, pred);
            incoming.push((pred, val));
        }
        for (_, op_val) in &mut incoming {
            *op_val = self.resolve_val_mut(*op_val);
        }
        for &(_, op_val) in &incoming {
            if op_val != phi && self.is_live_phi(op_val) {
                let users = &mut self.phi_users[val_idx(op_val)];
                if users.last() != Some(&phi) {
                    users.push(phi);
                }
            }
        }
        if let Some((slot_b, slot_p)) = self.phi_loc.get(val_idx(phi)).copied().flatten() {
            self.block_phis[slot_b][slot_p].incoming = incoming;
        }
        self.try_remove_trivial_phi(phi)
    }

    fn try_collapse_single_phi(&mut self, phi: ValueId) -> Option<Vec<ValueId>> {
        let p_val_idx = val_idx(phi);
        let (b_idx, p_idx) = self.phi_loc.get(p_val_idx).copied().flatten()?;
        if !self.block_phis[b_idx][p_idx].alive {
            return None;
        }

        let mut incoming = std::mem::take(&mut self.block_phis[b_idx][p_idx].incoming);
        let mut same: Option<ValueId> = None;
        for (_, op_val) in &mut incoming {
            let resolved = self.resolve_val_mut(*op_val);
            *op_val = resolved;
            if resolved == phi || same == Some(resolved) {
                continue;
            }
            if same.is_some() {
                self.block_phis[b_idx][p_idx].incoming = incoming;
                return None;
            }
            same = Some(resolved);
        }

        let Some(rep) = same else {
            self.block_phis[b_idx][p_idx].incoming = incoming;
            return None;
        };

        self.block_phis[b_idx][p_idx].alive = false;
        self.redirects[p_val_idx] = Some(rep);
        let users = std::mem::take(&mut self.phi_users[p_val_idx]);
        if self.is_live_phi(rep) {
            let rep_idx = val_idx(rep);
            for &u in &users {
                if u != rep && self.is_live_phi(u) {
                    self.phi_users[rep_idx].push(u);
                }
            }
        }
        Some(users)
    }

    fn try_remove_trivial_phi(&mut self, root_phi: ValueId) -> ValueId {
        let mut worklist = vec![root_phi];
        while let Some(candidate) = worklist.pop() {
            if let Some(users) = self.try_collapse_single_phi(candidate) {
                worklist.extend(users);
            }
        }
        self.resolve_val_mut(root_phi)
    }

    pub fn seal_block(&mut self, block: BlockId) {
        let idx = block_idx(block);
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

    #[must_use]
    pub fn finish(mut self) -> Vec<IrBlock> {
        let mut blocks = std::mem::take(&mut self.blocks);
        let mut block_phis = std::mem::take(&mut self.block_phis);
        let mut entry_prefix = std::mem::take(&mut self.entry_prefix);

        for (idx, (block, phis)) in blocks.iter_mut().zip(block_phis.iter_mut()).enumerate() {
            let live_phi_count = phis.iter().filter(|slot| slot.alive).count();
            let prefix_len = if idx == 0 { entry_prefix.len() } else { 0 };
            let body = std::mem::take(&mut block.instructions);
            let mut assembled = Vec::with_capacity(live_phi_count + prefix_len + body.len());

            for slot in phis.drain(..) {
                if !slot.alive {
                    continue;
                }
                let mut incoming = slot.incoming;
                for (_, val) in &mut incoming {
                    *val = self.resolve_val_mut(*val);
                }
                assembled.push(IrInst {
                    result: Some(slot.id),
                    result_type: slot.ty,
                    op: IrOp::Phi { incoming },
                });
            }

            if idx == 0 {
                for mut inst in entry_prefix.drain(..) {
                    map_uses_in_op(&mut inst.op, &mut |val| {
                        *val = self.resolve_val_mut(*val);
                    });
                    assembled.push(inst);
                }
            }

            for mut inst in body {
                map_uses_in_op(&mut inst.op, &mut |val| {
                    *val = self.resolve_val_mut(*val);
                });
                assembled.push(inst);
            }

            block.instructions = assembled;
        }

        blocks
    }
}
