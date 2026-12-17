// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, BlockId, IrBlock, IrInst, IrOp, IrType, ScalarType, SubgroupOp, ValueId, WaveSize,
};

use crate::ssa_rewrite::replace_uses_in_op;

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
        Self {
            blocks,
            preds,
            current_def: vec![BTreeMap::new(); count],
            sealed: vec![false; count],
            incomplete_phis: vec![Vec::new(); count],
            value_types: Vec::new(),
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
        let id = self.emit(block, IrType::Scalar(scalar), IrOp::Const { bits });
        self.const_values.extend([(id, bits)]);
        id
    }

    #[must_use]
    pub fn const_bits(&self, val: ValueId) -> Option<u64> {
        self.const_values.get(&val).copied()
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

    fn insert_entry_inst(&mut self, pos: &mut usize, result_type: IrType, op: IrOp) -> ValueId {
        let id = self.alloc_value(result_type);
        self.blocks[0].instructions.insert(
            *pos,
            IrInst {
                result: Some(id),
                result_type,
                op,
            },
        );
        *pos += 1;
        id
    }

    fn materialize_entry_exec(&mut self, reg: RegKey, pos: &mut usize) -> ValueId {
        let entry = BlockId(0);
        let bool_ty = IrType::Scalar(ScalarType::Bool);
        let u32_ty = IrType::Scalar(ScalarType::U32);
        let true_val = self.insert_entry_inst(pos, bool_ty, IrOp::Const { bits: 1 });
        match self.wave_size {
            WaveSize::Wave32 => {
                let ballot = self.insert_entry_inst(
                    pos,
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
                let shift_32 = self.insert_entry_inst(pos, u64_ty, IrOp::Const { bits: 32 });
                let ballot64 = self.insert_entry_inst(
                    pos,
                    u64_ty,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![true_val],
                    },
                );
                let hi64 = self.insert_entry_inst(
                    pos,
                    u64_ty,
                    IrOp::Binary {
                        op: BinaryOp::ShrLogical,
                        lhs: ballot64,
                        rhs: shift_32,
                    },
                );
                let lo = self.insert_entry_inst(pos, u32_ty, IrOp::Convert { value: ballot64 });
                let hi = self.insert_entry_inst(pos, u32_ty, IrOp::Convert { value: hi64 });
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
        let mut pos = self.blocks[0]
            .instructions
            .iter()
            .take_while(|inst| matches!(inst.op, IrOp::Phi { .. } | IrOp::Const { .. }))
            .count();
        if matches!(reg, RegKey::ExecLo)
            || (matches!(reg, RegKey::ExecHi) && self.wave_size == WaveSize::Wave64)
        {
            return self.materialize_entry_exec(reg, &mut pos);
        }
        let id = self.insert_entry_inst(&mut pos, reg.canonical_type(), IrOp::Const { bits: 0 });
        self.write_reg(reg, BlockId(0), id);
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
