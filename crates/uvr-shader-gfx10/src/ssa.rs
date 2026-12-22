// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, BlockId, IrBlock, IrErrorKind, IrInst, IrOp, IrType, ScalarType, ShaderError,
    SubgroupOp, ValueId, WaveSize,
};

pub use crate::ssa_fold::RegKey;
use crate::ssa_fold::{InstLoc, SsaFoldCache};
use crate::ssa_phi::PhiStore;
use crate::ssa_rewrite::map_uses_in_op;

fn block_idx(block: BlockId) -> usize {
    usize::try_from(block.0).unwrap_or(0)
}

fn val_idx(val: ValueId) -> usize {
    usize::try_from(val.0).unwrap_or(0)
}

pub struct SsaBuilder {
    blocks: Vec<IrBlock>,
    entry_prefix: Vec<IrInst>,
    preds: Vec<Vec<BlockId>>,
    current_def: Vec<BTreeMap<RegKey, ValueId>>,
    sealed: Vec<bool>,
    incomplete_phis: Vec<Vec<(RegKey, ValueId)>>,
    value_types: Vec<IrType>,
    phis: PhiStore,
    fold: SsaFoldCache,
    wave_size: WaveSize,
    exec_modified: bool,
    entry_exec_written: bool,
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
            entry_prefix: Vec::new(),
            preds,
            current_def: vec![BTreeMap::new(); count],
            sealed: vec![false; count],
            incomplete_phis: vec![Vec::new(); count],
            value_types: Vec::new(),
            phis: PhiStore::new(count),
            fold: SsaFoldCache::default(),
            wave_size,
            exec_modified: false,
            entry_exec_written: false,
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
    pub fn is_entry_exec_untouched(&self, block: BlockId) -> bool {
        block == BlockId(0)
            && self.preds.first().is_some_and(Vec::is_empty)
            && !self.entry_exec_written
    }

    #[must_use]
    pub fn bitcast_source(&self, val: ValueId) -> Option<ValueId> {
        let src = self.fold.bitcast_source(self.resolve_val(val))?;
        Some(self.resolve_val(src))
    }

    #[must_use]
    pub fn u64_pair(&self, val: ValueId) -> Option<(ValueId, ValueId)> {
        let (lo, hi) = self.fold.u64_pair(self.resolve_val(val))?;
        Some((self.resolve_val(lo), self.resolve_val(hi)))
    }

    pub fn record_u64_pair(&mut self, val: ValueId, lo: ValueId, hi: ValueId) {
        self.fold.record_u64_pair(
            self.resolve_val(val),
            (self.resolve_val(lo), self.resolve_val(hi)),
        );
    }

    #[must_use]
    pub fn split_u64_source(&self, lo: ValueId, hi: ValueId) -> Option<ValueId> {
        let src = self
            .fold
            .split_u64_source(self.resolve_val(lo), self.resolve_val(hi))?;
        Some(self.resolve_val(src))
    }

    pub fn record_split_u64_source(&mut self, lo: ValueId, hi: ValueId, val: ValueId) {
        self.fold.record_split_u64(
            self.resolve_val(lo),
            self.resolve_val(hi),
            self.resolve_val(val),
        );
    }

    pub fn entry_lane_id(&mut self) -> ValueId {
        if let Some(id) = self.fold.entry_lane_id() {
            return id;
        }
        let op = IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            args: Vec::new(),
        };
        let id = self.push_entry_inst(IrType::Scalar(ScalarType::U32), op);
        self.fold.set_entry_lane_id(id);
        id
    }

    pub fn entry_lane_id_u64(&mut self) -> ValueId {
        if let Some(id) = self.fold.entry_lane_id_u64() {
            return id;
        }
        let lane_u32 = self.entry_lane_id();
        let id = self.push_entry_inst(
            IrType::Scalar(ScalarType::U64),
            IrOp::Convert { value: lane_u32 },
        );
        self.fold.set_entry_lane_id_u64(id);
        id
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
        self.phis.on_alloc_value();
        id
    }

    fn resolve_val(&self, val: ValueId) -> ValueId {
        self.phis.resolve(val)
    }

    pub fn emit(&mut self, block: BlockId, result_type: IrType, op: IrOp) -> ValueId {
        let id = self.alloc_value(result_type);
        if let IrOp::Bitcast { value } = op {
            self.fold.record_bitcast(id, value);
        }
        let idx = block_idx(block);
        let inst_idx = self.blocks[idx].instructions.len();
        self.blocks[idx].instructions.push(IrInst {
            result: Some(id),
            result_type,
            op,
        });
        self.fold.record_inst_loc(id, InstLoc::Block(idx, inst_idx));
        id
    }

    #[must_use]
    pub fn inst_op(&self, val: ValueId) -> Option<&IrOp> {
        match self.fold.inst_loc(self.resolve_val(val))? {
            InstLoc::Entry(i) => self.entry_prefix.get(i).map(|inst| &inst.op),
            InstLoc::Block(b, i) => self.blocks.get(b)?.instructions.get(i).map(|inst| &inst.op),
        }
    }

    pub fn record_mbcnt_lo_full(&mut self, val: ValueId) {
        let resolved = self.resolve_val(val);
        self.fold.record_mbcnt_lo_full(resolved);
    }

    #[must_use]
    pub fn is_mbcnt_lo_full(&self, val: ValueId) -> bool {
        self.fold.is_mbcnt_lo_full(self.resolve_val(val))
    }

    pub fn emit_void(&mut self, block: BlockId, op: IrOp) {
        let idx = block_idx(block);
        self.blocks[idx].instructions.push(IrInst {
            result: None,
            result_type: IrType::Void,
            op,
        });
    }

    pub fn alloc_explicit_phi(&mut self, block: BlockId, ty: IrType) -> ValueId {
        let id = self.alloc_value(ty);
        let idx = block_idx(block);
        self.blocks[idx].instructions.push(IrInst {
            result: Some(id),
            result_type: ty,
            op: IrOp::Phi {
                incoming: Vec::new(),
            },
        });
        id
    }

    pub fn set_explicit_phi_incoming(
        &mut self,
        block: BlockId,
        phi: ValueId,
        incoming: Vec<(BlockId, ValueId)>,
    ) {
        let idx = block_idx(block);
        if let Some(inst) = self.blocks[idx]
            .instructions
            .iter_mut()
            .find(|inst| inst.result == Some(phi))
            && let IrOp::Phi {
                incoming: ref mut dst,
            } = inst.op
        {
            *dst = incoming;
        }
    }

    pub fn emit_const(&mut self, scalar: ScalarType, bits: u64) -> ValueId {
        if let Some(id) = self.fold.get_const(scalar, bits) {
            return id;
        }
        let id = self.push_entry_inst(IrType::Scalar(scalar), IrOp::Const { bits });
        self.fold.record_const(scalar, bits, id);
        id
    }

    #[must_use]
    pub fn const_bits(&self, val: ValueId) -> Option<u64> {
        self.fold.const_bits(self.resolve_val(val))
    }

    fn alloc_phi(&mut self, block: BlockId, ty: IrType) -> ValueId {
        let id = self.alloc_value(ty);
        self.phis.record_phi(block_idx(block), id, ty);
        id
    }

    fn write_reg_inner(&mut self, reg: RegKey, block: BlockId, value: ValueId) {
        debug_assert_eq!(self.value_type(value), reg.canonical_type());
        let resolved = self.phis.resolve_mut(value);
        let idx = block_idx(block);
        *self.current_def[idx].entry(reg).or_insert(resolved) = resolved;
    }

    pub fn write_reg(&mut self, reg: RegKey, block: BlockId, value: ValueId) {
        if block == BlockId(0) && matches!(reg, RegKey::ExecLo | RegKey::ExecHi) {
            self.entry_exec_written = true;
        }
        self.write_reg_inner(reg, block, value);
    }

    pub fn read_reg(&mut self, reg: RegKey, block: BlockId) -> ValueId {
        let idx = block_idx(block);
        if let Some(&val) = self.current_def[idx].get(&reg) {
            let resolved = self.phis.resolve_mut(val);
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
            self.write_reg_inner(reg, block, phi);
            self.add_phi_operands(reg, block, phi)
        };
        self.write_reg_inner(reg, block, val);
        val
    }

    fn push_entry_inst(&mut self, result_type: IrType, op: IrOp) -> ValueId {
        let id = self.alloc_value(result_type);
        let entry_idx = self.entry_prefix.len();
        self.entry_prefix.push(IrInst {
            result: Some(id),
            result_type,
            op,
        });
        self.fold.record_inst_loc(id, InstLoc::Entry(entry_idx));
        id
    }

    fn materialize_entry_exec(&mut self, reg: RegKey) -> ValueId {
        let entry = BlockId(0);
        let u32_ty = IrType::Scalar(ScalarType::U32);
        let true_val = self.emit_const(ScalarType::Bool, 1);
        match self.wave_size {
            WaveSize::Wave32 => {
                let ballot = self.push_entry_inst(
                    u32_ty,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![true_val],
                    },
                );
                self.write_reg_inner(RegKey::ExecLo, entry, ballot);
                ballot
            }
            WaveSize::Wave64 => {
                let u64_ty = IrType::Scalar(ScalarType::U64);
                let shift_32 = self.emit_const(ScalarType::U64, 32);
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
                self.fold.record_split_u64(lo, hi, ballot64);
                self.fold.record_u64_pair(ballot64, (lo, hi));
                if !self.current_def[0].contains_key(&RegKey::ExecLo) {
                    self.write_reg_inner(RegKey::ExecLo, entry, lo);
                }
                if !self.current_def[0].contains_key(&RegKey::ExecHi) {
                    self.write_reg_inner(RegKey::ExecHi, entry, hi);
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
        let id = self.emit_const(reg.canonical_scalar(), 0);
        self.write_reg_inner(reg, BlockId(0), id);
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
        self.phis.set_operands_and_collapse(phi, incoming)
    }

    pub fn alloc_block(
        &mut self,
        preds: Vec<BlockId>,
        sealed: bool,
    ) -> Result<BlockId, ShaderError> {
        let id =
            u32::try_from(self.blocks.len())
                .map(BlockId)
                .map_err(|_| ShaderError::InvalidIr {
                    block: BlockId(0),
                    reason: IrErrorKind::DescriptorBindingOverflow,
                })?;
        self.blocks.push(IrBlock {
            id,
            instructions: Vec::new(),
        });
        self.preds.push(preds);
        self.current_def.push(BTreeMap::new());
        self.sealed.push(sealed);
        self.incomplete_phis.push(Vec::new());
        self.phis.push_block();
        Ok(id)
    }

    pub fn set_block_preds(&mut self, block: BlockId, preds: Vec<BlockId>) {
        let idx = block_idx(block);
        debug_assert!(!self.sealed[idx]);
        self.preds[idx] = preds;
    }

    pub fn replace_pred(&mut self, block: BlockId, old_pred: BlockId, new_pred: BlockId) {
        let idx = block_idx(block);
        debug_assert!(!self.sealed[idx]);
        for pred in &mut self.preds[idx] {
            if *pred == old_pred {
                *pred = new_pred;
            }
        }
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
        let mut entry_prefix = std::mem::take(&mut self.entry_prefix);

        for (idx, block) in blocks.iter_mut().enumerate() {
            let live_phi_count = self.phis.live_phi_count(idx);
            let prefix_len = if idx == 0 { entry_prefix.len() } else { 0 };
            let body = std::mem::take(&mut block.instructions);
            let mut assembled = Vec::with_capacity(live_phi_count + prefix_len + body.len());

            self.phis.drain_block_live_phis(idx, &mut assembled);

            let insts = (idx == 0)
                .then(|| entry_prefix.drain(..))
                .into_iter()
                .flatten()
                .chain(body);
            for mut inst in insts {
                map_uses_in_op(&mut inst.op, &mut |val| {
                    *val = self.phis.resolve_mut(*val);
                });
                assembled.push(inst);
            }

            block.instructions = assembled;
        }

        blocks
    }
}
