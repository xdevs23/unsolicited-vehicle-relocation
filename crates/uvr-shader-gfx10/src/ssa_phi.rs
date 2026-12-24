// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, IrInst, IrOp, IrType, ValueId};

fn val_idx(val: ValueId) -> Option<usize> {
    usize::try_from(val.0).ok()
}

struct PhiSlot {
    id: ValueId,
    ty: IrType,
    incoming: Vec<(BlockId, ValueId)>,
    alive: bool,
}

pub struct PhiStore {
    block_phis: Vec<Vec<PhiSlot>>,
    phi_loc: Vec<Option<(usize, usize)>>,
    redirects: Vec<Option<ValueId>>,
    phi_users: Vec<Vec<ValueId>>,
}

impl PhiStore {
    #[must_use]
    pub fn new(block_count: usize) -> Self {
        Self {
            block_phis: (0..block_count).map(|_| Vec::new()).collect(),
            phi_loc: Vec::new(),
            redirects: Vec::new(),
            phi_users: Vec::new(),
        }
    }

    pub fn on_alloc_value(&mut self) {
        self.phi_loc.push(None);
        self.redirects.push(None);
        self.phi_users.push(Vec::new());
    }

    pub fn push_block(&mut self) {
        self.block_phis.push(Vec::new());
    }

    #[must_use]
    pub fn resolve(&self, mut val: ValueId) -> ValueId {
        while let Some(next) = val_idx(val).and_then(|i| self.redirects.get(i).copied().flatten()) {
            val = next;
        }
        val
    }

    pub fn resolve_mut(&mut self, val: ValueId) -> ValueId {
        let Some(first) = val_idx(val).and_then(|i| self.redirects.get(i).copied().flatten())
        else {
            return val;
        };
        let root = self.resolve(first);
        if first != root {
            let mut cur = val;
            while let Some(idx) = val_idx(cur)
                && let Some(next) = self.redirects.get(idx).copied().flatten()
            {
                self.redirects[idx] = Some(root);
                cur = next;
            }
        }
        root
    }

    fn is_live_phi(&self, val: ValueId) -> bool {
        val_idx(val)
            .and_then(|i| self.phi_loc.get(i).copied().flatten())
            .is_some_and(|(b_idx, p_idx)| self.block_phis[b_idx][p_idx].alive)
    }

    #[must_use]
    pub fn phi_slot_info(&self, val: ValueId) -> Option<(usize, &[(BlockId, ValueId)])> {
        let resolved = self.resolve(val);
        let (b_idx, p_idx) =
            val_idx(resolved).and_then(|i| self.phi_loc.get(i).copied().flatten())?;
        let slot = &self.block_phis[b_idx][p_idx];
        slot.alive.then_some((b_idx, slot.incoming.as_slice()))
    }

    pub fn record_phi(&mut self, b_idx: usize, id: ValueId, ty: IrType) {
        let p_idx = self.block_phis[b_idx].len();
        self.block_phis[b_idx].push(PhiSlot {
            id,
            ty,
            incoming: Vec::new(),
            alive: true,
        });
        if let Some(slot) = val_idx(id).and_then(|i| self.phi_loc.get_mut(i)) {
            *slot = Some((b_idx, p_idx));
        }
    }

    pub fn set_operands_and_collapse(
        &mut self,
        phi: ValueId,
        mut incoming: Vec<(BlockId, ValueId)>,
    ) -> ValueId {
        for (_, op_val) in &mut incoming {
            *op_val = self.resolve_mut(*op_val);
        }
        for &(_, op_val) in &incoming {
            if op_val != phi
                && self.is_live_phi(op_val)
                && let Some(users) = val_idx(op_val).and_then(|i| self.phi_users.get_mut(i))
                && users.last() != Some(&phi)
            {
                users.push(phi);
            }
        }
        if let Some((slot_b, slot_p)) =
            val_idx(phi).and_then(|i| self.phi_loc.get(i).copied().flatten())
        {
            self.block_phis[slot_b][slot_p].incoming = incoming;
        }
        self.try_remove_trivial_phi(phi)
    }

    fn try_collapse_single_phi(&mut self, phi: ValueId) -> Option<Vec<ValueId>> {
        let p_val_idx = val_idx(phi)?;
        let (b_idx, p_idx) = self.phi_loc.get(p_val_idx).copied().flatten()?;
        if !self.block_phis[b_idx][p_idx].alive {
            return None;
        }

        let mut incoming = std::mem::take(&mut self.block_phis[b_idx][p_idx].incoming);
        let mut same: Option<ValueId> = None;
        for (_, op_val) in &mut incoming {
            let resolved = self.resolve_mut(*op_val);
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
        if self.is_live_phi(rep)
            && let Some(rep_idx) = val_idx(rep)
        {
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
        self.resolve_mut(root_phi)
    }

    #[must_use]
    pub fn live_phi_count(&self, b_idx: usize) -> usize {
        self.block_phis[b_idx]
            .iter()
            .filter(|slot| slot.alive)
            .count()
    }

    pub fn drain_block_live_phis(&mut self, b_idx: usize, out: &mut Vec<IrInst>) {
        let slots = std::mem::take(&mut self.block_phis[b_idx]);
        for slot in slots {
            if !slot.alive {
                continue;
            }
            let mut incoming = slot.incoming;
            for (_, val) in &mut incoming {
                *val = self.resolve_mut(*val);
            }
            out.push(IrInst {
                result: Some(slot.id),
                result_type: slot.ty,
                op: IrOp::Phi { incoming },
            });
        }
    }
}
