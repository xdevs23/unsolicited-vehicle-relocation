// SPDX-License-Identifier: MIT

use uvr_shader_core::ValueId;

use crate::ir_dce::val_idx;

pub(crate) struct DenseValMap<T> {
    slots: Vec<Option<T>>,
}

impl<T> Default for DenseValMap<T> {
    fn default() -> Self {
        Self { slots: Vec::new() }
    }
}

impl<T: Copy> DenseValMap<T> {
    pub(crate) fn with_len(len: usize) -> Self {
        Self {
            slots: vec![None; len],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn get(&self, id: ValueId) -> Option<T> {
        val_idx(id).and_then(|idx| self.slots.get(idx).copied().flatten())
    }

    pub(crate) fn insert(&mut self, id: ValueId, value: T) {
        let Some(idx) = val_idx(id) else {
            return;
        };
        if idx >= self.slots.len() {
            self.slots.resize(idx + 1, None);
        }
        self.slots[idx] = Some(value);
    }
}

#[derive(Default)]
pub(crate) struct DenseValSet {
    flags: Vec<bool>,
}

impl DenseValSet {
    pub(crate) fn with_len(len: usize) -> Self {
        Self {
            flags: vec![false; len],
        }
    }

    pub(crate) fn contains(&self, id: ValueId) -> bool {
        val_idx(id)
            .and_then(|idx| self.flags.get(idx).copied())
            .unwrap_or(false)
    }

    pub(crate) fn insert(&mut self, id: ValueId) {
        let Some(idx) = val_idx(id) else {
            return;
        };
        if idx >= self.flags.len() {
            self.flags.resize(idx + 1, false);
        }
        self.flags[idx] = true;
    }
}
