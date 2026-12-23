// SPDX-License-Identifier: MIT

use uvr_shader_core::ValueId;

use crate::ssa_fold::RegKey;

const REG_FILE_LEN: usize = u8::MAX as usize + 1;
const FIRST_VGPR: usize = REG_FILE_LEN;
const FIRST_TTMP: usize = FIRST_VGPR + REG_FILE_LEN;
const SCC: usize = FIRST_TTMP + REG_FILE_LEN;
const VCC_LO: usize = SCC + 1;
const VCC_HI: usize = VCC_LO + 1;
const EXEC_LO: usize = VCC_HI + 1;
const EXEC_HI: usize = EXEC_LO + 1;
const M0: usize = EXEC_HI + 1;
const FIRST_CFG_ROUTE: usize = M0 + 1;

fn column_index(reg: RegKey) -> Option<usize> {
    match reg {
        RegKey::Sgpr(r) => Some(usize::from(r)),
        RegKey::Vgpr(r) => Some(FIRST_VGPR + usize::from(r)),
        RegKey::Ttmp(r) => Some(FIRST_TTMP + usize::from(r)),
        RegKey::Scc => Some(SCC),
        RegKey::VccLo => Some(VCC_LO),
        RegKey::VccHi => Some(VCC_HI),
        RegKey::ExecLo => Some(EXEC_LO),
        RegKey::ExecHi => Some(EXEC_HI),
        RegKey::M0 => Some(M0),
        RegKey::CfgRoute(slot) => usize::try_from(slot).ok()?.checked_add(FIRST_CFG_ROUTE),
    }
}

#[derive(Default)]
pub(crate) struct BlockRegDefs {
    columns: Vec<Vec<Option<ValueId>>>,
}

impl BlockRegDefs {
    pub(crate) fn get(&self, reg: RegKey, block_idx: usize) -> Option<ValueId> {
        self.columns
            .get(column_index(reg)?)?
            .get(block_idx)
            .copied()
            .flatten()
    }

    pub(crate) fn set(&mut self, reg: RegKey, block_idx: usize, value: ValueId) {
        let Some(column_idx) = column_index(reg) else {
            return;
        };
        if column_idx >= self.columns.len() {
            self.columns.resize_with(column_idx + 1, Vec::new);
        }
        let column = &mut self.columns[column_idx];
        if block_idx >= column.len() {
            column.resize(block_idx + 1, None);
        }
        column[block_idx] = Some(value);
    }
}
