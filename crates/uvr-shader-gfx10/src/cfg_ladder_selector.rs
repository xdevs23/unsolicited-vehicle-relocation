// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg_graph::block_id_from_usize;
use crate::cfg_ladder_scope::ScopeTree;

const FIRST_SELECTOR_CODE: u32 = 1;

pub(crate) struct LadderSelectorCodes {
    code_of_join: Vec<Option<u32>>,
}

const fn unroutable(block: BlockId) -> ShaderError {
    ShaderError::InvalidIr {
        block,
        reason: IrErrorKind::IrreducibleControlFlow,
    }
}

impl LadderSelectorCodes {
    pub(crate) fn assign(num_blocks: usize, scope_tree: &ScopeTree) -> Result<Self, ShaderError> {
        let mut code_of_join = vec![None; num_blocks];
        let mut first_code = vec![FIRST_SELECTOR_CODE; scope_tree.scope_joins.len()];
        for &scope in &scope_tree.preorder {
            let joins = &scope_tree.scope_joins[scope];
            let mut next_code = first_code[scope];
            for &join in joins {
                code_of_join[join] = Some(next_code);
                next_code = match next_code.checked_add(1) {
                    Some(code) => code,
                    None => return Err(unroutable(block_id_from_usize(join)?)),
                };
            }
            for &join in joins {
                first_code[scope_tree.entry_scope[join]] = next_code;
            }
            for &child in &scope_tree.scope_seg0_children[scope] {
                first_code[child] = next_code;
            }
        }
        Ok(Self { code_of_join })
    }

    pub(crate) fn code_of(&self, join: BlockId) -> Result<u32, ShaderError> {
        usize::try_from(join.0)
            .ok()
            .and_then(|idx| self.code_of_join.get(idx).copied().flatten())
            .ok_or_else(|| unroutable(join))
    }
}
