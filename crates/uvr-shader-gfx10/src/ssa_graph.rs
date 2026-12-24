// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, IrBlock, IrInst, IrOp, ShaderError, ValueId};

use crate::cfg_dom::{DomTree, compute_dominators};
use crate::cfg_graph::compute_rpo_from_succs;
use crate::dense_val::DenseValMap;

#[derive(Clone, Copy)]
struct Definition<'a> {
    node: usize,
    inst: &'a IrInst,
}

#[derive(Clone, Copy)]
pub(crate) struct BranchOutcome {
    pub(crate) cond: ValueId,
    pub(crate) taken: bool,
}

pub(crate) struct SsaGraph<'a> {
    defs: DenseValMap<Definition<'a>>,
    node_by_block: Vec<Option<usize>>,
    block_by_node: Vec<&'a IrBlock>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    dominators: DomTree,
}

fn block_idx(id: BlockId) -> Option<usize> {
    usize::try_from(id.0).ok()
}

fn terminator_targets(block: &IrBlock) -> Vec<BlockId> {
    match block.instructions.last().map(|inst| &inst.op) {
        Some(&IrOp::Branch { target }) => vec![target],
        Some(&IrOp::BranchConditional {
            true_target,
            false_target,
            ..
        }) => vec![true_target, false_target],
        _ => Vec::new(),
    }
}

impl<'a> SsaGraph<'a> {
    pub(crate) fn build(blocks: &'a [IrBlock]) -> Result<Self, ShaderError> {
        let succs: Vec<Vec<usize>> = blocks
            .iter()
            .map(|block| {
                terminator_targets(block)
                    .into_iter()
                    .filter_map(block_idx)
                    .filter(|&idx| idx < blocks.len())
                    .collect()
            })
            .collect();
        let rpo = compute_rpo_from_succs(&succs);
        let mut node_by_block = vec![None; blocks.len()];
        for (node, &idx) in rpo.iter().enumerate() {
            node_by_block[idx] = Some(node);
        }
        let mut preds = vec![Vec::new(); rpo.len()];
        for (node, &idx) in rpo.iter().enumerate() {
            for succ in succs[idx].iter().filter_map(|&succ| node_by_block[succ]) {
                preds[succ].push(node);
            }
        }
        let idom = compute_dominators(rpo.len(), &preds)?;
        let mut defs = DenseValMap::default();
        for (node, &idx) in rpo.iter().enumerate() {
            for inst in &blocks[idx].instructions {
                if let Some(id) = inst.result {
                    defs.insert(id, Definition { node, inst });
                }
            }
        }
        Ok(Self {
            defs,
            node_by_block,
            block_by_node: rpo.iter().map(|&idx| &blocks[idx]).collect(),
            preds,
            dominators: DomTree::build(&idom),
            idom,
        })
    }

    pub(crate) fn value_count(&self) -> usize {
        self.defs.len()
    }

    pub(crate) fn blocks(&self) -> &[&'a IrBlock] {
        &self.block_by_node
    }

    pub(crate) fn instructions(&self) -> impl Iterator<Item = &'a IrInst> {
        self.block_by_node
            .iter()
            .flat_map(|block| &block.instructions)
    }

    pub(crate) fn inst(&self, id: ValueId) -> Option<&'a IrInst> {
        self.defs.get(id).map(|def| def.inst)
    }

    pub(crate) fn op(&self, id: ValueId) -> Option<&'a IrOp> {
        self.inst(id).map(|inst| &inst.op)
    }

    pub(crate) fn const_bits(&self, id: ValueId) -> Option<u64> {
        match *self.op(id)? {
            IrOp::Const { bits } => Some(bits),
            _ => None,
        }
    }

    pub(crate) fn node_of_block(&self, block: BlockId) -> Option<usize> {
        self.node_by_block.get(block_idx(block)?).copied().flatten()
    }

    pub(crate) fn node_of_value(&self, id: ValueId) -> Option<usize> {
        self.defs.get(id).map(|def| def.node)
    }

    pub(crate) fn value_on_entry(
        &self,
        id: ValueId,
        join: usize,
        from: BlockId,
    ) -> Option<ValueId> {
        let def = self.defs.get(id)?;
        match &def.inst.op {
            IrOp::Phi { incoming } if def.node == join => incoming
                .iter()
                .find_map(|&(pred, value)| (pred == from).then_some(value)),
            _ if def.node != join && self.dominators.dominates(def.node, join) => Some(id),
            _ => None,
        }
    }

    pub(crate) fn outcomes_on_entry(&self, join: usize, from: BlockId) -> Vec<BranchOutcome> {
        let Some(node) = self.node_of_block(from) else {
            return Vec::new();
        };
        let mut outcomes = self.dominating_branches(node);
        if let Some(&IrOp::BranchConditional {
            cond,
            true_target,
            false_target,
            ..
        }) = self.block_by_node[node]
            .instructions
            .last()
            .map(|inst| &inst.op)
            && true_target != false_target
        {
            outcomes.push(BranchOutcome {
                cond,
                taken: self.node_of_block(true_target) == Some(join),
            });
        }
        outcomes
    }

    pub(crate) fn dominating_branches(&self, mut node: usize) -> Vec<BranchOutcome> {
        let mut outcomes = Vec::new();
        while node != self.idom[node] {
            let parent = self.idom[node];
            if self.preds[node] == [parent]
                && let Some(&IrOp::BranchConditional {
                    cond, true_target, ..
                }) = self.block_by_node[parent]
                    .instructions
                    .last()
                    .map(|inst| &inst.op)
            {
                outcomes.push(BranchOutcome {
                    cond,
                    taken: self.node_of_block(true_target) == Some(node),
                });
            }
            node = parent;
        }
        outcomes
    }
}
