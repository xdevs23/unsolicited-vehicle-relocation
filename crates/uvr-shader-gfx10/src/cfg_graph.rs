// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::decoder_inst::SoppBranchCond;

pub(crate) const UNVISITED: usize = usize::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchCondKind {
    Scc0,
    Scc1,
    Vccz,
    Vccnz,
    Execz,
    Execnz,
    CfgRouteEq { slot: u32, value: u32 },
}

impl From<SoppBranchCond> for BranchCondKind {
    fn from(cond: SoppBranchCond) -> Self {
        match cond {
            SoppBranchCond::Scc0 => Self::Scc0,
            SoppBranchCond::Scc1 => Self::Scc1,
            SoppBranchCond::Vccz => Self::Vccz,
            SoppBranchCond::Vccnz => Self::Vccnz,
            SoppBranchCond::Execz => Self::Execz,
            SoppBranchCond::Execnz => Self::Execnz,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfgTerminator {
    Branch {
        target: BlockId,
    },
    CondBranch {
        cond: BranchCondKind,
        true_target: BlockId,
        false_target: BlockId,
        merge_block: Option<BlockId>,
    },
    Endpgm,
    Unreachable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopHeaderInfo {
    pub merge_block: BlockId,
    pub continue_block: BlockId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfgRouteWrite {
    Always {
        slot: u32,
        value: u32,
    },
    CondEdge {
        slot: u32,
        true_value: Option<u32>,
        false_value: Option<u32>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfgBlock {
    pub id: BlockId,
    pub inst_start: usize,
    pub inst_end: usize,
    pub body_end: usize,
    pub preds: Vec<BlockId>,
    pub succs: Vec<BlockId>,
    pub terminator: CfgTerminator,
    pub loop_header: Option<LoopHeaderInfo>,
    pub cfg_route_writes: Vec<CfgRouteWrite>,
}

impl CfgBlock {
    pub(crate) const fn synthetic(id: BlockId, terminator: CfgTerminator) -> Self {
        Self {
            id,
            inst_start: 0,
            inst_end: 0,
            body_end: 0,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator,
            loop_header: None,
            cfg_route_writes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlFlowGraph {
    pub blocks: Vec<CfgBlock>,
    pub back_edge_preds: BTreeMap<BlockId, Vec<BlockId>>,
    pub folded_execz_pcs: HashSet<usize>,
}

pub fn block_id_from_usize(idx: usize) -> Result<BlockId, ShaderError> {
    let raw = u32::try_from(idx).map_err(|_| ShaderError::InvalidIr {
        block: BlockId(u32::MAX),
        reason: IrErrorKind::IrreducibleControlFlow,
    })?;
    Ok(BlockId(raw))
}

pub fn compute_rpo_from_entry(entry: usize, succs: &[Vec<usize>]) -> Vec<usize> {
    if entry >= succs.len() {
        return Vec::new();
    }
    let mut visited = vec![false; succs.len()];
    let mut postorder = Vec::new();
    let mut stack = vec![(entry, false)];
    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            postorder.push(node);
            continue;
        }
        if visited[node] {
            continue;
        }
        visited[node] = true;
        stack.push((node, true));
        for &next in succs[node].iter().rev() {
            if !visited[next] {
                stack.push((next, false));
            }
        }
    }
    postorder.reverse();
    postorder
}

pub fn compute_rpo_from_succs(succs: &[Vec<usize>]) -> Vec<usize> {
    compute_rpo_from_entry(0, succs)
}

pub(crate) fn induced_subgraph_succs(
    region: &[usize],
    succs: &[Vec<usize>],
    position: &mut [usize],
) -> Vec<Vec<usize>> {
    for (local, &node) in region.iter().enumerate() {
        position[node] = local;
    }
    let local_succs = region
        .iter()
        .map(|&node| {
            succs[node]
                .iter()
                .filter_map(|&succ| (position[succ] != UNVISITED).then_some(position[succ]))
                .collect()
        })
        .collect();
    for &node in region {
        position[node] = UNVISITED;
    }
    local_succs
}

struct TarjanFrame {
    node: usize,
    next_edge: usize,
}

#[must_use]
pub fn strongly_connected_components(succs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let count = succs.len();
    let mut index = vec![UNVISITED; count];
    let mut low = vec![0usize; count];
    let mut on_stack = vec![false; count];
    let mut pending = Vec::new();
    let mut next_index = 0usize;
    let mut components = Vec::new();

    for root in 0..count {
        if index[root] != UNVISITED {
            continue;
        }
        let mut path = vec![TarjanFrame {
            node: root,
            next_edge: 0,
        }];
        while let Some(frame) = path.last_mut() {
            let node = frame.node;
            if index[node] == UNVISITED {
                index[node] = next_index;
                low[node] = next_index;
                next_index += 1;
                pending.push(node);
                on_stack[node] = true;
            }
            if frame.next_edge < succs[node].len() {
                let next = succs[node][frame.next_edge];
                frame.next_edge += 1;
                if index[next] == UNVISITED {
                    path.push(TarjanFrame {
                        node: next,
                        next_edge: 0,
                    });
                } else if on_stack[next] {
                    low[node] = low[node].min(index[next]);
                }
            } else {
                let Some(finished) = path.pop() else {
                    break;
                };
                if let Some(parent) = path.last() {
                    low[parent.node] = low[parent.node].min(low[finished.node]);
                }
                if low[finished.node] == index[finished.node] {
                    let mut component = Vec::new();
                    while let Some(member) = pending.pop() {
                        on_stack[member] = false;
                        component.push(member);
                        if member == finished.node {
                            break;
                        }
                    }
                    components.push(component);
                }
            }
        }
    }
    components
}
