// SPDX-License-Identifier: MIT

use uvr_shader_core::{IrModule, IrOp, SubgroupOp, ValueId};

use crate::ssa_rewrite::map_uses_in_op;

pub(crate) fn val_idx(val: ValueId) -> Option<usize> {
    usize::try_from(val.0).ok()
}

const fn subgroup_has_side_effects(op: SubgroupOp) -> bool {
    match op {
        SubgroupOp::Ballot
        | SubgroupOp::Broadcast
        | SubgroupOp::BroadcastFirst
        | SubgroupOp::Shuffle
        | SubgroupOp::IntraHalfShuffle
        | SubgroupOp::QuadSwapX
        | SubgroupOp::QuadSwapY
        | SubgroupOp::QuadSwapDiagonal
        | SubgroupOp::QuadBroadcast
        | SubgroupOp::Any
        | SubgroupOp::All
        | SubgroupOp::LaneId
        | SubgroupOp::Reduce(_) => false,
    }
}

pub(crate) const fn is_side_effecting(op: &IrOp) -> bool {
    match op {
        IrOp::BufferStore { .. }
        | IrOp::BufferMaskedStore { .. }
        | IrOp::BufferFormatStore { .. }
        | IrOp::BufferAtomic { .. }
        | IrOp::BufferAtomicCompareExchange { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::GlobalAtomicCompareExchange { .. }
        | IrOp::ImageStore { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. }
        | IrOp::SharedStore { .. }
        | IrOp::SharedAtomic { .. }
        | IrOp::SharedAtomicCompareExchange { .. }
        | IrOp::StoreOutput { .. }
        | IrOp::StoreBuiltIn { .. }
        | IrOp::SetMeshOutputs { .. }
        | IrOp::StoreMeshPosition { .. }
        | IrOp::StoreMeshOutput { .. }
        | IrOp::StoreMeshPrimitive { .. }
        | IrOp::Barrier { .. }
        | IrOp::LoopMerge { .. }
        | IrOp::Branch { .. }
        | IrOp::BranchConditional { .. }
        | IrOp::Demote { .. }
        | IrOp::Return
        | IrOp::Unreachable => true,
        IrOp::Subgroup { op, .. } => subgroup_has_side_effects(*op),
        IrOp::Const { .. }
        | IrOp::Unary { .. }
        | IrOp::Binary { .. }
        | IrOp::Fma { .. }
        | IrOp::BitFieldExtract { .. }
        | IrOp::BitFieldInsert { .. }
        | IrOp::Compare { .. }
        | IrOp::Select { .. }
        | IrOp::Convert { .. }
        | IrOp::Bitcast { .. }
        | IrOp::Construct { .. }
        | IrOp::Extract { .. }
        | IrOp::Insert { .. }
        | IrOp::Phi { .. }
        | IrOp::BufferLoad { .. }
        | IrOp::BufferFormatLoad { .. }
        | IrOp::BufferStride { .. }
        | IrOp::BufferByteLength { .. }
        | IrOp::BufferGuestAddress { .. }
        | IrOp::GlobalLoad { .. }
        | IrOp::ImageSample { .. }
        | IrOp::ImageGather { .. }
        | IrOp::ImageQuerySize { .. }
        | IrOp::ImageQueryLod { .. }
        | IrOp::ImageLoad { .. }
        | IrOp::SharedLoad { .. }
        | IrOp::LoadCodeData { .. }
        | IrOp::LoadRootConstant { .. }
        | IrOp::LoadInput { .. }
        | IrOp::LoadBuiltIn(_)
        | IrOp::IsHelperInvocation => false,
    }
}

pub fn eliminate_dead_instructions(module: &mut IrModule) {
    let mut max_val = 0usize;
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result
                && let Some(idx) = val_idx(id)
            {
                max_val = max_val.max(idx.saturating_add(1));
            }
        }
    }

    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; max_val];
    let mut live: Vec<Vec<bool>> = Vec::with_capacity(module.blocks.len());
    let mut worklist: Vec<(usize, usize)> = Vec::new();

    for (b_idx, block) in module.blocks.iter().enumerate() {
        let mut block_live = vec![false; block.instructions.len()];
        for (i_idx, inst) in block.instructions.iter().enumerate() {
            if let Some(id) = inst.result
                && let Some(idx) = val_idx(id)
                && let Some(slot) = def_loc.get_mut(idx)
            {
                *slot = Some((b_idx, i_idx));
            }
            if is_side_effecting(&inst.op) {
                block_live[i_idx] = true;
                worklist.push((b_idx, i_idx));
            }
        }
        live.push(block_live);
    }

    while let Some((b_idx, i_idx)) = worklist.pop() {
        let op = &mut module.blocks[b_idx].instructions[i_idx].op;
        map_uses_in_op(op, &mut |used| {
            if let Some(idx) = val_idx(*used)
                && let Some((def_b, def_i)) = def_loc.get(idx).copied().flatten()
                && !live[def_b][def_i]
            {
                live[def_b][def_i] = true;
                worklist.push((def_b, def_i));
            }
        });
    }

    for (block, block_live) in module.blocks.iter_mut().zip(live) {
        let mut idx = 0usize;
        block.instructions.retain(|_| {
            let keep = block_live.get(idx).is_none_or(|&is_live| is_live);
            idx += 1;
            keep
        });
    }
}
