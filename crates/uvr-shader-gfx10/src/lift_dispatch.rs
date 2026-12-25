// SPDX-License-Identifier: MIT

use rustc_hash::FxHashMap;
use uvr_shader_core::{
    BlockId, ComparePredicate, IndexUniformity, IrOp, IrType, ResourceRef, ScalarType, ShaderError,
    ValueId,
};

use crate::lift::LiftContext;
use crate::lift_bindings::ResourceChoices;
use crate::ssa::RegKey;

#[derive(Default)]
pub struct BlockCseCache {
    pub active_lane: Option<(Option<ValueId>, Option<ValueId>, ValueId)>,
    pair_to_u64: FxHashMap<(ValueId, ValueId), ValueId>,
    u64_to_pair: FxHashMap<ValueId, (ValueId, ValueId)>,
    bitcasts: FxHashMap<(ValueId, IrType), ValueId>,
}

impl BlockCseCache {
    pub fn clear(&mut self) {
        self.active_lane = None;
        self.pair_to_u64.clear();
        self.u64_to_pair.clear();
        self.bitcasts.clear();
    }

    #[must_use]
    pub fn get_pair_u64(&self, lo: ValueId, hi: ValueId) -> Option<ValueId> {
        self.pair_to_u64.get(&(lo, hi)).copied()
    }

    pub fn record_pair_u64(&mut self, lo: ValueId, hi: ValueId, packed: ValueId) {
        self.pair_to_u64.extend([((lo, hi), packed)]);
    }

    #[must_use]
    pub fn get_u64_pair(&self, val: ValueId) -> Option<(ValueId, ValueId)> {
        self.u64_to_pair.get(&val).copied()
    }

    pub fn record_u64_pair(&mut self, val: ValueId, pair: (ValueId, ValueId)) {
        self.u64_to_pair.extend([(val, pair)]);
    }

    #[must_use]
    pub fn get_bitcast(&self, val: ValueId, ty: IrType) -> Option<ValueId> {
        self.bitcasts.get(&(val, ty)).copied()
    }

    pub fn record_bitcast(&mut self, val: ValueId, ty: IrType, result: ValueId) {
        self.bitcasts.extend([((val, ty), result)]);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ActiveLoopHeader {
    pub(crate) header_block: BlockId,
    pub(crate) merge_block: BlockId,
    pub(crate) continue_block: BlockId,
    pub(crate) split_done: bool,
    pub(crate) synthetic_continue: Option<BlockId>,
}

pub(crate) fn ensure_loop_header_pre_split(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
) -> Result<(), ShaderError> {
    let Some(lh) = ctx.active_loop_header else {
        return Ok(());
    };
    if lh.split_done || *cur_block != lh.header_block {
        return Ok(());
    }
    let body_blk = ctx.ssa.alloc_block(vec![*cur_block], true)?;
    let (actual_cont, synthetic_continue) = if lh.continue_block == lh.header_block {
        let cont = ctx.ssa.alloc_block(Vec::new(), false)?;
        (cont, Some(cont))
    } else {
        (lh.continue_block, None)
    };
    ctx.ssa.emit_void(
        *cur_block,
        IrOp::LoopMerge {
            merge_block: lh.merge_block,
            continue_block: actual_cont,
        },
    );
    ctx.ssa
        .emit_void(*cur_block, IrOp::Branch { target: body_blk });
    ctx.active_loop_header = Some(ActiveLoopHeader {
        split_done: true,
        synthetic_continue,
        ..lh
    });
    *cur_block = body_blk;
    ctx.cse_cache.clear();
    Ok(())
}

fn dispatch_chain(
    ctx: &mut LiftContext<'_>,
    header: BlockId,
    selector: ValueId,
    bindings: &[u32],
    emit_arm: &mut impl FnMut(&mut LiftContext<'_>, &mut BlockId, u32) -> Result<(), ShaderError>,
) -> Result<BlockId, ShaderError> {
    let Some((&first, rest)) = bindings.split_first() else {
        return Ok(header);
    };
    if rest.is_empty() {
        let mut arm_block = header;
        emit_arm(ctx, &mut arm_block, first)?;
        return Ok(arm_block);
    }
    let target_const = ctx.ssa.emit_const(ScalarType::U32, u64::from(first));
    let cond = ctx.ssa.emit(
        header,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Compare {
            predicate: ComparePredicate::Eq,
            lhs: selector,
            rhs: target_const,
        },
    );
    ctx.image_descriptor_words.record_selector_compare(cond);
    let true_arm = ctx.ssa.alloc_block(vec![header], true)?;
    let false_entry = ctx.ssa.alloc_block(vec![header], true)?;
    let merge_blk = ctx.ssa.alloc_block(Vec::new(), false)?;
    ctx.ssa.emit_void(
        header,
        IrOp::BranchConditional {
            cond,
            true_target: true_arm,
            false_target: false_entry,
            merge_block: Some(merge_blk),
        },
    );

    ctx.cse_cache.clear();
    let mut true_exit = true_arm;
    emit_arm(ctx, &mut true_exit, first)?;
    ctx.ssa
        .emit_void(true_exit, IrOp::Branch { target: merge_blk });

    ctx.cse_cache.clear();
    let false_exit = dispatch_chain(ctx, false_entry, selector, rest, emit_arm)?;
    ctx.ssa
        .emit_void(false_exit, IrOp::Branch { target: merge_blk });

    ctx.ssa
        .set_block_preds(merge_blk, vec![true_exit, false_exit]);
    ctx.ssa.seal_block(merge_blk);
    ctx.cse_cache.clear();
    Ok(merge_blk)
}

pub(crate) fn dispatch_bindings(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    selector_sgpr: u8,
    bindings: &[u32],
    mut emit_arm: impl FnMut(&mut LiftContext<'_>, &mut BlockId, u32) -> Result<(), ShaderError>,
) -> Result<(), ShaderError> {
    if let [single] = bindings {
        return emit_arm(ctx, cur_block, *single);
    }
    if bindings.is_empty() {
        return Ok(());
    }
    ensure_loop_header_pre_split(ctx, cur_block)?;
    let selector = ctx.ssa.read_reg(RegKey::Sgpr(selector_sgpr), *cur_block);
    *cur_block = dispatch_chain(ctx, *cur_block, selector, bindings, &mut emit_arm)?;
    Ok(())
}

pub(crate) fn dispatch_resource(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    selector_sgpr: u8,
    choices: &ResourceChoices,
    mut emit_arm: impl FnMut(&mut LiftContext<'_>, &mut BlockId, ResourceRef) -> Result<(), ShaderError>,
) -> Result<(), ShaderError> {
    match choices {
        ResourceChoices::Heap(index) => emit_arm(
            ctx,
            cur_block,
            ResourceRef::Heap {
                index: *index,
                uniformity: IndexUniformity::NonUniform,
            },
        ),
        ResourceChoices::RootDescriptor(binding) => {
            emit_arm(ctx, cur_block, ResourceRef::Binding(*binding))
        }
        ResourceChoices::Bindings(bindings) => dispatch_bindings(
            ctx,
            cur_block,
            selector_sgpr,
            bindings,
            |ctx, blk, binding| emit_arm(ctx, blk, ResourceRef::Binding(binding)),
        ),
    }
}
