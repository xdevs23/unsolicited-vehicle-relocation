// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, IrOp, IrType, ScalarType, SubgroupOp, ValueId};

use crate::lift::LiftContext;
use crate::lift_mem::{DsArgs, add_byte_stride};
use crate::lift_vop_ext::emit_bin;
use crate::ssa::RegKey;

pub fn lift_ds_bpermute(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &DsArgs,
    addr: ValueId,
    offset: u32,
) {
    let byte_index = add_byte_stride(ctx, block, addr, offset);
    let two = ctx.ssa.emit_const(block, ScalarType::U32, 2);
    let raw_lane = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        byte_index,
        two,
    );
    let lane_mask = ctx.ssa.emit_const(
        block,
        ScalarType::U32,
        u64::from(ctx.ssa.wave_size().lanes() - 1),
    );
    let source_lane = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        raw_lane,
        lane_mask,
    );
    let shuffle = |ctx: &mut LiftContext<'_>, value: ValueId, scalar: ScalarType| {
        ctx.ssa.emit(
            block,
            IrType::Scalar(scalar),
            IrOp::Subgroup {
                op: SubgroupOp::Shuffle,
                args: vec![value, source_lane],
            },
        )
    };
    let source = ctx.ssa.read_reg(RegKey::Vgpr(args.data0), block);
    let gathered = shuffle(ctx, source, ScalarType::U32);
    let result = match ctx.active_lane_predicate(block) {
        Some(active) => {
            let source_active = shuffle(ctx, active, ScalarType::Bool);
            let zero = ctx.ssa.emit_const(block, ScalarType::U32, 0);
            ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::Select {
                    cond: source_active,
                    if_true: gathered,
                    if_false: zero,
                },
            )
        }
        None => gathered,
    };
    ctx.write_vgpr(block, args.vdst, result);
}
