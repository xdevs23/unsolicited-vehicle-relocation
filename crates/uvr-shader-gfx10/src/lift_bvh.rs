// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, ShaderError, SubgroupOp,
    ValueId, WaveSize,
};

use crate::lift::LiftContext;
use crate::lift_bvh_intersect::{BvhEmit, INVALID_NODE_ID, RayInputs, Vec3};
use crate::lift_bvh_node::{
    BoxHitOrder, BvhBase, BvhNode, NODE_TYPE_MASK, read_fetched_bvh_order,
    read_inline_bvh_descriptor, unresolved_bvh_descriptor,
};
use crate::lift_dispatch::{dispatch_resource, ensure_loop_header_pre_split};
use crate::lift_image::MimgArgs;
use crate::lift_mimg_operands::read_vaddr_scalar;
use crate::lift_vop_ext::emit_cmp;
use crate::opcodes::MIMG_OP_IMAGE_BVH64_INTERSECT_RAY;

const BVH_DESCRIPTOR_DWORDS: u8 = 4;
const NODE_TYPE_BOX16: u64 = 4;
const NODE_TYPE_BOX32: u64 = 5;

fn read_ray_inputs(ctx: &mut LiftContext<'_>, block: BlockId, args: &MimgArgs<'_>) -> RayInputs {
    let node_ptr_lo = read_vaddr_scalar(ctx, block, args.vaddrs, 0, ScalarType::U32);
    let node_ptr_hi = (args.op == MIMG_OP_IMAGE_BVH64_INTERSECT_RAY)
        .then(|| read_vaddr_scalar(ctx, block, args.vaddrs, 1, ScalarType::U32));
    let base = if node_ptr_hi.is_some() { 2u8 } else { 1u8 };
    let extent = read_vaddr_scalar(ctx, block, args.vaddrs, base, ScalarType::F32);
    let read_vec3 = |ctx: &mut LiftContext<'_>, start: u8| -> Vec3 {
        [
            read_vaddr_scalar(ctx, block, args.vaddrs, start, ScalarType::F32),
            read_vaddr_scalar(ctx, block, args.vaddrs, start + 1, ScalarType::F32),
            read_vaddr_scalar(ctx, block, args.vaddrs, start + 2, ScalarType::F32),
        ]
    };
    let origin = read_vec3(ctx, base + 1);
    let (dir, inv_dir) = if args.a16 {
        let w0 = read_vaddr_scalar(ctx, block, args.vaddrs, base + 4, ScalarType::U32);
        let w1 = read_vaddr_scalar(ctx, block, args.vaddrs, base + 5, ScalarType::U32);
        let w2 = read_vaddr_scalar(ctx, block, args.vaddrs, base + 6, ScalarType::U32);
        let mut emit = BvhEmit {
            ctx,
            block,
            coherent: args.cache.is_coherent(),
        };
        let (dx, dy) = emit.unpack_f16x2(w0);
        let (dz, ix) = emit.unpack_f16x2(w1);
        let (iy, iz) = emit.unpack_f16x2(w2);
        ([dx, dy, dz], [ix, iy, iz])
    } else {
        (read_vec3(ctx, base + 4), read_vec3(ctx, base + 7))
    };
    RayInputs {
        node_ptr_lo,
        node_ptr_hi,
        extent,
        origin,
        dir,
        inv_dir,
    }
}

fn branch_u32x4(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    cond: ValueId,
    emit_true: impl FnOnce(&mut LiftContext<'_>, &mut BlockId) -> Result<[ValueId; 4], ShaderError>,
    emit_false: impl FnOnce(&mut LiftContext<'_>, &mut BlockId) -> Result<[ValueId; 4], ShaderError>,
) -> Result<[ValueId; 4], ShaderError> {
    let header = *cur_block;
    let true_entry = ctx.ssa.alloc_block(vec![header], true)?;
    let false_entry = ctx.ssa.alloc_block(vec![header], true)?;
    let merge_blk = ctx.ssa.alloc_block(Vec::new(), false)?;
    ctx.ssa.emit_void(
        header,
        IrOp::BranchConditional {
            cond,
            true_target: true_entry,
            false_target: false_entry,
            merge_block: Some(merge_blk),
        },
    );

    ctx.cse_cache.clear();
    let mut true_exit = true_entry;
    let true_vals = emit_true(ctx, &mut true_exit)?;
    ctx.ssa
        .emit_void(true_exit, IrOp::Branch { target: merge_blk });

    ctx.cse_cache.clear();
    let mut false_exit = false_entry;
    let false_vals = emit_false(ctx, &mut false_exit)?;
    ctx.ssa
        .emit_void(false_exit, IrOp::Branch { target: merge_blk });

    ctx.ssa
        .set_block_preds(merge_blk, vec![true_exit, false_exit]);
    ctx.ssa.seal_block(merge_blk);
    ctx.cse_cache.clear();

    let u32_ty = IrType::Scalar(ScalarType::U32);
    let merged = std::array::from_fn(|comp| {
        ctx.ssa.emit(
            merge_blk,
            u32_ty,
            IrOp::Phi {
                incoming: vec![(true_exit, true_vals[comp]), (false_exit, false_vals[comp])],
            },
        )
    });
    *cur_block = merge_blk;
    Ok(merged)
}

fn emit_wave64_guarded_stage(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    lane_cond: ValueId,
    node: BvhNode,
    coherent: bool,
    acc: [ValueId; 4],
    eval_stage: impl FnOnce(&mut BvhEmit<'_, '_>, BvhNode) -> [ValueId; 4],
) -> Result<[ValueId; 4], ShaderError> {
    let ballot = ctx.ssa.emit(
        *cur_block,
        IrType::Scalar(ScalarType::U64),
        IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            args: vec![lane_cond],
        },
    );
    let zero64 = ctx.ssa.emit_const(ScalarType::U64, 0);
    let any_lane = emit_cmp(ctx, *cur_block, ComparePredicate::Ne, ballot, zero64);
    branch_u32x4(
        ctx,
        cur_block,
        any_lane,
        |ctx, blk| {
            let mut emit = BvhEmit {
                ctx,
                block: *blk,
                coherent,
            };
            let lane_node = emit.node_in_active_lanes(node, lane_cond);
            let vals = eval_stage(&mut emit, lane_node);
            Ok(emit.sel_u32x4(lane_cond, vals, acc))
        },
        |_, _| Ok(acc),
    )
}

fn emit_bvh_node_test(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    base: BvhBase,
    order: BoxHitOrder,
    ray: &RayInputs,
    coherent: bool,
) -> Result<[ValueId; 4], ShaderError> {
    ensure_loop_header_pre_split(ctx, cur_block)?;
    let (node_type, node, is_tri, is_box16, is_box32) = {
        let mut emit = BvhEmit {
            ctx,
            block: *cur_block,
            coherent,
        };
        let type_mask = emit.const_u32(NODE_TYPE_MASK);
        let node_type = emit.ubin(BinaryOp::BitAnd, ray.node_ptr_lo, type_mask);
        let node = emit.locate_node(base, ray);
        let box16_ty = emit.const_u32(NODE_TYPE_BOX16);
        let box32_ty = emit.const_u32(NODE_TYPE_BOX32);
        (
            node_type,
            node,
            emit.cmp(ComparePredicate::Lt, node_type, box16_ty),
            emit.cmp(ComparePredicate::Eq, node_type, box16_ty),
            emit.cmp(ComparePredicate::Eq, node_type, box32_ty),
        )
    };

    if ctx.ssa.wave_size() == WaveSize::Wave64 {
        let invalid = ctx.ssa.emit_const(ScalarType::U32, INVALID_NODE_ID);
        let acc = [invalid; 4];
        let acc =
            emit_wave64_guarded_stage(ctx, cur_block, is_tri, node, coherent, acc, |e, node| {
                e.intersect_triangle(node, node_type, ray)
            })?;
        let acc =
            emit_wave64_guarded_stage(ctx, cur_block, is_box16, node, coherent, acc, |e, node| {
                e.intersect_box16(node, order, ray)
            })?;
        return emit_wave64_guarded_stage(
            ctx,
            cur_block,
            is_box32,
            node,
            coherent,
            acc,
            |e, node| e.intersect_box32(node, order, ray),
        );
    }

    branch_u32x4(
        ctx,
        cur_block,
        is_tri,
        |ctx, blk| {
            let mut emit = BvhEmit {
                ctx,
                block: *blk,
                coherent,
            };
            Ok(emit.intersect_triangle(node, node_type, ray))
        },
        |ctx, blk| {
            branch_u32x4(
                ctx,
                blk,
                is_box16,
                |ctx, b16| {
                    let mut emit = BvhEmit {
                        ctx,
                        block: *b16,
                        coherent,
                    };
                    Ok(emit.intersect_box16(node, order, ray))
                },
                |ctx, after| {
                    branch_u32x4(
                        ctx,
                        after,
                        is_box32,
                        |ctx, b32| {
                            let mut emit = BvhEmit {
                                ctx,
                                block: *b32,
                                coherent,
                            };
                            Ok(emit.intersect_box32(node, order, ray))
                        },
                        |ctx, _| Ok([ctx.ssa.emit_const(ScalarType::U32, INVALID_NODE_ID); 4]),
                    )
                },
            )
        },
    )
}

fn write_bvh_results(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    results: [ValueId; 4],
) {
    let mut dst_idx = 0u8;
    for (comp, &val) in results.iter().enumerate() {
        if ((args.dmask >> comp) & 1) != 0 {
            ctx.write_vgpr(block, args.vdata.wrapping_add(dst_idx), val);
            dst_idx = dst_idx.wrapping_add(1);
        }
    }
}

pub fn lift_mimg_bvh_intersect_ray(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<(), ShaderError> {
    let coherent = args.cache.is_coherent();
    if let Some(inline) = read_inline_bvh_descriptor(ctx, *cur_block, args, pc)? {
        let ray = read_ray_inputs(ctx, *cur_block, args);
        let results =
            emit_bvh_node_test(ctx, cur_block, inline.base, inline.order, &ray, coherent)?;
        write_bvh_results(ctx, *cur_block, args, results);
        return Ok(());
    }
    let Some(buffer_choices) =
        ctx.resolve_resource_if_known(*cur_block, pc, args.srsrc, BVH_DESCRIPTOR_DWORDS)?
    else {
        return Err(unresolved_bvh_descriptor(*cur_block, pc, args.srsrc));
    };
    let order = read_fetched_bvh_order(ctx, *cur_block, args, pc)?;
    let ray = read_ray_inputs(ctx, *cur_block, args);
    dispatch_resource(
        ctx,
        cur_block,
        args.srsrc,
        &buffer_choices,
        |ctx, blk, buffer| {
            let results =
                emit_bvh_node_test(ctx, blk, BvhBase::Buffer(buffer), order, &ray, coherent)?;
            write_bvh_results(ctx, *blk, args, results);
            Ok(())
        },
    )
}
