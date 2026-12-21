// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, ImageDim, IndexUniformity, IrOp, IrType, SamplerRef, ScalarType, ShaderError, ValueId,
};

use crate::decoder::Gfx10InstKind;
use crate::descriptor_track::mimg_srsrc_dwords;
use crate::lift::LiftContext;
use crate::lift_atomic::lift_mimg_atomic;
use crate::lift_bvh::lift_mimg_bvh_intersect_ray;
use crate::lift_dispatch::dispatch_bindings;
use crate::lift_image_sample::{SamplerChoices, lift_mimg_get_lod, lift_mimg_sample_or_gather};
use crate::opcodes::{MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY};
use crate::ssa::RegKey;

pub struct MimgArgs<'a> {
    pub op: u8,
    pub dmask: u8,
    pub dim: u8,
    pub vdata: u8,
    pub vaddrs: &'a [u8],
    pub srsrc: u8,
    pub ssamp: u8,
    pub r128: bool,
    pub glc: bool,
    pub a16: bool,
}

impl<'a> MimgArgs<'a> {
    #[must_use]
    pub fn from_inst(inst: &'a Gfx10InstKind) -> Option<Self> {
        let Gfx10InstKind::Mimg {
            op,
            dmask,
            dim,
            vdata,
            vaddrs,
            srsrc,
            ssamp,
            r128,
            glc,
            a16,
            ..
        } = inst
        else {
            return None;
        };
        Some(Self {
            op: *op,
            dmask: *dmask,
            dim: *dim,
            vdata: *vdata,
            vaddrs,
            srsrc: *srsrc,
            ssamp: *ssamp,
            r128: *r128,
            glc: *glc,
            a16: *a16,
        })
    }
}

const fn image_dim_from_mimg(dim: u8) -> ImageDim {
    match dim & 0x7 {
        0 => ImageDim::D1,
        1 => ImageDim::D2,
        2 => ImageDim::D3,
        4 => ImageDim::D1Array,
        3 | 5 => ImageDim::D2Array,
        6 => ImageDim::D2Msaa,
        _ => ImageDim::D2MsaaArray,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResourceHeapImageAccess {
    Sampled,
    Storage,
}

const IMAGE_DIM_FALLBACK_COUNT: u32 = 7;

const fn image_dim_fallback_offset(dim: ImageDim) -> u32 {
    match dim {
        ImageDim::D1 => 0,
        ImageDim::D2 => 1,
        ImageDim::D3 => 2,
        ImageDim::D1Array => 3,
        ImageDim::Cube | ImageDim::D2Array => 4,
        ImageDim::D2Msaa => 5,
        ImageDim::D2MsaaArray => 6,
    }
}

const fn resource_heap_image_fallback_group(access: ResourceHeapImageAccess, dim: ImageDim) -> u32 {
    let access_base = match access {
        ResourceHeapImageAccess::Sampled => 1,
        ResourceHeapImageAccess::Storage => 1 + IMAGE_DIM_FALLBACK_COUNT,
    };
    access_base + image_dim_fallback_offset(dim)
}

pub fn vaddr_reg_at(vaddrs: &[u8], idx: u8) -> u8 {
    let base_reg = vaddrs.first().copied().unwrap_or(0);
    if vaddrs.len() > 1 {
        vaddrs
            .get(usize::from(idx))
            .copied()
            .unwrap_or_else(|| base_reg.wrapping_add(idx))
    } else {
        base_reg.wrapping_add(idx)
    }
}

pub fn read_vaddr_scalar(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vaddrs: &[u8],
    idx: u8,
    scalar: ScalarType,
) -> ValueId {
    let raw = ctx
        .ssa
        .read_reg(RegKey::Vgpr(vaddr_reg_at(vaddrs, idx)), block);
    ctx.ensure_scalar(block, raw, scalar)
}

pub fn build_coord_vector(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vaddrs: &[u8],
    start_idx: u8,
    count: u8,
    scalar: ScalarType,
) -> ValueId {
    let mut elems = Vec::with_capacity(usize::from(count));
    for idx in 0..count {
        elems.push(read_vaddr_scalar(
            ctx,
            block,
            vaddrs,
            start_idx.wrapping_add(idx),
            scalar,
        ));
    }
    if count == 1 {
        elems[0]
    } else {
        ctx.ssa.emit(
            block,
            IrType::Vector {
                lanes: count,
                scalar,
            },
            IrOp::Construct { elements: elems },
        )
    }
}

pub fn build_coord_and_sample(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vaddrs: &[u8],
    dim: ImageDim,
) -> (ValueId, Option<ValueId>) {
    let coord_lanes = dim.coord_lanes();
    let coords = build_coord_vector(ctx, block, vaddrs, 0, coord_lanes, ScalarType::U32);
    let sample = dim
        .is_msaa()
        .then(|| read_vaddr_scalar(ctx, block, vaddrs, coord_lanes, ScalarType::U32));
    (coords, sample)
}

pub fn unpack_dmask_to_vgprs(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vec4: ValueId,
    dmask: u8,
    base_vdata: u8,
    scalar: ScalarType,
) {
    let mut dst_idx = 0u8;
    for comp in 0..4u32 {
        if ((dmask >> comp) & 1) != 0 {
            let elem = ctx.ssa.emit(
                block,
                IrType::Scalar(scalar),
                IrOp::Extract {
                    vector: vec4,
                    index: comp,
                },
            );
            ctx.write_vgpr(block, base_vdata.wrapping_add(dst_idx), elem);
            dst_idx += 1;
        }
    }
}

fn lift_mimg_load(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture_bindings: &[u32],
    dim: ImageDim,
) -> Result<(), ShaderError> {
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let (coords, sample) = build_coord_and_sample(ctx, *cur_block, args.vaddrs, dim);
    dispatch_bindings(
        ctx,
        cur_block,
        args.srsrc,
        texture_bindings,
        |ctx, blk, texture_binding| {
            let loaded = ctx.ssa.emit(
                *blk,
                vec4_f32,
                IrOp::ImageLoad {
                    texture_binding,
                    dim,
                    coords,
                    sample,
                },
            );
            unpack_dmask_to_vgprs(ctx, *blk, loaded, args.dmask, args.vdata, ScalarType::F32);
            Ok(())
        },
    )
}

fn lift_mimg_store(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture_bindings: &[u32],
    dim: ImageDim,
) -> Result<(), ShaderError> {
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let (coords, sample) = build_coord_and_sample(ctx, *cur_block, args.vaddrs, dim);
    let mut elems = Vec::with_capacity(4);
    for lane in 0..4u8 {
        let v = ctx
            .ssa
            .read_reg(RegKey::Vgpr(args.vdata.wrapping_add(lane)), *cur_block);
        elems.push(ctx.ensure_scalar(*cur_block, v, ScalarType::F32));
    }
    let value = ctx
        .ssa
        .emit(*cur_block, vec4_f32, IrOp::Construct { elements: elems });
    let predicate = ctx.active_lane_predicate(*cur_block);
    dispatch_bindings(
        ctx,
        cur_block,
        args.srsrc,
        texture_bindings,
        |ctx, blk, texture_binding| {
            ctx.ssa.emit_void(
                *blk,
                IrOp::ImageStore {
                    texture_binding,
                    dim,
                    coords,
                    sample,
                    value,
                    predicate,
                },
            );
            Ok(())
        },
    )
}

pub fn lift_mimg(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<(), ShaderError> {
    let srsrc_dwords = mimg_srsrc_dwords(args.op, args.r128);
    let dim = image_dim_from_mimg(args.dim);
    let resolve = |ctx: &LiftContext<'_>, access: ResourceHeapImageAccess| {
        ctx.resolve_descriptor_slots_in_group(
            pc,
            args.srsrc,
            srsrc_dwords,
            resource_heap_image_fallback_group(access, dim),
        )
    };

    match args.op {
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY | MIMG_OP_IMAGE_BVH64_INTERSECT_RAY => {
            let bvh_bindings = ctx.resolve_descriptor_slots(pc, args.srsrc, srsrc_dwords)?;
            lift_mimg_bvh_intersect_ray(ctx, cur_block, args, &bvh_bindings)?;
        }
        0x00 | 0x01 | 0x80 => {
            let texture_bindings = resolve(ctx, ResourceHeapImageAccess::Sampled)?;
            lift_mimg_load(ctx, cur_block, args, &texture_bindings, dim)?;
        }
        0x0E => {
            let texture_bindings = resolve(ctx, ResourceHeapImageAccess::Sampled)?;
            let lod = read_vaddr_scalar(ctx, *cur_block, args.vaddrs, 0, ScalarType::U32);
            let resinfo_ty = IrType::Vector {
                lanes: 4,
                scalar: ScalarType::U32,
            };
            dispatch_bindings(
                ctx,
                cur_block,
                args.srsrc,
                &texture_bindings,
                |ctx, blk, texture_binding| {
                    let queried = ctx.ssa.emit(
                        *blk,
                        resinfo_ty,
                        IrOp::ImageQuerySize {
                            texture_binding,
                            dim,
                            lod,
                        },
                    );
                    unpack_dmask_to_vgprs(
                        ctx,
                        *blk,
                        queried,
                        args.dmask,
                        args.vdata,
                        ScalarType::U32,
                    );
                    Ok(())
                },
            )?;
        }
        0x08 | 0x09 => {
            let texture_bindings = resolve(ctx, ResourceHeapImageAccess::Storage)?;
            lift_mimg_store(ctx, cur_block, args, &texture_bindings, dim)?;
        }
        0x0F..=0x1C => {
            let texture_bindings = resolve(ctx, ResourceHeapImageAccess::Storage)?;
            lift_mimg_atomic(ctx, cur_block, args, &texture_bindings, dim, pc)?;
        }
        0x20..=0x60 => {
            let texture_bindings = resolve(ctx, ResourceHeapImageAccess::Sampled)?;
            let cfg_block = ctx.cur_cfg_block;
            let sampler = if let Some(slot) = ctx.inline_samplers.resolve_for_op(cfg_block, pc) {
                SamplerChoices::Fixed(SamplerRef::Binding(slot))
            } else if ctx.descriptor_flow.is_sampler_heap_mimg(cfg_block, pc) {
                let index = ctx.ssa.read_reg(RegKey::Sgpr(args.ssamp), *cur_block);
                SamplerChoices::Fixed(SamplerRef::Heap {
                    index,
                    uniformity: IndexUniformity::NonUniform,
                })
            } else {
                SamplerChoices::Table(ctx.resolve_sampler_slots(pc, args.ssamp)?)
            };
            if args.op == 0x60 {
                lift_mimg_get_lod(ctx, cur_block, args, &texture_bindings, &sampler, dim, pc)?;
            } else {
                lift_mimg_sample_or_gather(
                    ctx,
                    cur_block,
                    args,
                    &texture_bindings,
                    &sampler,
                    dim,
                    pc,
                )?;
            }
        }
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    }
    Ok(())
}
