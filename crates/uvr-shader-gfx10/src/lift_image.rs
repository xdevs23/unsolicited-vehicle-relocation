// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, ImageDim, IndexUniformity, IrOp, IrType, SamplerRef, ScalarType, ShaderError, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_atomic::lift_mimg_atomic;
use crate::lift_image_sample::lift_mimg_sample_or_gather;
use crate::ssa::RegKey;

pub struct MimgArgs<'a> {
    pub op: u8,
    pub dmask: u8,
    pub dim: u8,
    pub vdata: u8,
    pub vaddrs: &'a [u8],
    pub srsrc: u8,
    pub ssamp: u8,
    pub glc: bool,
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

pub fn lift_mimg(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<(), ShaderError> {
    let texture_binding = ctx.resolve_descriptor_slot(args.srsrc);
    let dim = image_dim_from_mimg(args.dim);
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };

    match args.op {
        0x00 | 0x01 | 0x80 => {
            let (coords, sample) = build_coord_and_sample(ctx, block, args.vaddrs, dim);
            let loaded = ctx.ssa.emit(
                block,
                vec4_f32,
                IrOp::ImageLoad {
                    texture_binding,
                    dim,
                    coords,
                    sample,
                },
            );
            unpack_dmask_to_vgprs(ctx, block, loaded, args.dmask, args.vdata, ScalarType::F32);
        }
        0x0E => {
            let lod = read_vaddr_scalar(ctx, block, args.vaddrs, 0, ScalarType::U32);
            let resinfo_ty = IrType::Vector {
                lanes: 4,
                scalar: ScalarType::U32,
            };
            let queried = ctx.ssa.emit(
                block,
                resinfo_ty,
                IrOp::ImageQuerySize {
                    texture_binding,
                    dim,
                    lod,
                },
            );
            unpack_dmask_to_vgprs(ctx, block, queried, args.dmask, args.vdata, ScalarType::U32);
        }
        0x08 | 0x09 => {
            let (coords, sample) = build_coord_and_sample(ctx, block, args.vaddrs, dim);
            let mut elems = Vec::with_capacity(4);
            for lane in 0..4u8 {
                let v = ctx
                    .ssa
                    .read_reg(RegKey::Vgpr(args.vdata.wrapping_add(lane)), block);
                elems.push(ctx.ensure_scalar(block, v, ScalarType::F32));
            }
            let value = ctx
                .ssa
                .emit(block, vec4_f32, IrOp::Construct { elements: elems });
            let predicate = ctx.active_lane_predicate(block);
            ctx.ssa.emit_void(
                block,
                IrOp::ImageStore {
                    texture_binding,
                    dim,
                    coords,
                    sample,
                    value,
                    predicate,
                },
            );
        }
        0x0F..=0x1C => {
            lift_mimg_atomic(ctx, block, args, texture_binding, dim, pc)?;
        }
        0x20..=0x5F => {
            let sampler = if let Some(slot) = ctx.inline_samplers.resolve_for_op(block, pc) {
                SamplerRef::Binding(slot)
            } else if ctx.descriptor_flow.is_sampler_heap_mimg(block, pc) {
                let index = ctx.ssa.read_reg(RegKey::Sgpr(args.ssamp), block);
                SamplerRef::Heap {
                    index,
                    uniformity: IndexUniformity::NonUniform,
                }
            } else {
                SamplerRef::Binding(ctx.resolve_descriptor_slot(args.ssamp))
            };
            lift_mimg_sample_or_gather(ctx, block, args, texture_binding, sampler, dim, pc)?;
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
