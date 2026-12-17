// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ImageOffset, ImageSampleLod, IrOp, IrType, ScalarType, ShaderError,
    ShaderStage, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_atomic::lift_mimg_atomic;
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

const fn coord_count_for_dim(dim: u8) -> u8 {
    match dim {
        0 => 1,
        1 | 4 => 2,
        2 | 3 | 5 | 6 => 3,
        _ => 4,
    }
}

const fn grad_dims_for_dim(dim: u8) -> u8 {
    match dim {
        0 | 4 => 1,
        2 => 3,
        _ => 2,
    }
}

fn vaddr_reg_at(vaddrs: &[u8], idx: u8) -> u8 {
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

fn sign_extend_6(raw: u32) -> i32 {
    let [byte, ..] = (raw & 0x3F).to_le_bytes();
    let shifted = i8::from_le_bytes([byte]) << 2;
    i32::from(shifted >> 2)
}

fn const_sample_offset(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vaddrs: &[u8],
    coord_lanes: u8,
) -> Option<[i32; 2]> {
    if coord_lanes != 2 {
        return None;
    }
    let reg = vaddr_reg_at(vaddrs, 0);
    let val = ctx.ssa.read_reg(RegKey::Vgpr(reg), block);
    let bits = ctx.ssa.const_bits(val)?;
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    let raw = u32::from_le_bytes([b0, b1, b2, b3]);
    let ox = sign_extend_6(raw);
    let oy = sign_extend_6(raw >> 8);
    if (-8..=7).contains(&ox) && (-8..=7).contains(&oy) {
        Some([ox, oy])
    } else {
        None
    }
}

fn lift_dynamic_gather_offset(ctx: &mut LiftContext<'_>, block: BlockId, vaddrs: &[u8]) -> ValueId {
    let reg = vaddr_reg_at(vaddrs, 0);
    let raw = ctx.ssa.read_reg(RegKey::Vgpr(reg), block);
    let raw_i32 = ctx.ensure_scalar(block, raw, ScalarType::I32);
    let i32_ty = IrType::Scalar(ScalarType::I32);
    let c18 = ctx.ssa.emit_const(block, ScalarType::I32, 18);
    let c26 = ctx.ssa.emit_const(block, ScalarType::I32, 26);
    let x_shifted = ctx.ssa.emit(
        block,
        i32_ty,
        IrOp::Binary {
            op: BinaryOp::Shl,
            lhs: raw_i32,
            rhs: c26,
        },
    );
    let ox = ctx.ssa.emit(
        block,
        i32_ty,
        IrOp::Binary {
            op: BinaryOp::ShrArith,
            lhs: x_shifted,
            rhs: c26,
        },
    );
    let y_shifted = ctx.ssa.emit(
        block,
        i32_ty,
        IrOp::Binary {
            op: BinaryOp::Shl,
            lhs: raw_i32,
            rhs: c18,
        },
    );
    let oy = ctx.ssa.emit(
        block,
        i32_ty,
        IrOp::Binary {
            op: BinaryOp::ShrArith,
            lhs: y_shifted,
            rhs: c26,
        },
    );
    ctx.ssa.emit(
        block,
        IrType::Vector {
            lanes: 2,
            scalar: ScalarType::I32,
        },
        IrOp::Construct {
            elements: vec![ox, oy],
        },
    )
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
        let reg = vaddr_reg_at(vaddrs, start_idx.wrapping_add(idx));
        let raw = ctx.ssa.read_reg(RegKey::Vgpr(reg), block);
        elems.push(ctx.ensure_scalar(block, raw, scalar));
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

fn unpack_dmask_to_vgprs(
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

struct SampleLayout {
    sub: u8,
    has_offset: bool,
    deriv_start: u8,
    grad_dims: u8,
    coord_end: u8,
}

fn resolve_sample_lod(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    layout: &SampleLayout,
    pc: usize,
) -> Result<ImageSampleLod, ShaderError> {
    match layout.sub {
        4 => {
            let lod_reg = vaddr_reg_at(args.vaddrs, layout.coord_end);
            let raw = ctx.ssa.read_reg(RegKey::Vgpr(lod_reg), block);
            Ok(ImageSampleLod::Explicit(ctx.ensure_scalar(
                block,
                raw,
                ScalarType::F32,
            )))
        }
        5 => {
            if ctx.container.stage != ShaderStage::Fragment {
                return Err(ShaderError::UnsupportedInstruction {
                    opcode: u32::from(args.op),
                    offset: pc,
                });
            }
            let bias_reg = vaddr_reg_at(args.vaddrs, u8::from(layout.has_offset));
            let raw = ctx.ssa.read_reg(RegKey::Vgpr(bias_reg), block);
            Ok(ImageSampleLod::Bias(ctx.ensure_scalar(
                block,
                raw,
                ScalarType::F32,
            )))
        }
        2 => {
            let dx = build_coord_vector(
                ctx,
                block,
                args.vaddrs,
                layout.deriv_start,
                layout.grad_dims,
                ScalarType::F32,
            );
            let dy = build_coord_vector(
                ctx,
                block,
                args.vaddrs,
                layout.deriv_start.wrapping_add(layout.grad_dims),
                layout.grad_dims,
                ScalarType::F32,
            );
            Ok(ImageSampleLod::Grad { dx, dy })
        }
        7 => Ok(ImageSampleLod::Explicit(ctx.ssa.emit_const(
            block,
            ScalarType::F32,
            0,
        ))),
        _ => Ok(ImageSampleLod::Implicit),
    }
}

fn emit_sample_result(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    dref_present: bool,
    op: IrOp,
) {
    if dref_present {
        let sampled = ctx.ssa.emit(block, IrType::Scalar(ScalarType::F32), op);
        let mut dst_idx = 0u8;
        for comp in 0..4u32 {
            if ((args.dmask >> comp) & 1) != 0 {
                ctx.write_vgpr(block, args.vdata.wrapping_add(dst_idx), sampled);
                dst_idx += 1;
            }
        }
    } else {
        let vec4_f32 = IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        };
        let sampled = ctx.ssa.emit(block, vec4_f32, op);
        unpack_dmask_to_vgprs(ctx, block, sampled, args.dmask, args.vdata, ScalarType::F32);
    }
}

fn lift_mimg_sample_or_gather(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    texture_binding: u32,
    sampler_binding: u32,
    coord_lanes: u8,
    pc: usize,
) -> Result<(), ShaderError> {
    let is_gather = args.op >= 0x40;
    let sub = args.op & 0x07;
    if matches!(sub, 1 | 3 | 6) || (is_gather && (sub == 2 || coord_lanes != 2)) {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    }
    let has_offset = (args.op & 0x10) != 0;
    let has_compare = (args.op & 0x08) != 0;
    let has_bias = sub == 5;
    let has_derivs = !is_gather && sub == 2;
    let (sample_offset, gather_offset) = if has_offset {
        if let Some(off) = const_sample_offset(ctx, block, args.vaddrs, coord_lanes) {
            (Some(off), ImageOffset::Const(off))
        } else if is_gather {
            (
                None,
                ImageOffset::Dynamic(lift_dynamic_gather_offset(ctx, block, args.vaddrs)),
            )
        } else {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    } else {
        (None, ImageOffset::None)
    };
    let dref = if has_compare {
        let dref_reg = vaddr_reg_at(args.vaddrs, u8::from(has_offset) + u8::from(has_bias));
        let raw = ctx.ssa.read_reg(RegKey::Vgpr(dref_reg), block);
        Some(ctx.ensure_scalar(block, raw, ScalarType::F32))
    } else {
        None
    };
    let grad_dims = grad_dims_for_dim(args.dim);
    let deriv_start = u8::from(has_offset) + u8::from(has_bias) + u8::from(has_compare);
    let coord_start = deriv_start + if has_derivs { 2 * grad_dims } else { 0 };
    let coords = build_coord_vector(
        ctx,
        block,
        args.vaddrs,
        coord_start,
        coord_lanes,
        ScalarType::F32,
    );
    if is_gather {
        let component = if args.dmask == 0 {
            0
        } else {
            args.dmask.trailing_zeros().min(3)
        };
        let vec4_f32 = IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        };
        let gathered = ctx.ssa.emit(
            block,
            vec4_f32,
            IrOp::ImageGather {
                texture_binding,
                sampler_binding,
                coords,
                component,
                dref,
                offset: gather_offset,
            },
        );
        unpack_dmask_to_vgprs(ctx, block, gathered, 0xF, args.vdata, ScalarType::F32);
        return Ok(());
    }
    let layout = SampleLayout {
        sub,
        has_offset,
        deriv_start,
        grad_dims,
        coord_end: coord_start.wrapping_add(coord_lanes),
    };
    let lod = resolve_sample_lod(ctx, block, args, &layout, pc)?;
    let dref_present = dref.is_some();
    emit_sample_result(
        ctx,
        block,
        args,
        dref_present,
        IrOp::ImageSample {
            texture_binding,
            sampler_binding,
            coords,
            lod,
            dref,
            const_offset: sample_offset,
        },
    );
    Ok(())
}

pub fn lift_mimg(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<(), ShaderError> {
    let texture_binding = ctx.resolve_descriptor_slot(args.srsrc);
    let sampler_binding = ctx.resolve_descriptor_slot(args.ssamp);
    let coord_lanes = coord_count_for_dim(args.dim);
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };

    match args.op {
        0x00 | 0x01 | 0x80 => {
            let coords =
                build_coord_vector(ctx, block, args.vaddrs, 0, coord_lanes, ScalarType::U32);
            let loaded = ctx.ssa.emit(
                block,
                vec4_f32,
                IrOp::ImageLoad {
                    texture_binding,
                    coords,
                },
            );
            unpack_dmask_to_vgprs(ctx, block, loaded, args.dmask, args.vdata, ScalarType::F32);
        }
        0x0E => {
            let lod_reg = vaddr_reg_at(args.vaddrs, 0);
            let lod_raw = ctx.ssa.read_reg(RegKey::Vgpr(lod_reg), block);
            let lod = ctx.ensure_scalar(block, lod_raw, ScalarType::U32);
            let resinfo_ty = IrType::Vector {
                lanes: 4,
                scalar: ScalarType::U32,
            };
            let queried = ctx.ssa.emit(
                block,
                resinfo_ty,
                IrOp::ImageQuerySize {
                    texture_binding,
                    lod,
                    dim_lanes: coord_lanes.clamp(1, 3),
                },
            );
            unpack_dmask_to_vgprs(ctx, block, queried, args.dmask, args.vdata, ScalarType::U32);
        }
        0x08 | 0x09 => {
            let coords =
                build_coord_vector(ctx, block, args.vaddrs, 0, coord_lanes, ScalarType::U32);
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
                    coords,
                    value,
                    predicate,
                },
            );
        }
        0x0F..=0x1C => {
            lift_mimg_atomic(ctx, block, args, texture_binding, coord_lanes, pc)?;
        }
        0x20..=0x5F => {
            lift_mimg_sample_or_gather(
                ctx,
                block,
                args,
                texture_binding,
                sampler_binding,
                coord_lanes,
                pc,
            )?;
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
