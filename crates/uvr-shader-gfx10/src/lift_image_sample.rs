// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod, IrOp, IrType,
    SamplerRef, ScalarType, ShaderError, ShaderStage, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_dispatch::dispatch_bindings;
use crate::lift_image::{
    MimgArgs, build_coord_vector, read_vaddr_scalar, unpack_dmask_to_vgprs, vaddr_reg_at,
};
use crate::ssa::RegKey;

pub enum SamplerChoices {
    Fixed(SamplerRef),
    Table(Vec<u32>),
}

fn dispatch_texture_and_sampler(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture_bindings: &[u32],
    sampler_choices: &SamplerChoices,
    mut emit_pair: impl FnMut(&mut LiftContext<'_>, BlockId, u32, SamplerRef) -> Result<(), ShaderError>,
) -> Result<(), ShaderError> {
    dispatch_bindings(
        ctx,
        cur_block,
        args.srsrc,
        texture_bindings,
        |ctx, blk, texture_binding| match sampler_choices {
            SamplerChoices::Fixed(sampler) => emit_pair(ctx, *blk, texture_binding, *sampler),
            SamplerChoices::Table(sampler_bindings) => dispatch_bindings(
                ctx,
                blk,
                args.ssamp,
                sampler_bindings,
                |ctx, s_blk, sampler_slot| {
                    emit_pair(
                        ctx,
                        *s_blk,
                        texture_binding,
                        SamplerRef::Binding(sampler_slot),
                    )
                },
            ),
        },
    )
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
    dim: ImageDim,
) -> Option<ImageConstOffset> {
    if matches!(
        dim,
        ImageDim::Cube | ImageDim::D2Msaa | ImageDim::D2MsaaArray
    ) {
        return None;
    }
    let reg = vaddr_reg_at(vaddrs, 0);
    let val = ctx.ssa.read_reg(RegKey::Vgpr(reg), block);
    let bits = ctx.ssa.const_bits(val)?;
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    let raw = u32::from_le_bytes([b0, b1, b2, b3]);
    let ox = sign_extend_6(raw);
    let oy = sign_extend_6(raw >> 8);
    let oz = sign_extend_6(raw >> 16);
    match dim {
        ImageDim::D1 | ImageDim::D1Array if (-8..=7).contains(&ox) => {
            Some(ImageConstOffset::D1(ox))
        }
        ImageDim::D2 | ImageDim::D2Array if (-8..=7).contains(&ox) && (-8..=7).contains(&oy) => {
            Some(ImageConstOffset::D2([ox, oy]))
        }
        ImageDim::D3
            if (-8..=7).contains(&ox) && (-8..=7).contains(&oy) && (-8..=7).contains(&oz) =>
        {
            Some(ImageConstOffset::D3([ox, oy, oz]))
        }
        _ => None,
    }
}

fn sign_extend_6_ir(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    raw_i32: ValueId,
    left_shift_bits: u64,
    right_shift: ValueId,
) -> ValueId {
    let i32_ty = IrType::Scalar(ScalarType::I32);
    let left_shift = ctx.ssa.emit_const(ScalarType::I32, left_shift_bits);
    let shifted = ctx.ssa.emit(
        block,
        i32_ty,
        IrOp::Binary {
            op: BinaryOp::Shl,
            lhs: raw_i32,
            rhs: left_shift,
        },
    );
    ctx.ssa.emit(
        block,
        i32_ty,
        IrOp::Binary {
            op: BinaryOp::ShrArith,
            lhs: shifted,
            rhs: right_shift,
        },
    )
}

fn lift_dynamic_gather_offset(ctx: &mut LiftContext<'_>, block: BlockId, vaddrs: &[u8]) -> ValueId {
    let raw_i32 = read_vaddr_scalar(ctx, block, vaddrs, 0, ScalarType::I32);
    let c26 = ctx.ssa.emit_const(ScalarType::I32, 26);
    let ox = sign_extend_6_ir(ctx, block, raw_i32, 26, c26);
    let oy = sign_extend_6_ir(ctx, block, raw_i32, 18, c26);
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
        4 => Ok(ImageSampleLod::Explicit(read_vaddr_scalar(
            ctx,
            block,
            args.vaddrs,
            layout.coord_end,
            ScalarType::F32,
        ))),
        5 | 6 => {
            if ctx.container.stage != ShaderStage::Fragment {
                return Err(ShaderError::UnsupportedInstruction {
                    opcode: u32::from(args.op),
                    offset: pc,
                });
            }
            Ok(ImageSampleLod::Bias(read_vaddr_scalar(
                ctx,
                block,
                args.vaddrs,
                u8::from(layout.has_offset),
                ScalarType::F32,
            )))
        }
        2 | 3 => {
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
        7 => Ok(ImageSampleLod::Explicit(
            ctx.ssa.emit_const(ScalarType::F32, 0),
        )),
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

fn resolve_sample_offsets(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    dim: ImageDim,
    is_gather: bool,
    has_offset: bool,
    pc: usize,
) -> Result<(Option<ImageConstOffset>, ImageOffset), ShaderError> {
    if !has_offset {
        return Ok((None, ImageOffset::None));
    }
    if is_gather {
        if let Some(ImageConstOffset::D2(off)) = const_sample_offset(ctx, block, args.vaddrs, dim) {
            Ok((None, ImageOffset::Const(off)))
        } else if matches!(dim, ImageDim::D2 | ImageDim::D2Array) {
            Ok((
                None,
                ImageOffset::Dynamic(lift_dynamic_gather_offset(ctx, block, args.vaddrs)),
            ))
        } else {
            Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            })
        }
    } else if let Some(off) = const_sample_offset(ctx, block, args.vaddrs, dim) {
        Ok((Some(off), ImageOffset::None))
    } else {
        Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        })
    }
}

#[derive(Clone, Copy)]
struct GatherOperands {
    dim: ImageDim,
    coords: ValueId,
    dref: Option<ValueId>,
    offset: ImageOffset,
}

fn emit_mimg_gather(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture_bindings: &[u32],
    sampler_choices: &SamplerChoices,
    gather: GatherOperands,
) -> Result<(), ShaderError> {
    let component = if args.dmask == 0 {
        0
    } else {
        args.dmask.trailing_zeros().min(3)
    };
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    dispatch_texture_and_sampler(
        ctx,
        cur_block,
        args,
        texture_bindings,
        sampler_choices,
        |ctx, blk, texture_binding, sampler| {
            let gathered = ctx.ssa.emit(
                blk,
                vec4_f32,
                IrOp::ImageGather {
                    texture_binding,
                    sampler,
                    dim: gather.dim,
                    coords: gather.coords,
                    component,
                    dref: gather.dref,
                    offset: gather.offset,
                },
            );
            unpack_dmask_to_vgprs(ctx, blk, gathered, 0xF, args.vdata, ScalarType::F32);
            Ok(())
        },
    )
}

pub fn lift_mimg_sample_or_gather(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture_bindings: &[u32],
    sampler_choices: &SamplerChoices,
    dim: ImageDim,
    pc: usize,
) -> Result<(), ShaderError> {
    let is_gather = args.op >= 0x40;
    let sub = args.op & 0x07;
    let gather_dim_ok = matches!(dim, ImageDim::D2 | ImageDim::D2Array | ImageDim::Cube);
    if dim.is_msaa() || (is_gather && (matches!(sub, 1 | 2 | 3 | 5 | 6) || !gather_dim_ok)) {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    }
    let coord_lanes = dim.coord_lanes();
    let has_offset = (args.op & 0x10) != 0;
    let has_compare = (args.op & 0x08) != 0;
    let has_bias = matches!(sub, 5 | 6);
    let has_derivs = !is_gather && matches!(sub, 2 | 3);
    let (sample_offset, gather_offset) =
        resolve_sample_offsets(ctx, *cur_block, args, dim, is_gather, has_offset, pc)?;
    let dref = has_compare.then(|| {
        read_vaddr_scalar(
            ctx,
            *cur_block,
            args.vaddrs,
            u8::from(has_offset) + u8::from(has_bias),
            ScalarType::F32,
        )
    });
    let grad_dims = dim.grad_lanes();
    let deriv_start = u8::from(has_offset) + u8::from(has_bias) + u8::from(has_compare);
    let coord_start = deriv_start + if has_derivs { 2 * grad_dims } else { 0 };
    let coords = build_coord_vector(
        ctx,
        *cur_block,
        args.vaddrs,
        coord_start,
        coord_lanes,
        ScalarType::F32,
    );
    if is_gather {
        return emit_mimg_gather(
            ctx,
            cur_block,
            args,
            texture_bindings,
            sampler_choices,
            GatherOperands {
                dim,
                coords,
                dref,
                offset: gather_offset,
            },
        );
    }
    let layout = SampleLayout {
        sub,
        has_offset,
        deriv_start,
        grad_dims,
        coord_end: coord_start.wrapping_add(coord_lanes),
    };
    let lod = resolve_sample_lod(ctx, *cur_block, args, &layout, pc)?;
    let min_lod = matches!(sub, 1 | 3 | 6).then(|| {
        read_vaddr_scalar(
            ctx,
            *cur_block,
            args.vaddrs,
            layout.coord_end,
            ScalarType::F32,
        )
    });
    let dref_present = dref.is_some();
    dispatch_texture_and_sampler(
        ctx,
        cur_block,
        args,
        texture_bindings,
        sampler_choices,
        |ctx, blk, texture_binding, sampler| {
            emit_sample_result(
                ctx,
                blk,
                args,
                dref_present,
                IrOp::ImageSample {
                    texture_binding,
                    sampler,
                    dim,
                    coords,
                    lod,
                    dref,
                    const_offset: sample_offset,
                    min_lod,
                },
            );
            Ok(())
        },
    )
}

pub fn lift_mimg_get_lod(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture_bindings: &[u32],
    sampler_choices: &SamplerChoices,
    dim: ImageDim,
    pc: usize,
) -> Result<(), ShaderError> {
    if dim.is_msaa() || ctx.container.stage != ShaderStage::Fragment {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    }
    let coords = build_coord_vector(
        ctx,
        *cur_block,
        args.vaddrs,
        0,
        dim.grad_lanes(),
        ScalarType::F32,
    );
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let vec_f32 = |lanes| IrType::Vector {
        lanes,
        scalar: ScalarType::F32,
    };
    dispatch_texture_and_sampler(
        ctx,
        cur_block,
        args,
        texture_bindings,
        sampler_choices,
        |ctx, blk, texture_binding, sampler| {
            let lod_vec2 = ctx.ssa.emit(
                blk,
                vec_f32(2),
                IrOp::ImageQueryLod {
                    texture_binding,
                    sampler,
                    dim,
                    coords,
                },
            );
            let lod_x = ctx.ssa.emit(
                blk,
                f32_ty,
                IrOp::Extract {
                    vector: lod_vec2,
                    index: 0,
                },
            );
            let lod_y = ctx.ssa.emit(
                blk,
                f32_ty,
                IrOp::Extract {
                    vector: lod_vec2,
                    index: 1,
                },
            );
            let zero = ctx.ssa.emit_const(ScalarType::F32, 0);
            let vec4 = ctx.ssa.emit(
                blk,
                vec_f32(4),
                IrOp::Construct {
                    elements: vec![lod_x, lod_y, zero, zero],
                },
            );
            unpack_dmask_to_vgprs(ctx, blk, vec4, args.dmask, args.vdata, ScalarType::F32);
            Ok(())
        },
    )
}
