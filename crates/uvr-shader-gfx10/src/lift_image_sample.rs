// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod, IrOp, IrType,
    ResourceRef, SamplerRef, ScalarType, ShaderError, ShaderStage, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_bindings::ResourceChoices;
use crate::lift_dispatch::{dispatch_bindings, dispatch_resource};
use crate::lift_image::MimgArgs;
use crate::lift_image_gather_level::{GatherLevelOperands, emit_mimg_gather_level};
use crate::lift_mimg_operands::{
    read_address_operand, read_address_vector, write_image_channels, write_image_vector,
};
use crate::mimg_operands::MimgAddressLayout;

pub enum SamplerChoices {
    Fixed(SamplerRef),
    Table(Vec<u32>),
}

pub(crate) fn dispatch_texture_and_sampler(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture: &ResourceChoices,
    sampler_choices: &SamplerChoices,
    mut emit_pair: impl FnMut(
        &mut LiftContext<'_>,
        BlockId,
        ResourceRef,
        SamplerRef,
    ) -> Result<(), ShaderError>,
) -> Result<(), ShaderError> {
    dispatch_resource(
        ctx,
        cur_block,
        args.srsrc,
        texture,
        |ctx, blk, texture| match sampler_choices {
            SamplerChoices::Fixed(sampler) => emit_pair(ctx, *blk, texture, *sampler),
            SamplerChoices::Table(sampler_bindings) => dispatch_bindings(
                ctx,
                blk,
                args.ssamp,
                sampler_bindings,
                |ctx, s_blk, sampler_slot| {
                    emit_pair(ctx, *s_blk, texture, SamplerRef::Binding(sampler_slot))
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
    ctx: &LiftContext<'_>,
    packed: ValueId,
    dim: ImageDim,
) -> Option<ImageConstOffset> {
    if matches!(
        dim,
        ImageDim::Cube | ImageDim::D2Msaa | ImageDim::D2MsaaArray
    ) {
        return None;
    }
    let bits = ctx.ssa.const_bits(packed)?;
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

fn lift_dynamic_gather_offset(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    packed: ValueId,
) -> ValueId {
    let raw_i32 = ctx.ensure_scalar(block, packed, ScalarType::I32);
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

fn resolve_sample_lod(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    layout: &MimgAddressLayout,
    pc: usize,
) -> Result<ImageSampleLod, ShaderError> {
    let scalar = ScalarType::F32;
    if let Some(bias) = layout.bias {
        if ctx.container.stage != ShaderStage::Fragment {
            return Err(args.unsupported(pc));
        }
        let bias = read_address_operand(ctx, block, args.vaddrs, bias, scalar);
        return Ok(ImageSampleLod::Bias(bias));
    }
    if let Some(gradients) = layout.gradients {
        let [dx, dy] =
            gradients.map(|run| read_address_vector(ctx, block, args.vaddrs, run, scalar));
        return Ok(ImageSampleLod::Grad { dx, dy });
    }
    Ok(match (args.op & 0x07, layout.level) {
        (4, Some(level)) => {
            ImageSampleLod::Explicit(read_address_operand(ctx, block, args.vaddrs, level, scalar))
        }
        (7, _) => ImageSampleLod::Explicit(ctx.ssa.emit_const(scalar, 0)),
        _ => ImageSampleLod::Implicit,
    })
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
        write_image_channels(ctx, block, args, |_, _| sampled);
    } else {
        let vec4_f32 = IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        };
        let sampled = ctx.ssa.emit(block, vec4_f32, op);
        write_image_vector(ctx, block, args, sampled, ScalarType::F32);
    }
}

fn resolve_sample_offsets(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    layout: &MimgAddressLayout,
    dim: ImageDim,
    is_gather: bool,
    pc: usize,
) -> Result<(Option<ImageConstOffset>, ImageOffset), ShaderError> {
    let Some(offset) = layout.offset else {
        return Ok((None, ImageOffset::None));
    };
    let packed = read_address_operand(ctx, block, args.vaddrs, offset, ScalarType::U32);
    match const_sample_offset(ctx, packed, dim) {
        Some(ImageConstOffset::D2(off)) if is_gather => Ok((None, ImageOffset::Const(off))),
        _ if is_gather && matches!(dim, ImageDim::D2 | ImageDim::D2Array) => {
            let dynamic = lift_dynamic_gather_offset(ctx, block, packed);
            Ok((None, ImageOffset::Dynamic(dynamic)))
        }
        Some(off) if !is_gather => Ok((Some(off), ImageOffset::None)),
        _ => Err(args.unsupported(pc)),
    }
}

fn gathered_component(args: &MimgArgs<'_>) -> u32 {
    if args.dmask == 0 {
        0
    } else {
        args.dmask.trailing_zeros().min(3)
    }
}

const fn gather_operands_are_supported(args: &MimgArgs<'_>, layout: &MimgAddressLayout) -> bool {
    let is_cube = args.dim & 0x7 == 3;
    let samples_level = args.op & 0x07 == 4;
    if args.flags.unorm
        || args.flags.tfe
        || args.flags.lwe
        || layout.bias.is_some()
        || layout.gradients.is_some()
    {
        return false;
    }
    if samples_level {
        layout.level.is_some() && layout.compare.is_none() && !is_cube
    } else {
        layout.level.is_none()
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
    texture: &ResourceChoices,
    sampler_choices: &SamplerChoices,
    gather: GatherOperands,
) -> Result<(), ShaderError> {
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    dispatch_texture_and_sampler(
        ctx,
        cur_block,
        args,
        texture,
        sampler_choices,
        |ctx, blk, texture, sampler| {
            let gathered = ctx.ssa.emit(
                blk,
                vec4_f32,
                IrOp::ImageGather {
                    texture,
                    sampler,
                    dim: gather.dim,
                    coords: gather.coords,
                    component: gathered_component(args),
                    dref: gather.dref,
                    offset: gather.offset,
                },
            );
            write_image_vector(ctx, blk, args, gathered, ScalarType::F32);
            Ok(())
        },
    )
}

pub fn lift_mimg_sample_or_gather(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture: &ResourceChoices,
    sampler_choices: &SamplerChoices,
    dim: ImageDim,
    pc: usize,
) -> Result<(), ShaderError> {
    let is_gather = args.op >= 0x40;
    let sub = args.op & 0x07;
    let gather_dim_ok = matches!(dim, ImageDim::D2 | ImageDim::D2Array | ImageDim::Cube);
    if dim.is_msaa() || (is_gather && !gather_dim_ok) {
        return Err(args.unsupported(pc));
    }
    let layout = args.address_layout(dim, pc)?;
    if is_gather && !gather_operands_are_supported(args, &layout) {
        return Err(args.unsupported(pc));
    }
    let (sample_offset, gather_offset) =
        resolve_sample_offsets(ctx, *cur_block, args, &layout, dim, is_gather, pc)?;
    let dref = layout.compare.map(|compare| {
        read_address_operand(ctx, *cur_block, args.vaddrs, compare, ScalarType::F32)
    });
    let coords = read_address_vector(ctx, *cur_block, args.vaddrs, layout.coords, ScalarType::F32);
    if is_gather {
        if let Some(level) = layout.level {
            let level = read_address_operand(ctx, *cur_block, args.vaddrs, level, ScalarType::F32);
            return emit_mimg_gather_level(
                ctx,
                cur_block,
                args,
                texture,
                sampler_choices,
                GatherLevelOperands {
                    dim,
                    coords,
                    offset: gather_offset,
                    level,
                    component: gathered_component(args),
                },
            );
        }
        return emit_mimg_gather(
            ctx,
            cur_block,
            args,
            texture,
            sampler_choices,
            GatherOperands {
                dim,
                coords,
                dref,
                offset: gather_offset,
            },
        );
    }
    let lod = resolve_sample_lod(ctx, *cur_block, args, &layout, pc)?;
    let min_lod = layout
        .level
        .filter(|_| sub != 4)
        .map(|clamp| read_address_operand(ctx, *cur_block, args.vaddrs, clamp, ScalarType::F32));
    let dref_present = dref.is_some();
    dispatch_texture_and_sampler(
        ctx,
        cur_block,
        args,
        texture,
        sampler_choices,
        |ctx, blk, texture, sampler| {
            emit_sample_result(
                ctx,
                blk,
                args,
                dref_present,
                IrOp::ImageSample {
                    texture,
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
    texture: &ResourceChoices,
    sampler_choices: &SamplerChoices,
    dim: ImageDim,
    pc: usize,
) -> Result<(), ShaderError> {
    if dim.is_msaa() || ctx.container.stage != ShaderStage::Fragment {
        return Err(args.unsupported(pc));
    }
    let run = args
        .address_layout(dim, pc)?
        .coords
        .leading(dim.grad_lanes());
    let coords = read_address_vector(ctx, *cur_block, args.vaddrs, run, ScalarType::F32);
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let vec_f32 = |lanes| IrType::Vector {
        lanes,
        scalar: ScalarType::F32,
    };
    dispatch_texture_and_sampler(
        ctx,
        cur_block,
        args,
        texture,
        sampler_choices,
        |ctx, blk, texture, sampler| {
            let lod_vec2 = ctx.ssa.emit(
                blk,
                vec_f32(2),
                IrOp::ImageQueryLod {
                    texture,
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
            write_image_vector(ctx, blk, args, vec4, ScalarType::F32);
            Ok(())
        },
    )
}
