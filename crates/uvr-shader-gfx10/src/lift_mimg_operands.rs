// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, FormatRegisterWidth, ImageDim, IrOp, IrType, ScalarType, ShaderError,
    ValueId,
};

use crate::lift::LiftContext;
use crate::lift_buffer_format::{
    merge_half_registers, read_format_registers, split_half_registers, write_format_register,
};
use crate::lift_image::MimgArgs;
use crate::lift_vop_ext::emit_bin;
use crate::mimg_operands::{AddressOperand, AddressRun, mimg_channel_mask};
use crate::ssa::RegKey;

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

pub(crate) fn read_vaddr_scalar(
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

fn read_address_half(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vaddrs: &[u8],
    idx: u8,
    (op, operand): (BinaryOp, u64),
    scalar: ScalarType,
) -> ValueId {
    let raw = read_vaddr_scalar(ctx, block, vaddrs, idx, ScalarType::U32);
    let operand = ctx.ssa.emit_const(ScalarType::U32, operand);
    let bits = emit_bin(ctx, block, ScalarType::U32, op, raw, operand);
    if scalar != ScalarType::F32 {
        return ctx.ensure_scalar(block, bits, scalar);
    }
    widen_half_float(ctx, block, bits)
}

fn widen_half_float(ctx: &mut LiftContext<'_>, block: BlockId, bits: ValueId) -> ValueId {
    let half = ctx.ensure_scalar(block, bits, ScalarType::F16);
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::F32),
        IrOp::Convert { value: half },
    )
}

fn narrow_to_half_float_bits(ctx: &mut LiftContext<'_>, block: BlockId, value: ValueId) -> ValueId {
    let half = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::F16),
        IrOp::Convert { value },
    );
    ctx.ensure_scalar(block, half, ScalarType::U32)
}

pub(crate) fn read_address_operand(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vaddrs: &[u8],
    operand: AddressOperand,
    scalar: ScalarType,
) -> ValueId {
    match operand {
        AddressOperand::Dword(idx) => read_vaddr_scalar(ctx, block, vaddrs, idx, scalar),
        AddressOperand::LowHalf(idx) => {
            let low = (BinaryOp::BitAnd, 0xFFFF);
            read_address_half(ctx, block, vaddrs, idx, low, scalar)
        }
        AddressOperand::HighHalf(idx) => {
            let high = (BinaryOp::ShrLogical, 16);
            read_address_half(ctx, block, vaddrs, idx, high, scalar)
        }
    }
}

pub(crate) fn read_address_vector(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vaddrs: &[u8],
    run: AddressRun,
    scalar: ScalarType,
) -> ValueId {
    let elements: Vec<ValueId> = run
        .operands()
        .map(|operand| read_address_operand(ctx, block, vaddrs, operand, scalar))
        .collect();
    match elements[..] {
        [single] => single,
        _ => emit_vector(ctx, block, run.count, scalar, elements),
    }
}

fn emit_vector(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    lanes: u8,
    scalar: ScalarType,
    elements: Vec<ValueId>,
) -> ValueId {
    ctx.ssa.emit(
        block,
        IrType::Vector { lanes, scalar },
        IrOp::Construct { elements },
    )
}

pub(crate) struct TexelAddress {
    pub(crate) coords: ValueId,
    pub(crate) sample: Option<ValueId>,
    pub(crate) mip: Option<ValueId>,
}

pub(crate) fn read_texel_address(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    dim: ImageDim,
    pc: usize,
) -> Result<TexelAddress, ShaderError> {
    let layout = args.address_layout(dim, pc)?;
    let coords = read_address_vector(ctx, block, args.vaddrs, layout.coords, ScalarType::U32);
    let mut read = |operand: AddressOperand| {
        read_address_operand(ctx, block, args.vaddrs, operand, ScalarType::U32)
    };
    Ok(TexelAddress {
        coords,
        sample: layout.sample_index.map(&mut read),
        mip: layout.level.filter(|_| !dim.is_msaa()).map(read),
    })
}

pub(crate) fn write_image_channels(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    mut read_channel: impl FnMut(&mut LiftContext<'_>, u32) -> ValueId,
) {
    let access = args.data;
    let mask = mimg_channel_mask(args.op, args.dmask);
    let channels: Vec<u32> = (0..4)
        .filter(|channel| (mask >> channel) & 1 != 0)
        .collect();
    let channels_per_register = match access.width {
        FormatRegisterWidth::Dword => 1,
        FormatRegisterWidth::Half => 2,
    };
    for (index, group) in (0u8..).zip(channels.chunks(channels_per_register)) {
        let mut read_register_part = |channel: u32| {
            let value = read_channel(ctx, channel);
            match access.width {
                FormatRegisterWidth::Dword => value,
                FormatRegisterWidth::Half => narrow_to_half_float_bits(ctx, block, value),
            }
        };
        let low = read_register_part(group[0]);
        let value = match group.get(1).copied().map(read_register_part) {
            Some(high) => merge_half_registers(ctx, block, low, high),
            None => low,
        };
        write_format_register(ctx, block, args.vdata, index, value, access);
    }
}

pub(crate) fn write_image_vector(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    vector: ValueId,
    scalar: ScalarType,
) {
    write_image_channels(ctx, block, args, |ctx, index| {
        ctx.ssa.emit(
            block,
            IrType::Scalar(scalar),
            IrOp::Extract { vector, index },
        )
    });
}

pub(crate) fn read_image_store_value(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
) -> ValueId {
    let access = args.data;
    let registers = read_format_registers(ctx, block, args.vdata, access);
    let mut components = split_half_registers(ctx, block, &registers, access).into_iter();
    let elements = (0..4)
        .map(|channel| {
            let enabled = (args.dmask >> channel) & 1 != 0;
            match enabled.then(|| components.next()).flatten() {
                Some(bits) if access.width == FormatRegisterWidth::Half => {
                    widen_half_float(ctx, block, bits)
                }
                Some(bits) => ctx.ensure_scalar(block, bits, ScalarType::F32),
                None => ctx.ssa.emit_const(ScalarType::F32, 0),
            }
        })
        .collect();
    emit_vector(ctx, block, 4, ScalarType::F32, elements)
}
