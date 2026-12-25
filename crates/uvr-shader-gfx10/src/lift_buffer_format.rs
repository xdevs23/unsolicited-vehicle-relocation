// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, BufferFormat, BufferFormatAccess, BufferFormatLayout, BufferNumericFormat,
    FormatRegisterWidth, IrOp, IrType, ResourceRef, ScalarType, ShaderError, ValueId,
};

use crate::buffer_format_op::{BufferFormatDirection, BufferFormatOp};
use crate::lift::LiftContext;
use crate::lift_buffer_format_static::{
    StaticFormat, StaticFormatAccess, emit_static_load, emit_static_store,
};
use crate::lift_dispatch::dispatch_resource;
use crate::lift_mem::{
    BufferArgs, compute_buffer_offset, compute_non_indexed_buffer_offset, is_constant_buffer,
};
use crate::lift_vop_ext::emit_bin;
use crate::lift_vop3_bit_and_cvt::write_vgpr_half16;
use crate::ssa::RegKey;

#[derive(Clone, Copy)]
pub(crate) enum FormatSource {
    BoundView,
    Instruction(StaticFormat),
}

const CONSTANT_BUFFER_FORMAT: StaticFormat = StaticFormat {
    layout: BufferFormatLayout::Rgba32,
    numeric: BufferNumericFormat::Float,
};

impl FormatSource {
    pub(crate) fn from_instruction(format: BufferFormat) -> Option<Self> {
        let (layout, numeric) = format.parts()?;
        Some(Self::Instruction(StaticFormat { layout, numeric }))
    }

    fn for_buffer(self, ctx: &LiftContext<'_>, buffer: ResourceRef) -> Self {
        match self {
            Self::BoundView if is_constant_buffer(ctx, buffer) => {
                Self::Instruction(CONSTANT_BUFFER_FORMAT)
            }
            source => source,
        }
    }

    fn fallback_stride(self, access: BufferFormatAccess) -> u32 {
        match self {
            Self::BoundView => u32::from(access.components) * 4,
            Self::Instruction(format) => format.layout.element_bytes(),
        }
    }
}

pub(crate) fn write_format_register(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vdata: u8,
    index: u8,
    value: ValueId,
    access: BufferFormatAccess,
) {
    let vdst = vdata.wrapping_add(index);
    let is_last = index + 1 == access.register_dwords();
    if is_last && access.leaves_half_register() {
        let mask = ctx.ssa.emit_const(ScalarType::U32, 0xFFFF);
        let low = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, value, mask);
        write_vgpr_half16(ctx, block, vdst, low, false);
    } else {
        ctx.write_vgpr(block, vdst, value);
    }
}

fn emit_bound_view_load(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    buffer: ResourceRef,
    byte_offset: ValueId,
    args: &BufferArgs,
    access: BufferFormatAccess,
) {
    let loaded = ctx.ssa.emit(
        block,
        access.value_type(),
        IrOp::BufferFormatLoad {
            buffer,
            byte_offset,
            access,
            coherent: args.cache.is_coherent(),
        },
    );
    let dwords = access.register_dwords();
    for index in 0..dwords {
        let value = if dwords == 1 {
            loaded
        } else {
            ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::Extract {
                    vector: loaded,
                    index: u32::from(index),
                },
            )
        };
        write_format_register(ctx, block, args.vdata, index, value, access);
    }
}

pub(crate) fn read_format_registers(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vdata: u8,
    access: BufferFormatAccess,
) -> Vec<ValueId> {
    (0..access.register_dwords())
        .map(|index| {
            ctx.ssa
                .read_reg(RegKey::Vgpr(vdata.wrapping_add(index)), block)
        })
        .collect()
}

struct FormatStore {
    registers: Vec<ValueId>,
    predicate: Option<ValueId>,
}

fn emit_bound_view_store(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    buffer: ResourceRef,
    byte_offset: ValueId,
    store: &FormatStore,
    access: BufferFormatAccess,
    coherent: bool,
) {
    let value = match store.registers.as_slice() {
        &[single] => single,
        many => ctx.ssa.emit(
            block,
            access.value_type(),
            IrOp::Construct {
                elements: many.to_vec(),
            },
        ),
    };
    ctx.ssa.emit_void(
        block,
        IrOp::BufferFormatStore {
            buffer,
            byte_offset,
            access,
            value,
            predicate: store.predicate,
            coherent,
        },
    );
}

pub(crate) fn merge_half_registers(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    low: ValueId,
    high: ValueId,
) -> ValueId {
    let shift = ctx.ssa.emit_const(ScalarType::U32, 16);
    let high = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, high, shift);
    emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitOr, low, high)
}

pub(crate) fn split_half_registers(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    registers: &[ValueId],
    access: BufferFormatAccess,
) -> Vec<ValueId> {
    if access.width == FormatRegisterWidth::Dword {
        return registers.to_vec();
    }
    (0..access.components)
        .map(|component| {
            let register = registers[usize::from(component / 2)];
            let (op, operand) = if component % 2 == 0 {
                (BinaryOp::BitAnd, 0xFFFF)
            } else {
                (BinaryOp::ShrLogical, 16)
            };
            let operand = ctx.ssa.emit_const(ScalarType::U32, operand);
            emit_bin(ctx, block, ScalarType::U32, op, register, operand)
        })
        .collect()
}

pub(crate) fn lift_buffer_format(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    op: BufferFormatOp,
    source: FormatSource,
    pc: usize,
) -> Result<(), ShaderError> {
    let access = op.access;
    let resource = ctx.resolve_resource(*cur_block, pc, args.srsrc, 4)?;
    let store = (op.direction == BufferFormatDirection::Store).then(|| FormatStore {
        registers: read_format_registers(ctx, *cur_block, args.vdata, access),
        predicate: ctx.active_lane_predicate(*cur_block),
    });
    let shared_off =
        (!args.idxen).then(|| compute_non_indexed_buffer_offset(ctx, *cur_block, args));
    dispatch_resource(ctx, cur_block, args.srsrc, &resource, |ctx, blk, buffer| {
        let source = source.for_buffer(ctx, buffer);
        let byte_offset = shared_off.unwrap_or_else(|| {
            let stride = resource.index_stride(source.fallback_stride(access));
            compute_buffer_offset(ctx, *blk, args, buffer, stride)
        });
        match (source, &store) {
            (FormatSource::BoundView, None) => {
                emit_bound_view_load(ctx, *blk, buffer, byte_offset, args, access);
            }
            (FormatSource::BoundView, Some(store)) => {
                emit_bound_view_store(
                    ctx,
                    *blk,
                    buffer,
                    byte_offset,
                    store,
                    access,
                    args.cache.is_coherent(),
                );
            }
            (FormatSource::Instruction(format), None) => {
                let target = StaticFormatAccess {
                    buffer,
                    byte_offset,
                    format,
                    access,
                    coherent: args.cache.is_coherent(),
                };
                emit_static_load(ctx, *blk, &target, args.vdata);
            }
            (FormatSource::Instruction(format), Some(store)) => {
                let target = StaticFormatAccess {
                    buffer,
                    byte_offset,
                    format,
                    access,
                    coherent: args.cache.is_coherent(),
                };
                emit_static_store(ctx, *blk, &target, &store.registers, store.predicate);
            }
        }
        Ok(())
    })
}
