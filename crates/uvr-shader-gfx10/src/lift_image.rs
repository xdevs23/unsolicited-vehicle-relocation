// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, BuiltInKind, IrOp, IrType, ScalarType, ShaderError, ShaderStage, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::ssa::RegKey;

pub struct MimgArgs<'a> {
    pub op: u8,
    pub dmask: u8,
    pub dim: u8,
    pub vdata: u8,
    pub vaddrs: &'a [u8],
    pub srsrc: u8,
    pub ssamp: u8,
}

pub struct ExpArgs {
    pub en: u8,
    pub target: u8,
    pub compr: bool,
    pub done: bool,
    pub vm: bool,
    pub vsrc: [u8; 4],
}

const fn coord_count_for_dim(dim: u8) -> u8 {
    match dim {
        0 => 1,
        1 | 4 => 2,
        2 | 3 | 5 | 6 => 3,
        _ => 4,
    }
}

fn build_coord_vector(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vaddrs: &[u8],
    count: u8,
    scalar: ScalarType,
) -> ValueId {
    let mut elems = Vec::with_capacity(usize::from(count));
    let base_reg = vaddrs.first().copied().unwrap_or(0);
    for idx in 0..count {
        let reg = if vaddrs.len() > 1 {
            vaddrs
                .get(usize::from(idx))
                .copied()
                .unwrap_or_else(|| base_reg.wrapping_add(idx))
        } else {
            base_reg.wrapping_add(idx)
        };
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
) {
    let mut dst_idx = 0u8;
    for comp in 0..4u32 {
        if ((dmask >> comp) & 1) != 0 {
            let elem = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::F32),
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
    let sampler_binding = ctx.resolve_descriptor_slot(args.ssamp);
    let coord_lanes = coord_count_for_dim(args.dim);
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };

    match args.op {
        0x00 | 0x01 | 0x80 => {
            let coords = build_coord_vector(ctx, block, args.vaddrs, coord_lanes, ScalarType::U32);
            let loaded = ctx.ssa.emit(
                block,
                vec4_f32,
                IrOp::ImageLoad {
                    texture_binding,
                    coords,
                },
            );
            unpack_dmask_to_vgprs(ctx, block, loaded, args.dmask, args.vdata);
        }
        0x08 | 0x09 => {
            let coords = build_coord_vector(ctx, block, args.vaddrs, coord_lanes, ScalarType::U32);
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
        0x20 | 0x21 | 0x22 | 0x24 | 0x25 | 0x27 => {
            let coords = build_coord_vector(ctx, block, args.vaddrs, coord_lanes, ScalarType::F32);
            let lod = if args.op == 0x24 || args.op == 0x25 {
                let lod_reg = args
                    .vaddrs
                    .get(usize::from(coord_lanes))
                    .copied()
                    .unwrap_or_else(|| {
                        args.vaddrs
                            .first()
                            .copied()
                            .unwrap_or(0)
                            .wrapping_add(coord_lanes)
                    });
                let raw = ctx.ssa.read_reg(RegKey::Vgpr(lod_reg), block);
                Some(ctx.ensure_scalar(block, raw, ScalarType::F32))
            } else if args.op == 0x27 {
                Some(ctx.ssa.emit_const(block, ScalarType::F32, 0))
            } else {
                None
            };
            let sampled = ctx.ssa.emit(
                block,
                vec4_f32,
                IrOp::ImageSample {
                    texture_binding,
                    sampler_binding,
                    coords,
                    lod,
                },
            );
            unpack_dmask_to_vgprs(ctx, block, sampled, args.dmask, args.vdata);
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

pub fn lift_vintrp(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    vdst: u8,
    attr: u8,
    attr_chan: u8,
) {
    if op == 0 {
        return;
    }
    let location = ctx.resolve_fragment_attr_location(attr);
    let interpolation = ctx.interpolant_mode(location);
    let vec4 = ctx.ssa.emit(
        block,
        IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        },
        IrOp::LoadInput {
            location,
            interpolation,
        },
    );
    let val = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::F32),
        IrOp::Extract {
            vector: vec4,
            index: u32::from(attr_chan),
        },
    );
    ctx.write_vgpr(block, vdst, val);
}

fn build_exp_vec4(ctx: &mut LiftContext<'_>, block: BlockId, args: &ExpArgs) -> ValueId {
    let mut elements = Vec::with_capacity(4);
    if args.compr {
        let vec2_f16 = IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F16,
        };
        for pair in 0..2usize {
            let pair_mask = (args.en >> (pair * 2)) & 0x3;
            if pair_mask != 0 {
                let raw = ctx.ssa.read_reg(RegKey::Vgpr(args.vsrc[pair]), block);
                let unpacked = ctx.ssa.emit(block, vec2_f16, IrOp::Bitcast { value: raw });
                for sub in 0..2u32 {
                    let elem = if (pair_mask & (1 << sub)) != 0 {
                        let half = ctx.ssa.emit(
                            block,
                            IrType::Scalar(ScalarType::F16),
                            IrOp::Extract {
                                vector: unpacked,
                                index: sub,
                            },
                        );
                        ctx.ssa.emit(
                            block,
                            IrType::Scalar(ScalarType::F32),
                            IrOp::Convert { value: half },
                        )
                    } else {
                        ctx.ssa.emit_const(block, ScalarType::F32, 0)
                    };
                    elements.push(elem);
                }
            } else {
                elements.push(ctx.ssa.emit_const(block, ScalarType::F32, 0));
                elements.push(ctx.ssa.emit_const(block, ScalarType::F32, 0));
            }
        }
    } else {
        for lane in 0..4usize {
            let elem = if ((args.en >> lane) & 1) != 0 {
                let raw = ctx.ssa.read_reg(RegKey::Vgpr(args.vsrc[lane]), block);
                ctx.ensure_scalar(block, raw, ScalarType::F32)
            } else {
                ctx.ssa.emit_const(block, ScalarType::F32, 0)
            };
            elements.push(elem);
        }
    }
    ctx.ssa.emit(
        block,
        IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        },
        IrOp::Construct { elements },
    )
}

pub fn lift_exp(ctx: &mut LiftContext<'_>, block: BlockId, args: &ExpArgs) {
    let predicate = ctx.active_lane_predicate(block);
    if ctx.container.stage == ShaderStage::Fragment
        && args.vm
        && args.done
        && let Some(active) = predicate
    {
        let inactive = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::Bool),
            IrOp::Unary {
                op: UnaryOp::Not,
                value: active,
            },
        );
        ctx.ssa.emit_void(
            block,
            IrOp::Demote {
                predicate: Some(inactive),
            },
        );
    }
    if args.target == 9 {
        return;
    }
    let vec4 = build_exp_vec4(ctx, block, args);

    match args.target {
        0..=7 | 13..=15 => {
            ctx.ssa.emit_void(
                block,
                IrOp::StoreOutput {
                    location: u32::from(args.target),
                    value: vec4,
                    predicate,
                },
            );
        }
        12 => {
            ctx.ssa.emit_void(
                block,
                IrOp::StoreBuiltIn {
                    kind: BuiltInKind::Position,
                    value: vec4,
                    predicate,
                },
            );
        }
        32..=63 => {
            ctx.ssa.emit_void(
                block,
                IrOp::StoreOutput {
                    location: u32::from(args.target - 32),
                    value: vec4,
                    predicate,
                },
            );
        }
        _ => {}
    }
}
