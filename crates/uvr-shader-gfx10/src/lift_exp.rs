// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, BuiltInKind, IrOp, IrType, ScalarType, ShaderStage, UnaryOp, ValueId,
};

use crate::decoder::{VintrpF16Args, VintrpF16Op};
use crate::lift::LiftContext;
use crate::lift_vop3_bit_and_cvt::write_vgpr_half16;
use crate::ssa::RegKey;

pub struct ExpArgs {
    pub en: u8,
    pub target: u8,
    pub compr: bool,
    pub done: bool,
    pub vm: bool,
    pub vsrc: [u8; 4],
}

fn load_fragment_attr_vec4(ctx: &mut LiftContext<'_>, block: BlockId, attr: u8) -> ValueId {
    let location = ctx.resolve_fragment_attr_location(attr);
    let interpolation = ctx.interpolant_mode(location);
    ctx.ssa.emit(
        block,
        IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        },
        IrOp::LoadInput {
            location,
            interpolation,
        },
    )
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
    let vec4 = load_fragment_attr_vec4(ctx, block, attr);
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

pub fn lift_vintrp_f16(ctx: &mut LiftContext<'_>, block: BlockId, args: VintrpF16Args) {
    if args.op != VintrpF16Op::P2 {
        return;
    }
    let vec4 = load_fragment_attr_vec4(ctx, block, args.attr);
    let f16_val = if args.attr_chan < 2 {
        let index = u32::from(args.attr_chan) * 2 + u32::from(args.high);
        let f32_val = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::F32),
            IrOp::Extract {
                vector: vec4,
                index,
            },
        );
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::F16),
            IrOp::Convert { value: f32_val },
        )
    } else {
        let f32_val = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::F32),
            IrOp::Extract {
                vector: vec4,
                index: u32::from(args.attr_chan),
            },
        );
        let raw_u32 = ctx.ensure_scalar(block, f32_val, ScalarType::U32);
        let vec2_f16 = IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F16,
        };
        let pair = ctx.emit_bitcast(block, vec2_f16, raw_u32);
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::F16),
            IrOp::Extract {
                vector: pair,
                index: u32::from(args.high),
            },
        )
    };
    let out = ctx.apply_output_mods(block, f16_val, ScalarType::F16, args.omod, args.clamp);
    let out_u32 = ctx.ensure_scalar(block, out, ScalarType::U32);
    write_vgpr_half16(ctx, block, args.vdst, out_u32, args.dst_hi);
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
                        ctx.ssa.emit_const(ScalarType::F32, 0)
                    };
                    elements.push(elem);
                }
            } else {
                elements.push(ctx.ssa.emit_const(ScalarType::F32, 0));
                elements.push(ctx.ssa.emit_const(ScalarType::F32, 0));
            }
        }
    } else {
        for lane in 0..4usize {
            let elem = if ((args.en >> lane) & 1) != 0 {
                let raw = ctx.ssa.read_reg(RegKey::Vgpr(args.vsrc[lane]), block);
                ctx.ensure_scalar(block, raw, ScalarType::F32)
            } else {
                ctx.ssa.emit_const(ScalarType::F32, 0)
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

fn lift_mesh_exp(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &ExpArgs,
    predicate: Option<ValueId>,
) {
    match args.target {
        12 => {
            let vec4 = build_exp_vec4(ctx, block, args);
            ctx.ssa.emit_void(
                block,
                IrOp::StoreMeshPosition {
                    value: vec4,
                    predicate,
                },
            );
        }
        20 => {
            let raw = ctx.ssa.read_reg(RegKey::Vgpr(args.vsrc[0]), block);
            let packed_indices = ctx.ensure_scalar(block, raw, ScalarType::U32);
            ctx.ssa.emit_void(
                block,
                IrOp::StoreMeshPrimitive {
                    packed_indices,
                    predicate,
                },
            );
        }
        32..=63 => {
            let param_idx = args.target - 32;
            let per_primitive = ctx
                .container
                .register_contract
                .mesh
                .as_ref()
                .and_then(|m| m.outputs.iter().find(|o| o.param == param_idx))
                .is_some_and(|o| o.per_primitive);
            let vec4 = build_exp_vec4(ctx, block, args);
            ctx.ssa.emit_void(
                block,
                IrOp::StoreMeshOutput {
                    location: u32::from(param_idx),
                    per_primitive,
                    value: vec4,
                    predicate,
                },
            );
        }
        _ => {}
    }
}

pub fn lift_exp(ctx: &mut LiftContext<'_>, block: BlockId, args: &ExpArgs) {
    let predicate = ctx.active_lane_predicate(block);
    if ctx.container.stage == ShaderStage::Mesh {
        lift_mesh_exp(ctx, block, args, predicate);
        return;
    }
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
