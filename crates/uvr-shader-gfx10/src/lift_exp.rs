// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, BuiltInKind, InterpolationMode, IrOp, IrType, PsInterpolantDesc, ScalarType,
    ShaderStage, UnaryOp, ValueId,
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

fn resolve_ps_interp(
    ctx: &LiftContext<'_>,
    attr: u8,
    vsrc: Option<u8>,
    is_flat_op: bool,
) -> (u32, InterpolationMode, Option<PsInterpolantDesc>) {
    let ps_entry = ctx
        .container
        .register_contract
        .ps_stage
        .as_ref()
        .and_then(|ps| ps.find_interpolant(attr));
    let location = ps_entry.map_or_else(
        || ctx.resolve_fragment_attr_location(attr),
        |e| u32::from(e.row),
    );
    let interpolation = if is_flat_op || ps_entry.is_some_and(PsInterpolantDesc::is_flat) {
        InterpolationMode::Flat
    } else if let Some(bary_mode) = vsrc.and_then(|v| ctx.ps_barycentrics.get(&v).copied()) {
        bary_mode
    } else {
        ctx.interpolant_mode(location)
    };
    (location, interpolation, ps_entry)
}

fn load_fragment_vec4(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    location: u32,
    interpolation: InterpolationMode,
) -> ValueId {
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
    vsrc: u8,
) {
    if op == 0 {
        return;
    }
    let (base_loc, interpolation, ps_entry) = resolve_ps_interp(ctx, attr, Some(vsrc), op == 2);
    if let Some(entry) = ps_entry
        && entry.is_packed_pair()
    {
        let location = if attr_chan < 2 {
            u32::from(entry.row)
        } else {
            u32::from(entry.second_row)
        };
        let vec4 = load_fragment_vec4(ctx, block, location, interpolation);
        if entry.is_fp16() {
            let c0 = u32::from(attr_chan % 2) * 2;
            let f0 = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::F32),
                IrOp::Extract {
                    vector: vec4,
                    index: c0,
                },
            );
            let f1 = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::F32),
                IrOp::Extract {
                    vector: vec4,
                    index: c0 + 1,
                },
            );
            let h0 = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::F16),
                IrOp::Convert { value: f0 },
            );
            let h1 = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::F16),
                IrOp::Convert { value: f1 },
            );
            let pair = ctx.ssa.emit(
                block,
                IrType::Vector {
                    lanes: 2,
                    scalar: ScalarType::F16,
                },
                IrOp::Construct {
                    elements: vec![h0, h1],
                },
            );
            let raw = ctx.emit_bitcast(block, IrType::Scalar(ScalarType::U32), pair);
            ctx.write_vgpr(block, vdst, raw);
            return;
        }
        let index = if attr_chan < 2 {
            u32::from(attr_chan)
        } else {
            u32::from(attr_chan - 2)
        };
        let val = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::F32),
            IrOp::Extract {
                vector: vec4,
                index,
            },
        );
        ctx.write_vgpr(block, vdst, val);
        return;
    }
    let vec4 = load_fragment_vec4(ctx, block, base_loc, interpolation);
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
    let (base_loc, interpolation, ps_entry) = resolve_ps_interp(ctx, args.attr, args.vsrc, false);
    let f16_val = if let Some(entry) = ps_entry
        && entry.is_packed_pair()
    {
        let location = if args.attr_chan < 2 {
            u32::from(entry.row)
        } else {
            u32::from(entry.second_row)
        };
        let vec4 = load_fragment_vec4(ctx, block, location, interpolation);
        let index = u32::from(args.attr_chan % 2) * 2 + u32::from(args.high);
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
        let vec4 = load_fragment_vec4(ctx, block, base_loc, interpolation);
        if args.attr_chan < 2 {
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
        }
    };
    let out = ctx.apply_output_mods(block, f16_val, ScalarType::F16, args.omod, args.clamp);
    let out_u32 = ctx.ensure_scalar(block, out, ScalarType::U32);
    write_vgpr_half16(ctx, block, args.vdst, out_u32, args.dst_hi);
}

fn build_exp_vec4(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &ExpArgs,
    raw_u16_compr: bool,
) -> ValueId {
    let mut elements = Vec::with_capacity(4);
    let out_scalar = if args.compr && raw_u16_compr {
        ScalarType::U16
    } else {
        ScalarType::F32
    };
    if args.compr {
        let half_scalar = if raw_u16_compr {
            ScalarType::U16
        } else {
            ScalarType::F16
        };
        let vec2_half = IrType::Vector {
            lanes: 2,
            scalar: half_scalar,
        };
        for pair in 0..2usize {
            let pair_mask = (args.en >> (pair * 2)) & 0x3;
            if pair_mask != 0 {
                let raw = ctx.ssa.read_reg(RegKey::Vgpr(args.vsrc[pair]), block);
                let unpacked = ctx.ssa.emit(block, vec2_half, IrOp::Bitcast { value: raw });
                for sub in 0..2u32 {
                    let elem = if (pair_mask & (1 << sub)) != 0 {
                        let half = ctx.ssa.emit(
                            block,
                            IrType::Scalar(half_scalar),
                            IrOp::Extract {
                                vector: unpacked,
                                index: sub,
                            },
                        );
                        if raw_u16_compr {
                            half
                        } else {
                            ctx.ssa.emit(
                                block,
                                IrType::Scalar(ScalarType::F32),
                                IrOp::Convert { value: half },
                            )
                        }
                    } else {
                        ctx.ssa.emit_const(out_scalar, 0)
                    };
                    elements.push(elem);
                }
            } else {
                elements.push(ctx.ssa.emit_const(out_scalar, 0));
                elements.push(ctx.ssa.emit_const(out_scalar, 0));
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
            scalar: out_scalar,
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
            let vec4 = build_exp_vec4(ctx, block, args, false);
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
            let output_meta = ctx
                .container
                .register_contract
                .mesh
                .as_ref()
                .and_then(|m| m.outputs.iter().find(|o| o.param == param_idx));
            let location = output_meta.map_or_else(|| u32::from(param_idx), |o| u32::from(o.row));
            let per_primitive = output_meta.is_some_and(|o| o.per_primitive);
            let vec4 = build_exp_vec4(ctx, block, args, false);
            ctx.ssa.emit_void(
                block,
                IrOp::StoreMeshOutput {
                    location,
                    per_primitive,
                    value: vec4,
                    predicate,
                },
            );
        }
        _ => {}
    }
}

fn lift_fragment_depth_exp(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &ExpArgs,
    predicate: Option<ValueId>,
) {
    if ctx.container.stage != ShaderStage::Fragment || args.compr || (args.en & 1) == 0 {
        return;
    }
    let db_ctrl = ctx
        .container
        .register_contract
        .ps_stage
        .as_ref()
        .map_or(0, |ps| ps.db_shader_control);
    if db_ctrl == 0 || (db_ctrl & 1) != 0 {
        let raw = ctx.ssa.read_reg(RegKey::Vgpr(args.vsrc[0]), block);
        let depth = ctx.ensure_scalar(block, raw, ScalarType::F32);
        ctx.ssa.emit_void(
            block,
            IrOp::StoreBuiltIn {
                kind: BuiltInKind::FragDepth,
                value: depth,
                predicate,
            },
        );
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
    if args.target == 8 {
        lift_fragment_depth_exp(ctx, block, args, predicate);
        return;
    }
    if args.target == 9 {
        return;
    }
    let raw_u16_compr = ctx.container.stage == ShaderStage::Fragment && args.target <= 7;
    let vec4 = build_exp_vec4(ctx, block, args, raw_u16_compr);

    match args.target {
        0..=7 => {
            let location = if ctx.container.stage == ShaderStage::Fragment {
                match ctx.container.register_contract.ps_stage.as_ref() {
                    Some(ps) => ps.map_mrt_export_location(args.target),
                    None => Some(u32::from(args.target)),
                }
            } else {
                Some(u32::from(args.target))
            };
            if let Some(location) = location {
                ctx.ssa.emit_void(
                    block,
                    IrOp::StoreOutput {
                        location,
                        value: vec4,
                        predicate,
                    },
                );
            }
        }
        13..=15 => {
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
            let param = args.target - 32;
            let location = if ctx.container.stage == ShaderStage::Vertex {
                ctx.container
                    .register_contract
                    .vs_stage
                    .as_ref()
                    .and_then(|vs| vs.outputs.iter().find(|o| o.param == param))
                    .map_or_else(|| u32::from(param), |o| u32::from(o.row))
            } else {
                u32::from(param)
            };
            ctx.ssa.emit_void(
                block,
                IrOp::StoreOutput {
                    location,
                    value: vec4,
                    predicate,
                },
            );
        }
        _ => {}
    }
}
