// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, IrOp, IrType, ScalarType, SubgroupOp, UnaryOp, ValueId};

use crate::lift::LiftContext;
use crate::operand::{OutputModifier, SrcModifiers, SrcOperand};
use crate::ssa::RegKey;

const fn is_64bit_scalar(scalar: ScalarType) -> bool {
    matches!(scalar, ScalarType::I64 | ScalarType::U64 | ScalarType::F64)
}

impl LiftContext<'_> {
    pub fn emit_bitcast(&mut self, block: BlockId, result_type: IrType, value: ValueId) -> ValueId {
        if self.ssa.value_type(value) == result_type {
            return value;
        }
        if let Some(inner) = self.ssa.bitcast_source(value)
            && self.ssa.value_type(inner) == result_type
        {
            return inner;
        }
        if let Some(cached) = self.cse_cache.get_bitcast(value, result_type) {
            return cached;
        }
        let id = self.ssa.emit(block, result_type, IrOp::Bitcast { value });
        self.cse_cache.record_bitcast(value, result_type, id);
        id
    }

    pub fn ensure_scalar(&mut self, block: BlockId, val: ValueId, target: ScalarType) -> ValueId {
        let current = self.ssa.value_type(val);
        if current == IrType::Scalar(target) {
            return val;
        }
        match (current, target) {
            (IrType::Scalar(ScalarType::U32), ScalarType::U16 | ScalarType::I16) => {
                let u16_val = self.ssa.emit(
                    block,
                    IrType::Scalar(ScalarType::U16),
                    IrOp::Convert { value: val },
                );
                if target == ScalarType::U16 {
                    u16_val
                } else {
                    self.emit_bitcast(block, IrType::Scalar(ScalarType::I16), u16_val)
                }
            }
            (IrType::Scalar(ScalarType::U32), ScalarType::F16) => {
                let u16_val = self.ssa.emit(
                    block,
                    IrType::Scalar(ScalarType::U16),
                    IrOp::Convert { value: val },
                );
                self.emit_bitcast(block, IrType::Scalar(ScalarType::F16), u16_val)
            }
            (IrType::Scalar(ScalarType::F16), ScalarType::U32) => {
                let u16_val = self.emit_bitcast(block, IrType::Scalar(ScalarType::U16), val);
                self.ssa.emit(
                    block,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Convert { value: u16_val },
                )
            }
            (IrType::Scalar(ScalarType::U16 | ScalarType::I16), ScalarType::U32) => {
                let u16_val = if current == IrType::Scalar(ScalarType::U16) {
                    val
                } else {
                    self.emit_bitcast(block, IrType::Scalar(ScalarType::U16), val)
                };
                self.ssa.emit(
                    block,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Convert { value: u16_val },
                )
            }
            (IrType::Scalar(ScalarType::Bool), ScalarType::U32) => self.bool_to_u32(block, val),
            _ => self.emit_bitcast(block, IrType::Scalar(target), val),
        }
    }

    pub fn concat_u64(&mut self, block: BlockId, lo: ValueId, hi: ValueId) -> ValueId {
        if let Some(val) = self.ssa.split_u64_source(lo, hi) {
            return val;
        }
        if let Some(val) = self.cse_cache.get_pair_u64(lo, hi) {
            return val;
        }
        let u64_ty = IrType::Scalar(ScalarType::U64);
        let lo64 = self.ssa.emit(block, u64_ty, IrOp::Convert { value: lo });
        let hi64 = self.ssa.emit(block, u64_ty, IrOp::Convert { value: hi });
        let sh32 = self.ssa.emit_const(ScalarType::U64, 32);
        let hi_shifted = self.ssa.emit(
            block,
            u64_ty,
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs: hi64,
                rhs: sh32,
            },
        );
        let packed = self.ssa.emit(
            block,
            u64_ty,
            IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs: lo64,
                rhs: hi_shifted,
            },
        );
        self.ssa.record_u64_pair(packed, lo, hi);
        self.cse_cache.record_pair_u64(lo, hi, packed);
        packed
    }

    pub fn read_pair_u64(&mut self, block: BlockId, lo: RegKey, hi: RegKey) -> ValueId {
        let lo32 = self.ssa.read_reg(lo, block);
        let hi32 = self.ssa.read_reg(hi, block);
        self.concat_u64(block, lo32, hi32)
    }

    pub fn split_u64(&mut self, block: BlockId, value: ValueId) -> (ValueId, ValueId) {
        let val_u64 = self.ensure_scalar(block, value, ScalarType::U64);
        if let Some(pair) = self.ssa.u64_pair(val_u64) {
            return pair;
        }
        if let Some(pair) = self.cse_cache.get_u64_pair(val_u64) {
            return pair;
        }
        let lo32 = self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::Convert { value: val_u64 },
        );
        let sh32 = self.ssa.emit_const(ScalarType::U64, 32);
        let hi64 = self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U64),
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: val_u64,
                rhs: sh32,
            },
        );
        let hi32 = self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::Convert { value: hi64 },
        );
        self.ssa.record_split_u64_source(lo32, hi32, val_u64);
        self.cse_cache.record_u64_pair(val_u64, (lo32, hi32));
        (lo32, hi32)
    }

    pub fn emit_bfm_u32(&mut self, block: BlockId, width: ValueId, offset: ValueId) -> ValueId {
        let u32_ty = IrType::Scalar(ScalarType::U32);
        let mask31 = self.ssa.emit_const(ScalarType::U32, 0x1F);
        let one = self.ssa.emit_const(ScalarType::U32, 1);
        let masked_width = self.ssa.emit(
            block,
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: width,
                rhs: mask31,
            },
        );
        let masked_offset = self.ssa.emit(
            block,
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: offset,
                rhs: mask31,
            },
        );
        let shifted_one = self.ssa.emit(
            block,
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs: one,
                rhs: masked_width,
            },
        );
        let low_bits = self.ssa.emit(
            block,
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::Sub,
                lhs: shifted_one,
                rhs: one,
            },
        );
        self.ssa.emit(
            block,
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs: low_bits,
                rhs: masked_offset,
            },
        )
    }

    pub fn eval_src(&mut self, block: BlockId, src: SrcOperand, expected: ScalarType) -> ValueId {
        if is_64bit_scalar(expected) {
            return self.eval_src_64(block, src, expected);
        }
        let raw = match src {
            SrcOperand::Sgpr(reg) => self.ssa.read_reg(RegKey::Sgpr(reg), block),
            SrcOperand::Vgpr(reg) => self.ssa.read_reg(RegKey::Vgpr(reg), block),
            SrcOperand::Ttmp(reg) => self.ssa.read_reg(RegKey::Ttmp(reg), block),
            SrcOperand::VccLo => self.ssa.read_reg(RegKey::VccLo, block),
            SrcOperand::VccHi => self.ssa.read_reg(RegKey::VccHi, block),
            SrcOperand::ExecLo => self.ssa.read_reg(RegKey::ExecLo, block),
            SrcOperand::ExecHi => self.ssa.read_reg(RegKey::ExecHi, block),
            SrcOperand::M0 => self.ssa.read_reg(RegKey::M0, block),
            SrcOperand::Scc => {
                let scc = self.ssa.read_reg(RegKey::Scc, block);
                self.bool_to_u32(block, scc)
            }
            SrcOperand::Vccz => {
                let cond = self.eval_mask_is_zero(block, false);
                self.bool_to_u32(block, cond)
            }
            SrcOperand::Execz => {
                let cond = self.eval_mask_is_zero(block, true);
                self.bool_to_u32(block, cond)
            }
            SrcOperand::Null | SrcOperand::LdsDirect => {
                return self.ssa.emit_const(expected, 0);
            }
            SrcOperand::InlineInt(val) => {
                let bits = u64::from(u32::from_ne_bytes(val.to_ne_bytes()));
                return self.ssa.emit_const(expected, bits);
            }
            SrcOperand::InlineFloat(kind) => {
                let bits = match expected {
                    ScalarType::F16 => u64::from(kind.f16_bits()),
                    _ => u64::from(kind.f32_bits()),
                };
                return self.ssa.emit_const(expected, bits);
            }
            SrcOperand::Literal(bits) => {
                return self.ssa.emit_const(expected, u64::from(bits));
            }
            SrcOperand::Sdwa(_) | SrcOperand::Dpp16(_) | SrcOperand::Dpp8(_) => {
                return self.eval_ext_src(block, src, expected);
            }
        };
        self.ensure_scalar(block, raw, expected)
    }

    fn eval_src_64(&mut self, block: BlockId, src: SrcOperand, expected: ScalarType) -> ValueId {
        let raw_u64 = match src {
            SrcOperand::Sgpr(reg) => {
                self.read_pair_u64(block, RegKey::Sgpr(reg), RegKey::Sgpr(reg.wrapping_add(1)))
            }
            SrcOperand::Vgpr(reg) => {
                self.read_pair_u64(block, RegKey::Vgpr(reg), RegKey::Vgpr(reg.wrapping_add(1)))
            }
            SrcOperand::Ttmp(reg) => {
                self.read_pair_u64(block, RegKey::Ttmp(reg), RegKey::Ttmp(reg.wrapping_add(1)))
            }
            SrcOperand::VccLo | SrcOperand::VccHi => {
                self.read_pair_u64(block, RegKey::VccLo, RegKey::VccHi)
            }
            SrcOperand::ExecLo | SrcOperand::ExecHi => {
                self.read_pair_u64(block, RegKey::ExecLo, RegKey::ExecHi)
            }
            SrcOperand::InlineInt(val) => {
                let sext = u64::from_ne_bytes(i64::from(val).to_ne_bytes());
                return self.ssa.emit_const(expected, sext);
            }
            SrcOperand::InlineFloat(kind) => {
                return self.ssa.emit_const(expected, kind.f64_bits());
            }
            SrcOperand::Literal(bits) => {
                let full_bits = if expected == ScalarType::F64 {
                    u64::from(bits) << 32
                } else {
                    u64::from(bits)
                };
                return self.ssa.emit_const(expected, full_bits);
            }
            _ => return self.ssa.emit_const(expected, 0),
        };
        self.ensure_scalar(block, raw_u64, expected)
    }

    fn eval_ext_src(&mut self, block: BlockId, src: SrcOperand, expected: ScalarType) -> ValueId {
        match src {
            SrcOperand::Sdwa(ctrl) => {
                let key = if ctrl.src0_ctrl.is_sgpr {
                    RegKey::Sgpr(ctrl.src0)
                } else {
                    RegKey::Vgpr(ctrl.src0)
                };
                let val = self.ssa.read_reg(key, block);
                let typed = self.ensure_scalar(block, val, expected);
                self.apply_src_mods(block, typed, expected, ctrl.src0_ctrl.mods)
            }
            SrcOperand::Dpp16(ctrl) => {
                let val = self.ssa.read_reg(RegKey::Vgpr(ctrl.src0), block);
                let typed = self.ensure_scalar(block, val, expected);
                let shifted = self.ssa.emit(
                    block,
                    IrType::Scalar(expected),
                    IrOp::Subgroup {
                        op: SubgroupOp::QuadSwapX,
                        args: vec![typed],
                    },
                );
                self.apply_src_mods(block, shifted, expected, ctrl.src0_mods)
            }
            SrcOperand::Dpp8(ctrl) => {
                let val = self.ssa.read_reg(RegKey::Vgpr(ctrl.src0), block);
                let typed = self.ensure_scalar(block, val, expected);
                let lane = self
                    .ssa
                    .emit_const(ScalarType::U32, u64::from(ctrl.lane_sel[0]));
                self.ssa.emit(
                    block,
                    IrType::Scalar(expected),
                    IrOp::Subgroup {
                        op: SubgroupOp::Shuffle,
                        args: vec![typed, lane],
                    },
                )
            }
            _ => self.ssa.emit_const(expected, 0),
        }
    }

    pub fn bool_to_u32(&mut self, block: BlockId, cond: ValueId) -> ValueId {
        let one = self.ssa.emit_const(ScalarType::U32, 1);
        let zero = self.ssa.emit_const(ScalarType::U32, 0);
        self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::Select {
                cond,
                if_true: one,
                if_false: zero,
            },
        )
    }

    pub fn eval_src_mod(
        &mut self,
        block: BlockId,
        src: SrcOperand,
        scalar: ScalarType,
        mods: SrcModifiers,
    ) -> ValueId {
        let val = self.eval_src(block, src, scalar);
        self.apply_src_mods(block, val, scalar, mods)
    }

    pub fn apply_src_mods(
        &mut self,
        block: BlockId,
        mut val: ValueId,
        scalar: ScalarType,
        mods: SrcModifiers,
    ) -> ValueId {
        if mods.abs {
            val = self.ssa.emit(
                block,
                IrType::Scalar(scalar),
                IrOp::Unary {
                    op: UnaryOp::Abs,
                    value: val,
                },
            );
        }
        if mods.neg {
            val = self.ssa.emit(
                block,
                IrType::Scalar(scalar),
                IrOp::Unary {
                    op: UnaryOp::Neg,
                    value: val,
                },
            );
        }
        val
    }

    pub fn apply_output_mods(
        &mut self,
        block: BlockId,
        mut val: ValueId,
        scalar: ScalarType,
        omod: OutputModifier,
        clamp: bool,
    ) -> ValueId {
        let factor_bits: Option<u64> = match (omod, scalar) {
            (OutputModifier::Mul2, ScalarType::F32) => Some(u64::from(2.0_f32.to_bits())),
            (OutputModifier::Mul4, ScalarType::F32) => Some(u64::from(4.0_f32.to_bits())),
            (OutputModifier::Div2, ScalarType::F32) => Some(u64::from(0.5_f32.to_bits())),
            (OutputModifier::Mul2, ScalarType::F16) => Some(0x4000),
            (OutputModifier::Mul4, ScalarType::F16) => Some(0x4400),
            (OutputModifier::Div2, ScalarType::F16) => Some(0x3800),
            (OutputModifier::Mul2, ScalarType::F64) => Some(2.0_f64.to_bits()),
            (OutputModifier::Mul4, ScalarType::F64) => Some(4.0_f64.to_bits()),
            (OutputModifier::Div2, ScalarType::F64) => Some(0.5_f64.to_bits()),
            _ => None,
        };
        if let Some(bits) = factor_bits {
            let factor = self.ssa.emit_const(scalar, bits);
            val = self.ssa.emit(
                block,
                IrType::Scalar(scalar),
                IrOp::Binary {
                    op: BinaryOp::Mul,
                    lhs: val,
                    rhs: factor,
                },
            );
        }
        if clamp {
            val = self.ssa.emit(
                block,
                IrType::Scalar(scalar),
                IrOp::Unary {
                    op: UnaryOp::Saturate,
                    value: val,
                },
            );
        }
        val
    }
}
