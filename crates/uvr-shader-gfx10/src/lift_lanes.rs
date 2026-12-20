// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, BuiltInKind, ComparePredicate, InterpolationMode, IrOp, IrType, ScalarType,
    ShaderStage, UnaryOp, ValueId, WaveSize,
};

use crate::cfg::BranchCondKind;
use crate::lift::LiftContext;
use crate::lift_dpp::and_opt_bool;
use crate::lift_sdwa::apply_sdwa_dst;
use crate::operand::ScalarDst;
use crate::root_user_data::seed_root_constant_sgprs;
use crate::ssa::RegKey;

impl LiftContext<'_> {
    pub fn read_exec_mask(&mut self, block: BlockId) -> ValueId {
        match self.ssa.wave_size() {
            WaveSize::Wave32 => self.ssa.read_reg(RegKey::ExecLo, block),
            WaveSize::Wave64 => self.read_pair_u64(block, RegKey::ExecLo, RegKey::ExecHi),
        }
    }

    pub fn write_exec_mask(&mut self, block: BlockId, value: ValueId) {
        match self.ssa.wave_size() {
            WaveSize::Wave32 => {
                let lo = self.ensure_scalar(block, value, ScalarType::U32);
                self.ssa.write_reg(RegKey::ExecLo, block, lo);
            }
            WaveSize::Wave64 => {
                let (lo, hi) = self.split_u64(block, value);
                self.ssa.write_reg(RegKey::ExecLo, block, lo);
                self.ssa.write_reg(RegKey::ExecHi, block, hi);
            }
        }
    }

    pub fn read_vcc_mask(&mut self, block: BlockId) -> ValueId {
        match self.ssa.wave_size() {
            WaveSize::Wave32 => self.ssa.read_reg(RegKey::VccLo, block),
            WaveSize::Wave64 => self.read_pair_u64(block, RegKey::VccLo, RegKey::VccHi),
        }
    }

    pub fn write_sdst(&mut self, block: BlockId, dst: ScalarDst, value: ValueId) {
        let u32_val = self.ensure_scalar(block, value, ScalarType::U32);
        match dst {
            ScalarDst::Sgpr(reg) => {
                self.clear_descriptor_slot_range(reg, 1);
                self.ssa.write_reg(RegKey::Sgpr(reg), block, u32_val);
            }
            ScalarDst::Ttmp(reg) => self.ssa.write_reg(RegKey::Ttmp(reg), block, u32_val),
            ScalarDst::M0 => self.ssa.write_reg(RegKey::M0, block, u32_val),
            ScalarDst::VccLo => self.ssa.write_reg(RegKey::VccLo, block, u32_val),
            ScalarDst::VccHi => self.ssa.write_reg(RegKey::VccHi, block, u32_val),
            ScalarDst::ExecLo => self.ssa.write_reg(RegKey::ExecLo, block, u32_val),
            ScalarDst::ExecHi => self.ssa.write_reg(RegKey::ExecHi, block, u32_val),
            ScalarDst::Null => {}
        }
    }

    pub fn write_sdst_pair64(&mut self, block: BlockId, dst: ScalarDst, value: ValueId) {
        let (lo, hi) = self.split_u64(block, value);
        match dst {
            ScalarDst::Sgpr(reg) => {
                self.clear_descriptor_slot_range(reg, 2);
                self.ssa.write_reg(RegKey::Sgpr(reg), block, lo);
                self.ssa
                    .write_reg(RegKey::Sgpr(reg.wrapping_add(1)), block, hi);
            }
            ScalarDst::Ttmp(reg) => {
                self.ssa.write_reg(RegKey::Ttmp(reg), block, lo);
                self.ssa
                    .write_reg(RegKey::Ttmp(reg.wrapping_add(1)), block, hi);
            }
            ScalarDst::VccLo | ScalarDst::VccHi => {
                self.ssa.write_reg(RegKey::VccLo, block, lo);
                self.ssa.write_reg(RegKey::VccHi, block, hi);
            }
            ScalarDst::ExecLo | ScalarDst::ExecHi => {
                self.ssa.write_reg(RegKey::ExecLo, block, lo);
                self.ssa.write_reg(RegKey::ExecHi, block, hi);
            }
            ScalarDst::M0 => self.ssa.write_reg(RegKey::M0, block, lo),
            ScalarDst::Null => {}
        }
    }

    pub fn write_sdst_lane_mask(&mut self, block: BlockId, dst: ScalarDst, value: ValueId) {
        match self.ssa.wave_size() {
            WaveSize::Wave32 => self.write_sdst(block, dst, value),
            WaveSize::Wave64 => self.write_sdst_pair64(block, dst, value),
        }
    }

    pub fn mask_ballot_with_exec(&mut self, block: BlockId, raw_mask: ValueId) -> ValueId {
        let mask_scalar = self.ssa.lane_mask_scalar();
        let exec = self.read_exec_mask(block);
        let typed_mask = self.ensure_scalar(block, raw_mask, mask_scalar);
        self.ssa.emit(
            block,
            IrType::Scalar(mask_scalar),
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: exec,
                rhs: typed_mask,
            },
        )
    }

    pub fn emit_lane_id(&mut self) -> ValueId {
        self.ssa.entry_lane_id()
    }

    fn emit_lane_id_for_mask(&mut self, mask_scalar: ScalarType) -> ValueId {
        if mask_scalar == ScalarType::U64 {
            self.ssa.entry_lane_id_u64()
        } else {
            self.ssa.entry_lane_id()
        }
    }

    fn emit_mask_bit_with_shift(
        &mut self,
        block: BlockId,
        mask: ValueId,
        shift: ValueId,
        mask_scalar: ScalarType,
    ) -> ValueId {
        let mask_val = self.ensure_scalar(block, mask, mask_scalar);
        let shifted = self.ssa.emit(
            block,
            IrType::Scalar(mask_scalar),
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: mask_val,
                rhs: shift,
            },
        );
        let one = self.ssa.emit_const(mask_scalar, 1);
        let bit = self.ssa.emit(
            block,
            IrType::Scalar(mask_scalar),
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: shifted,
                rhs: one,
            },
        );
        let zero = self.ssa.emit_const(mask_scalar, 0);
        self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::Bool),
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: bit,
                rhs: zero,
            },
        )
    }

    pub fn emit_lane_mask_bit(&mut self, block: BlockId, mask: ValueId) -> ValueId {
        let mask_scalar = self.ssa.lane_mask_scalar();
        let lane = self.emit_lane_id_for_mask(mask_scalar);
        self.emit_mask_bit_with_shift(block, mask, lane, mask_scalar)
    }

    pub fn emit_mask_bit_at_lane(
        &mut self,
        block: BlockId,
        mask: ValueId,
        lane_u32: ValueId,
    ) -> ValueId {
        let mask_scalar = self.ssa.lane_mask_scalar();
        let shift = if mask_scalar == ScalarType::U64 {
            self.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U64),
                IrOp::Convert { value: lane_u32 },
            )
        } else {
            lane_u32
        };
        self.emit_mask_bit_with_shift(block, mask, shift, mask_scalar)
    }

    fn cached_exec_lane_predicate(&mut self, block: BlockId) -> ValueId {
        let (exec_lo, exec_hi) = match self.ssa.wave_size() {
            WaveSize::Wave32 => (Some(self.ssa.read_reg(RegKey::ExecLo, block)), None),
            WaveSize::Wave64 => (
                Some(self.ssa.read_reg(RegKey::ExecLo, block)),
                Some(self.ssa.read_reg(RegKey::ExecHi, block)),
            ),
        };
        if let Some((cached_lo, cached_hi, pred)) = self.cse_cache.active_lane
            && cached_lo == exec_lo
            && cached_hi == exec_hi
        {
            return pred;
        }
        let exec = self.read_exec_mask(block);
        let pred = self.emit_lane_mask_bit(block, exec);
        self.cse_cache.active_lane = Some((exec_lo, exec_hi, pred));
        pred
    }

    pub fn active_lane_predicate(&mut self, block: BlockId) -> Option<ValueId> {
        if !self.ssa.is_exec_modified() || self.ssa.is_entry_exec_untouched(block) {
            return None;
        }
        Some(self.cached_exec_lane_predicate(block))
    }

    pub fn exec_lane_mask_predicate(&mut self, block: BlockId) -> Option<ValueId> {
        if !self.ssa.is_exec_modified() {
            return None;
        }
        Some(self.cached_exec_lane_predicate(block))
    }

    fn write_vgpr_u32(&mut self, block: BlockId, vdst: u8, mut u32_val: ValueId) {
        if let Some(dst) = self.active_sdwa.and_then(|s| s.dst) {
            u32_val = apply_sdwa_dst(self, block, vdst, u32_val, dst);
        }
        let exec_pred = self.active_lane_predicate(block);
        let dpp_pred = self.active_dpp_write_mask();
        if let Some(write_pred) = and_opt_bool(self, block, exec_pred, dpp_pred) {
            let old_val = self.ssa.read_reg(RegKey::Vgpr(vdst), block);
            let merged = self.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::Select {
                    cond: write_pred,
                    if_true: u32_val,
                    if_false: old_val,
                },
            );
            self.ssa.write_reg(RegKey::Vgpr(vdst), block, merged);
        } else {
            self.ssa.write_reg(RegKey::Vgpr(vdst), block, u32_val);
        }
    }

    pub fn write_vgpr(&mut self, block: BlockId, vdst: u8, value: ValueId) {
        let val_ty = self.ssa.value_type(value);
        if matches!(
            val_ty,
            IrType::Scalar(ScalarType::U64 | ScalarType::I64 | ScalarType::F64)
        ) {
            let (lo, hi) = self.split_u64(block, value);
            self.write_vgpr_u32(block, vdst, lo);
            self.write_vgpr_u32(block, vdst.wrapping_add(1), hi);
            return;
        }
        let u32_val = self.ensure_scalar(block, value, ScalarType::U32);
        self.write_vgpr_u32(block, vdst, u32_val);
    }

    fn seed_vertex_fetch_inputs(&mut self, entry: BlockId, zero_u32: ValueId) {
        let vertex_id = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::LoadBuiltIn(BuiltInKind::VertexId),
        );
        let instance_id = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::LoadBuiltIn(BuiltInKind::InstanceId),
        );
        self.ssa.write_reg(RegKey::Vgpr(0), entry, vertex_id);
        self.ssa.write_reg(RegKey::Vgpr(1), entry, instance_id);
        self.ssa.write_reg(RegKey::Vgpr(2), entry, zero_u32);
        self.ssa.write_reg(RegKey::Vgpr(3), entry, zero_u32);

        let locations: Vec<u32> = self
            .container
            .register_contract
            .interpolants
            .iter()
            .map(|&(loc, _)| loc)
            .collect();
        for loc in locations {
            let vec4 = self.ssa.emit(
                entry,
                IrType::Vector {
                    lanes: 4,
                    scalar: ScalarType::F32,
                },
                IrOp::LoadInput {
                    location: loc,
                    interpolation: InterpolationMode::Smooth,
                },
            );
            for chan in 0..4u32 {
                let vgpr = 4u32
                    .saturating_add(loc.saturating_mul(4))
                    .saturating_add(chan);
                if let Ok(reg) = u8::try_from(vgpr) {
                    let comp = self.ssa.emit(
                        entry,
                        IrType::Scalar(ScalarType::F32),
                        IrOp::Extract {
                            vector: vec4,
                            index: chan,
                        },
                    );
                    let raw = self.ensure_scalar(entry, comp, ScalarType::U32);
                    self.ssa.write_reg(RegKey::Vgpr(reg), entry, raw);
                }
            }
        }
    }

    fn seed_compute_inputs(&mut self, entry: BlockId, input_vgprs: u8) {
        let enables = self.container.register_contract.workgroup_id_enables;
        if enables.into_iter().any(|enabled| enabled) {
            let wgid = self.ssa.emit(
                entry,
                IrType::Vector {
                    lanes: 3,
                    scalar: ScalarType::U32,
                },
                IrOp::LoadBuiltIn(BuiltInKind::WorkgroupId),
            );
            let mut next_sgpr = self.container.register_contract.user_sgpr_count;
            for (axis, enabled) in [(0u32, enables[0]), (1, enables[1]), (2, enables[2])] {
                if enabled {
                    let comp = self.ssa.emit(
                        entry,
                        IrType::Scalar(ScalarType::U32),
                        IrOp::Extract {
                            vector: wgid,
                            index: axis,
                        },
                    );
                    self.ssa.write_reg(RegKey::Sgpr(next_sgpr), entry, comp);
                    next_sgpr = next_sgpr.saturating_add(1);
                }
            }
        }
        if input_vgprs > 0 {
            let lid = self.ssa.emit(
                entry,
                IrType::Vector {
                    lanes: 3,
                    scalar: ScalarType::U32,
                },
                IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId),
            );
            for reg in 0..input_vgprs.min(3) {
                let comp = self.ssa.emit(
                    entry,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Extract {
                        vector: lid,
                        index: u32::from(reg),
                    },
                );
                self.ssa.write_reg(RegKey::Vgpr(reg), entry, comp);
            }
        }
    }

    pub fn seed_entry_registers(&mut self, has_vintrp: bool, has_fetch_shader: bool) {
        let entry = BlockId(0);
        let zero_u32 = self.ssa.emit_const(ScalarType::U32, 0);
        self.ssa.write_reg(RegKey::VccLo, entry, zero_u32);
        self.ssa.write_reg(RegKey::VccHi, entry, zero_u32);
        let scc_false = self.ssa.emit_const(ScalarType::Bool, 0);
        self.ssa.write_reg(RegKey::Scc, entry, scc_false);

        for reg in 0..self.container.register_contract.user_sgpr_count {
            let zero = self.ssa.emit_const(ScalarType::U32, 0);
            self.ssa.write_reg(RegKey::Sgpr(reg), entry, zero);
        }
        seed_root_constant_sgprs(self, entry);

        let input_vgprs = self.container.register_contract.input_vgpr_count;
        match self.container.stage {
            ShaderStage::Vertex if has_fetch_shader => {
                self.seed_vertex_fetch_inputs(entry, zero_u32);
            }
            ShaderStage::Vertex => {
                for reg in 0..input_vgprs {
                    let val = match reg {
                        0 => self.ssa.emit(
                            entry,
                            IrType::Scalar(ScalarType::U32),
                            IrOp::LoadBuiltIn(BuiltInKind::VertexId),
                        ),
                        1 => self.ssa.emit(
                            entry,
                            IrType::Scalar(ScalarType::U32),
                            IrOp::LoadBuiltIn(BuiltInKind::InstanceId),
                        ),
                        other => {
                            let f32_in = self.ssa.emit(
                                entry,
                                IrType::Scalar(ScalarType::F32),
                                IrOp::LoadInput {
                                    location: u32::from(other),
                                    interpolation: InterpolationMode::Smooth,
                                },
                            );
                            self.ensure_scalar(entry, f32_in, ScalarType::U32)
                        }
                    };
                    self.ssa.write_reg(RegKey::Vgpr(reg), entry, val);
                }
            }
            ShaderStage::Compute => self.seed_compute_inputs(entry, input_vgprs),
            ShaderStage::Fragment if has_vintrp => {
                for reg in 0..input_vgprs {
                    self.ssa.write_reg(RegKey::Vgpr(reg), entry, zero_u32);
                }
            }
            _ => {
                for reg in 0..input_vgprs {
                    let mode = self.interpolant_mode(u32::from(reg));
                    let f32_in = self.ssa.emit(
                        entry,
                        IrType::Scalar(ScalarType::F32),
                        IrOp::LoadInput {
                            location: u32::from(reg),
                            interpolation: mode,
                        },
                    );
                    let raw = self.ensure_scalar(entry, f32_in, ScalarType::U32);
                    self.ssa.write_reg(RegKey::Vgpr(reg), entry, raw);
                }
            }
        }
    }

    pub fn eval_mask_is_zero(&mut self, block: BlockId, is_exec: bool) -> ValueId {
        let scalar = self.ssa.lane_mask_scalar();
        let mask = if is_exec {
            self.read_exec_mask(block)
        } else {
            self.read_vcc_mask(block)
        };
        let zero = self.ssa.emit_const(scalar, 0);
        self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::Bool),
            IrOp::Compare {
                predicate: ComparePredicate::Eq,
                lhs: mask,
                rhs: zero,
            },
        )
    }

    fn emit_bool_not(&mut self, block: BlockId, value: ValueId) -> ValueId {
        self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::Bool),
            IrOp::Unary {
                op: UnaryOp::Not,
                value,
            },
        )
    }

    pub fn eval_branch_cond(&mut self, block: BlockId, cond: BranchCondKind) -> ValueId {
        match cond {
            BranchCondKind::Scc1 => self.ssa.read_reg(RegKey::Scc, block),
            BranchCondKind::Scc0 => {
                let scc = self.ssa.read_reg(RegKey::Scc, block);
                self.emit_bool_not(block, scc)
            }
            BranchCondKind::Vccz => self.eval_mask_is_zero(block, false),
            BranchCondKind::Vccnz => {
                let z = self.eval_mask_is_zero(block, false);
                self.emit_bool_not(block, z)
            }
            BranchCondKind::Execz => self.eval_mask_is_zero(block, true),
            BranchCondKind::Execnz => {
                let z = self.eval_mask_is_zero(block, true);
                self.emit_bool_not(block, z)
            }
            BranchCondKind::CfgRouteEq { slot, value } => {
                let cur = self.ssa.read_reg(RegKey::CfgRoute(slot), block);
                let expected = self.ssa.emit_const(ScalarType::U32, u64::from(value));
                self.ssa.emit(
                    block,
                    IrType::Scalar(ScalarType::Bool),
                    IrOp::Compare {
                        predicate: ComparePredicate::Eq,
                        lhs: cur,
                        rhs: expected,
                    },
                )
            }
        }
    }
}
