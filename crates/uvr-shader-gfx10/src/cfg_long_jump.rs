// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap, HashSet};

use uvr_shader_core::{DecodeErrorKind, ShaderError, WaveSize};

use crate::cfg_scalar_effects::inst_scalar_effects;
use crate::cfg_scalar_liveness::{BIT_SCC, ScalarBits};
use crate::decoder_inst::{DecodedInst, DecodedProgram, Gfx10InstKind, classify_sopp_branch};
use crate::descriptor_track::GFX10_SGPR_COUNT;
use crate::opcodes::{
    SOP1_OP_GETPC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64,
    SOP2_OP_ADD_I32, SOP2_OP_ADD_U32, SOP2_OP_ADDC_U32, SOP2_OP_SUB_I32, SOP2_OP_SUB_U32,
    SOP2_OP_SUBB_U32, SOPK_OP_ADDK_I32, SOPK_OP_MOVK_I32, is_sopp_endpgm,
};
use crate::operand::{ScalarDst, SrcOperand};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepResult {
    Regular,
    Setpc(Option<u64>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarVal {
    Const(u32),
    BaseLo(u32),
    BaseHi(u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SccVal {
    Const(bool),
    AddCarry { orig_lo_off: u32, k_lo: u32 },
    SubBorrow { orig_lo_off: u32, k_lo: u32 },
}

const fn low_u32(val: u64) -> u32 {
    let bytes = val.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

const fn split_u64(val: u64) -> (u32, u32) {
    let bytes = val.to_le_bytes();
    (
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
    )
}

pub(crate) struct ConstScalarState {
    regs: [Option<ScalarVal>; GFX10_SGPR_COUNT],
    scc: Option<SccVal>,
}

impl ConstScalarState {
    pub(crate) const fn new() -> Self {
        Self {
            regs: [None; GFX10_SGPR_COUNT],
            scc: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.regs = [None; GFX10_SGPR_COUNT];
        self.scc = None;
    }

    fn read_sgpr(&self, reg: u8) -> Option<ScalarVal> {
        self.regs.get(usize::from(reg)).copied().flatten()
    }

    fn set_sgpr(&mut self, reg: u8, val: Option<ScalarVal>) {
        if let Some(slot) = self.regs.get_mut(usize::from(reg)) {
            *slot = val;
        }
    }

    fn set_dst_scalar(&mut self, dst: ScalarDst, val: Option<ScalarVal>) {
        if let ScalarDst::Sgpr(reg) = dst {
            self.set_sgpr(reg, val);
        }
    }

    fn set_dst_pair(&mut self, dst: ScalarDst, lo: Option<ScalarVal>, hi: Option<ScalarVal>) {
        if let ScalarDst::Sgpr(reg) = dst {
            let (lo, hi) = if reg.is_multiple_of(2) {
                (lo, hi)
            } else {
                (None, None)
            };
            self.set_sgpr(reg, lo);
            if let Some(next) = reg.checked_add(1) {
                self.set_sgpr(next, hi);
            }
        }
    }

    fn eval_scalar(&self, src: SrcOperand) -> Option<ScalarVal> {
        match src {
            SrcOperand::Literal(bits) => Some(ScalarVal::Const(bits)),
            SrcOperand::InlineInt(val) => Some(ScalarVal::Const(val.cast_unsigned())),
            SrcOperand::InlineFloat(kind) => Some(ScalarVal::Const(kind.f32_bits())),
            SrcOperand::Null => Some(ScalarVal::Const(0)),
            SrcOperand::Sgpr(reg) => self.read_sgpr(reg),
            SrcOperand::Scc => match self.scc {
                Some(SccVal::Const(b)) => Some(ScalarVal::Const(u32::from(b))),
                _ => None,
            },
            _ => None,
        }
    }

    fn eval_pair(&self, src: SrcOperand) -> (Option<ScalarVal>, Option<ScalarVal>) {
        match src {
            SrcOperand::Sgpr(reg) if reg.is_multiple_of(2) => (
                self.read_sgpr(reg),
                reg.checked_add(1).and_then(|next| self.read_sgpr(next)),
            ),
            SrcOperand::InlineInt(val) => {
                let (lo, hi) = split_u64(i64::from(val).cast_unsigned());
                (Some(ScalarVal::Const(lo)), Some(ScalarVal::Const(hi)))
            }
            SrcOperand::InlineFloat(kind) => {
                let (lo, hi) = split_u64(kind.f64_bits());
                (Some(ScalarVal::Const(lo)), Some(ScalarVal::Const(hi)))
            }
            SrcOperand::Literal(bits) => (Some(ScalarVal::Const(bits)), Some(ScalarVal::Const(0))),
            SrcOperand::Null => (Some(ScalarVal::Const(0)), Some(ScalarVal::Const(0))),
            _ => (None, None),
        }
    }

    fn invalidate(&mut self, may_writes: ScalarBits) {
        if may_writes == ScalarBits::EMPTY {
            return;
        }
        for (idx, slot) in self.regs.iter_mut().enumerate() {
            if may_writes.contains(idx) {
                *slot = None;
            }
        }
        if may_writes.contains(BIT_SCC) {
            self.scc = None;
        }
    }

    fn eval_sop2_carry_arith(
        op: u8,
        a: Option<ScalarVal>,
        b: Option<ScalarVal>,
        scc: Option<SccVal>,
    ) -> (Option<ScalarVal>, Option<SccVal>) {
        match (op, a, b, scc) {
            (
                SOP2_OP_ADDC_U32,
                Some(ScalarVal::Const(x)),
                Some(ScalarVal::Const(y)),
                Some(SccVal::Const(carry_in)),
            ) => {
                let (s1, c1) = x.overflowing_add(y);
                let (s2, c2) = s1.overflowing_add(u32::from(carry_in));
                (Some(ScalarVal::Const(s2)), Some(SccVal::Const(c1 || c2)))
            }
            (
                SOP2_OP_ADDC_U32,
                Some(ScalarVal::BaseHi(off)),
                Some(ScalarVal::Const(k_hi)),
                Some(SccVal::AddCarry { orig_lo_off, k_lo }),
            )
            | (
                SOP2_OP_ADDC_U32,
                Some(ScalarVal::Const(k_hi)),
                Some(ScalarVal::BaseHi(off)),
                Some(SccVal::AddCarry { orig_lo_off, k_lo }),
            ) if low_u32(off) == orig_lo_off => {
                let k = (u64::from(k_hi) << 32) | u64::from(k_lo);
                (Some(ScalarVal::BaseHi(off.wrapping_add(k))), None)
            }
            (
                SOP2_OP_SUBB_U32,
                Some(ScalarVal::Const(x)),
                Some(ScalarVal::Const(y)),
                Some(SccVal::Const(borrow_in)),
            ) => {
                let (d1, b1) = x.overflowing_sub(y);
                let (d2, b2) = d1.overflowing_sub(u32::from(borrow_in));
                (Some(ScalarVal::Const(d2)), Some(SccVal::Const(b1 || b2)))
            }
            (
                SOP2_OP_SUBB_U32,
                Some(ScalarVal::BaseHi(off)),
                Some(ScalarVal::Const(k_hi)),
                Some(SccVal::SubBorrow { orig_lo_off, k_lo }),
            ) if low_u32(off) == orig_lo_off => {
                let k = (u64::from(k_hi) << 32) | u64::from(k_lo);
                (Some(ScalarVal::BaseHi(off.wrapping_sub(k))), None)
            }
            _ => (None, None),
        }
    }

    fn step_sop2_arith(
        &mut self,
        op: u8,
        sdst: ScalarDst,
        src0: SrcOperand,
        src1: SrcOperand,
    ) -> bool {
        let a = self.eval_scalar(src0);
        let b = self.eval_scalar(src1);
        let (val, scc) = match op {
            SOP2_OP_ADD_U32 => match (a, b) {
                (Some(ScalarVal::Const(x)), Some(ScalarVal::Const(y))) => {
                    let (sum, carry) = x.overflowing_add(y);
                    (Some(ScalarVal::Const(sum)), Some(SccVal::Const(carry)))
                }
                (Some(ScalarVal::BaseLo(orig)), Some(ScalarVal::Const(k)))
                | (Some(ScalarVal::Const(k)), Some(ScalarVal::BaseLo(orig))) => (
                    Some(ScalarVal::BaseLo(orig.wrapping_add(k))),
                    Some(SccVal::AddCarry {
                        orig_lo_off: orig,
                        k_lo: k,
                    }),
                ),
                _ => (None, None),
            },
            SOP2_OP_SUB_U32 => match (a, b) {
                (Some(ScalarVal::Const(x)), Some(ScalarVal::Const(y))) => {
                    let (diff, borrow) = x.overflowing_sub(y);
                    (Some(ScalarVal::Const(diff)), Some(SccVal::Const(borrow)))
                }
                (Some(ScalarVal::BaseLo(orig)), Some(ScalarVal::Const(k))) => (
                    Some(ScalarVal::BaseLo(orig.wrapping_sub(k))),
                    Some(SccVal::SubBorrow {
                        orig_lo_off: orig,
                        k_lo: k,
                    }),
                ),
                _ => (None, None),
            },
            SOP2_OP_ADDC_U32 | SOP2_OP_SUBB_U32 => Self::eval_sop2_carry_arith(op, a, b, self.scc),
            SOP2_OP_ADD_I32 => match (a, b) {
                (Some(ScalarVal::Const(x)), Some(ScalarVal::Const(y))) => {
                    let (sum, ov) = x.cast_signed().overflowing_add(y.cast_signed());
                    (
                        Some(ScalarVal::Const(sum.cast_unsigned())),
                        Some(SccVal::Const(ov)),
                    )
                }
                _ => (None, None),
            },
            SOP2_OP_SUB_I32 => match (a, b) {
                (Some(ScalarVal::Const(x)), Some(ScalarVal::Const(y))) => {
                    let (diff, ov) = x.cast_signed().overflowing_sub(y.cast_signed());
                    (
                        Some(ScalarVal::Const(diff.cast_unsigned())),
                        Some(SccVal::Const(ov)),
                    )
                }
                _ => (None, None),
            },
            _ => return false,
        };
        self.set_dst_scalar(sdst, val);
        self.scc = scc;
        true
    }

    fn resolve_setpc_target(&self, src0: SrcOperand) -> Option<u64> {
        let SrcOperand::Sgpr(reg) = src0 else {
            return None;
        };
        if !reg.is_multiple_of(2) {
            return None;
        }
        let next = reg.checked_add(1)?;
        match (self.read_sgpr(reg), self.read_sgpr(next)) {
            (Some(ScalarVal::BaseLo(lo_off)), Some(ScalarVal::BaseHi(full_off)))
                if low_u32(full_off) == lo_off =>
            {
                Some(full_off)
            }
            _ => None,
        }
    }

    fn step_inst(&mut self, inst: &DecodedInst, wave_size: WaveSize) {
        match inst.kind {
            Gfx10InstKind::Sopp { op, .. }
                if classify_sopp_branch(op).is_some() || is_sopp_endpgm(op) =>
            {
                self.reset();
            }
            Gfx10InstKind::Sop1 {
                op: SOP1_OP_SWAPPC_B64,
                ..
            } => {
                self.reset();
            }
            Gfx10InstKind::Sop1 {
                op: SOP1_OP_GETPC_B64,
                sdst,
                ..
            } => {
                let (lo, hi) = match inst.pc.checked_add(4).and_then(|v| u64::try_from(v).ok()) {
                    Some(next_pc) => (
                        Some(ScalarVal::BaseLo(low_u32(next_pc))),
                        Some(ScalarVal::BaseHi(next_pc)),
                    ),
                    None => (None, None),
                };
                self.set_dst_pair(sdst, lo, hi);
            }
            Gfx10InstKind::Sop1 {
                op: SOP1_OP_MOV_B32,
                sdst,
                src0,
            } => {
                let val = self.eval_scalar(src0);
                self.set_dst_scalar(sdst, val);
            }
            Gfx10InstKind::Sop1 {
                op: SOP1_OP_MOV_B64,
                sdst,
                src0,
            } => {
                let (lo, hi) = self.eval_pair(src0);
                self.set_dst_pair(sdst, lo, hi);
            }
            Gfx10InstKind::Sopk {
                op: SOPK_OP_MOVK_I32,
                sdst,
                simm16,
                ..
            } => {
                self.set_dst_scalar(
                    sdst,
                    Some(ScalarVal::Const(i32::from(simm16).cast_unsigned())),
                );
            }
            Gfx10InstKind::Sopk {
                op: SOPK_OP_ADDK_I32,
                sdst,
                simm16,
                ..
            } => {
                let (val, scc) = match sdst {
                    ScalarDst::Sgpr(reg) => match self.read_sgpr(reg) {
                        Some(ScalarVal::Const(a)) => {
                            let (sum, ov) = a.cast_signed().overflowing_add(i32::from(simm16));
                            (
                                Some(ScalarVal::Const(sum.cast_unsigned())),
                                Some(SccVal::Const(ov)),
                            )
                        }
                        _ => (None, None),
                    },
                    _ => (None, None),
                };
                self.set_dst_scalar(sdst, val);
                self.scc = scc;
            }
            Gfx10InstKind::Sop2 {
                op,
                sdst,
                src0,
                src1,
            } => {
                if !self.step_sop2_arith(op, sdst, src0, src1) {
                    let effects = inst_scalar_effects(&inst.kind, wave_size);
                    self.invalidate(effects.may_writes);
                }
            }
            _ => {
                let effects = inst_scalar_effects(&inst.kind, wave_size);
                self.invalidate(effects.may_writes);
            }
        }
    }

    pub(crate) fn step_or_setpc(&mut self, inst: &DecodedInst, wave_size: WaveSize) -> StepResult {
        if let Gfx10InstKind::Sop1 {
            op: SOP1_OP_SETPC_B64,
            src0,
            ..
        } = inst.kind
        {
            let target = self.resolve_setpc_target(src0);
            self.reset();
            return StepResult::Setpc(target);
        }
        self.step_inst(inst, wave_size);
        StepResult::Regular
    }
}

fn resolve_absolute_pc(
    pc: usize,
    raw_target: u64,
    pc_to_idx: &BTreeMap<usize, usize>,
) -> Result<usize, ShaderError> {
    let reported_pc = raw_target.cast_signed();
    usize::try_from(raw_target)
        .ok()
        .and_then(|target_pc| pc_to_idx.get(&target_pc).copied())
        .ok_or(ShaderError::DecodeFailed {
            offset: pc,
            reason: DecodeErrorKind::InvalidBranchOffset {
                target_pc: reported_pc,
            },
        })
}

fn resolve_pass(
    program: &DecodedProgram,
    pc_to_idx: &BTreeMap<usize, usize>,
    join_targets: &mut HashSet<usize>,
) -> Result<HashMap<usize, usize>, ShaderError> {
    let mut state = ConstScalarState::new();
    let mut entries = Vec::new();

    for (idx, inst) in program.instructions.iter().enumerate() {
        if join_targets.contains(&idx) {
            state.reset();
        }
        if let StepResult::Setpc(target) = state.step_or_setpc(inst, program.wave_size) {
            let target_pc_u64 = target.ok_or(ShaderError::DecodeFailed {
                offset: inst.pc,
                reason: DecodeErrorKind::UnresolvedBranchTarget,
            })?;
            let target_idx = resolve_absolute_pc(inst.pc, target_pc_u64, pc_to_idx)?;
            if target_idx > idx {
                join_targets.extend([target_idx]);
            }
            entries.push((idx, target_idx));
        }
    }

    Ok(entries.into_iter().collect())
}

pub(crate) fn resolve_setpc_targets(
    program: &DecodedProgram,
    pc_to_idx: &BTreeMap<usize, usize>,
    sopp_targets: &HashSet<usize>,
) -> Result<HashMap<usize, usize>, ShaderError> {
    let has_setpc = program.instructions.iter().any(|inst| {
        matches!(
            inst.kind,
            Gfx10InstKind::Sop1 {
                op: SOP1_OP_SETPC_B64,
                ..
            }
        )
    });
    if !has_setpc {
        return Ok(HashMap::new());
    }

    let mut join_targets: HashSet<usize> = sopp_targets.iter().copied().collect();
    let setpc_targets = resolve_pass(program, pc_to_idx, &mut join_targets)?;
    let new_targets: Vec<usize> = setpc_targets
        .iter()
        .filter_map(|(&src_idx, &target_idx)| {
            (target_idx != src_idx && !join_targets.contains(&target_idx)).then_some(target_idx)
        })
        .collect();
    if !new_targets.is_empty() {
        join_targets.extend(new_targets);
        return resolve_pass(program, pc_to_idx, &mut join_targets);
    }
    Ok(setpc_targets)
}
