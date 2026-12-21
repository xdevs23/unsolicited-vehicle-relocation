// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{ComparePredicate, ScalarType, WaveSize};

use crate::cfg::{BranchCondKind, CfgTerminator, ControlFlowGraph};
use crate::cfg_flow::EdgeSide;
use crate::cfg_scalar_effects::inst_scalar_effects;
use crate::cfg_scalar_liveness::ScalarBits;
use crate::decoder::{DecodedInst, DecodedProgram, Gfx10InstKind};
use crate::descriptor_flow_exec_facts::{detect_scc_is_exec_nonzero, detect_vcc_subset_of_exec};
use crate::descriptor_flow_lattice::SgprOrigin;
use crate::descriptor_flow_shortcircuit::{ShortCircuitCmp, detect_fused_short_circuit_guard};
use crate::descriptor_flow_vgpr::{DescriptorFlowState, vop_has_dpp_or_sdwa, vop_has_modifiers};
use crate::descriptor_track::{BitwiseOp, matches_wave_width, ranges_overlap, sop2_is_64bit};
use crate::opcodes::{VOP2_BASE, VopcKind, decode_vopc_op, sop1_writes_exec, vopc_writes_exec};
use crate::operand::{ScalarDst, SrcOperand};
use crate::vgpr_effects::{VgprWriteRange, inst_is_partial_vgpr_write, inst_written_vgpr_range};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BlockGuard {
    AllActiveEq {
        vreg: u8,
        expected: u32,
        skip_side: EdgeSide,
    },
    AllActiveEqOrSkip {
        vreg: u8,
        expected: u32,
        skip_side: EdgeSide,
    },
    AnyActiveEq {
        vreg: u8,
        expected: u32,
        eq_side: EdgeSide,
    },
}

impl BlockGuard {
    pub(crate) const fn key(self) -> (u8, u32) {
        match self {
            Self::AllActiveEq { vreg, expected, .. }
            | Self::AllActiveEqOrSkip { vreg, expected, .. }
            | Self::AnyActiveEq { vreg, expected, .. } => (vreg, expected),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum GuardMatch {
    Equal,
    NotEqual,
    Unknown,
}

pub(crate) type GuardRouteKey = Vec<(u8, u32, GuardMatch)>;

pub(crate) struct VgprGuardAnalysis {
    pub(crate) block_guards: Vec<Option<BlockGuard>>,
    pub(crate) vcc_subset_of_exec: Vec<bool>,
    pub(crate) scc_is_exec_nonzero: Vec<bool>,
    pub(crate) live_in: Vec<Vec<(u8, u32)>>,
    pub(crate) tracked_const_vgprs: BTreeSet<u8>,
    pub(crate) short_circuit_cmps: Vec<ShortCircuitCmp>,
}

pub(crate) const fn const_u32_src(src: SrcOperand) -> Option<u32> {
    match src {
        SrcOperand::Literal(bits) => Some(bits),
        SrcOperand::InlineInt(val) => Some(u32::from_ne_bytes(val.to_ne_bytes())),
        SrcOperand::InlineFloat(kind) => Some(kind.f32_bits()),
        SrcOperand::Null => Some(0),
        _ => None,
    }
}

pub(crate) const fn inst_writes_exec(kind: &Gfx10InstKind) -> bool {
    match *kind {
        Gfx10InstKind::Sop1 { op, sdst, .. } => sop1_writes_exec(op) || sdst.is_exec(),
        Gfx10InstKind::Sop2 { sdst, .. } | Gfx10InstKind::Sopk { sdst, .. } => sdst.is_exec(),
        Gfx10InstKind::Smem { sdata, .. } => sdata.is_exec(),
        Gfx10InstKind::Vop { op, sdst, .. } => {
            (op < VOP2_BASE && vopc_writes_exec(op.to_le_bytes()[0]))
                || matches!(sdst, Some(ScalarDst::ExecLo | ScalarDst::ExecHi))
        }
        _ => false,
    }
}

pub(crate) fn inst_may_write_vgpr(kind: &Gfx10InstKind, vreg: u8) -> bool {
    match inst_written_vgpr_range(kind) {
        VgprWriteRange::None => false,
        VgprWriteRange::Range(start, count) => ranges_overlap(
            start,
            start.saturating_add(count),
            vreg,
            vreg.saturating_add(1),
        ),
        VgprWriteRange::FromBase(base) => vreg >= base,
    }
}

fn inst_must_write_vgpr(kind: &Gfx10InstKind, vreg: u8) -> bool {
    !inst_is_partial_vgpr_write(kind)
        && matches!(
            inst_written_vgpr_range(kind),
            VgprWriteRange::Range(start, count)
                if ranges_overlap(start, start.saturating_add(count), vreg, vreg.saturating_add(1))
        )
}

#[derive(Clone, Copy)]
enum VccState {
    Unknown,
    ActiveEq { vreg: u8, expected: u32 },
    ActiveNe { vreg: u8, expected: u32 },
}

pub(crate) fn record_written_vgprs(kind: &Gfx10InstKind, written: &mut BTreeSet<u8>) {
    match inst_written_vgpr_range(kind) {
        VgprWriteRange::Range(start, count) => {
            for off in 0..count {
                written.extend([start.saturating_add(off)]);
            }
        }
        VgprWriteRange::FromBase(base) => {
            for v in base..=u8::MAX {
                written.extend([v]);
            }
        }
        VgprWriteRange::None => {}
    }
}

fn guard_from_vcc(vcc: VccState, cond: BranchCondKind) -> Option<BlockGuard> {
    match (vcc, cond) {
        (VccState::ActiveNe { vreg, expected }, BranchCondKind::Vccnz) => {
            Some(BlockGuard::AllActiveEq {
                vreg,
                expected,
                skip_side: EdgeSide::True,
            })
        }
        (VccState::ActiveNe { vreg, expected }, BranchCondKind::Vccz) => {
            Some(BlockGuard::AllActiveEq {
                vreg,
                expected,
                skip_side: EdgeSide::False,
            })
        }
        (VccState::ActiveEq { vreg, expected }, BranchCondKind::Vccnz) => {
            Some(BlockGuard::AnyActiveEq {
                vreg,
                expected,
                eq_side: EdgeSide::True,
            })
        }
        (VccState::ActiveEq { vreg, expected }, BranchCondKind::Vccz) => {
            Some(BlockGuard::AnyActiveEq {
                vreg,
                expected,
                eq_side: EdgeSide::False,
            })
        }
        _ => None,
    }
}

fn detect_block_guard(
    insts: &[DecodedInst],
    terminator: CfgTerminator,
    wave_size: WaveSize,
) -> Option<BlockGuard> {
    let CfgTerminator::CondBranch { cond, .. } = terminator else {
        return None;
    };
    if !matches!(cond, BranchCondKind::Vccnz | BranchCondKind::Vccz) {
        return None;
    }
    let mut vcc = VccState::Unknown;
    let mut written_vgprs: BTreeSet<u8> = BTreeSet::new();
    let mut written_exec = false;
    for inst in insts {
        match inst.kind {
            Gfx10InstKind::Vop {
                op,
                sdst,
                src0,
                src1: Some(src1),
                modifiers,
                ..
            } if op < VOP2_BASE
                && !vop_has_modifiers(modifiers)
                && !vop_has_dpp_or_sdwa(src0)
                && matches!(sdst, None | Some(ScalarDst::VccLo))
                && !vopc_writes_exec(op.to_le_bytes()[0]) =>
            {
                let pair = match (src0, src1) {
                    (c, SrcOperand::Vgpr(v)) | (SrcOperand::Vgpr(v), c) => {
                        const_u32_src(c).map(|val| (v, val))
                    }
                    _ => None,
                };
                vcc = match (decode_vopc_op(op.to_le_bytes()[0]), pair) {
                    (
                        Some(VopcKind::Compare {
                            scalar: ScalarType::I32 | ScalarType::U32,
                            predicate: ComparePredicate::Eq,
                            ..
                        }),
                        Some((vreg, expected)),
                    ) if !written_exec && !written_vgprs.contains(&vreg) => {
                        VccState::ActiveEq { vreg, expected }
                    }
                    (
                        Some(VopcKind::Compare {
                            scalar: ScalarType::I32 | ScalarType::U32,
                            predicate: ComparePredicate::Ne,
                            ..
                        }),
                        Some((vreg, expected)),
                    ) if !written_exec && !written_vgprs.contains(&vreg) => {
                        VccState::ActiveNe { vreg, expected }
                    }
                    _ => VccState::Unknown,
                };
            }
            Gfx10InstKind::Sop2 {
                op,
                sdst: ScalarDst::VccLo,
                src0: SrcOperand::ExecLo,
                src1: SrcOperand::VccLo,
            } if BitwiseOp::from_sop2(op) == Some(BitwiseOp::Andn2)
                && matches_wave_width(sop2_is_64bit(op), wave_size) =>
            {
                vcc = match vcc {
                    VccState::ActiveEq { vreg, expected } => VccState::ActiveNe { vreg, expected },
                    VccState::ActiveNe { vreg, expected } => VccState::ActiveEq { vreg, expected },
                    VccState::Unknown => VccState::Unknown,
                };
            }
            ref other => {
                if inst_writes_exec(other) {
                    written_exec = true;
                    vcc = VccState::Unknown;
                } else if inst_scalar_effects(other, wave_size)
                    .may_writes
                    .intersects(ScalarBits::VCC)
                {
                    vcc = VccState::Unknown;
                }
            }
        }
        record_written_vgprs(&inst.kind, &mut written_vgprs);
    }
    guard_from_vcc(vcc, cond)
}

pub(crate) fn analyze_vgpr_guards(
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
) -> VgprGuardAnalysis {
    let block_count = cfg.blocks.len();
    let mut block_guards = Vec::with_capacity(block_count);
    let mut vcc_subset_of_exec = Vec::with_capacity(block_count);
    let mut scc_is_exec_nonzero = Vec::with_capacity(block_count);
    let mut tracked_const_vgprs = BTreeSet::new();
    let mut short_circuit_cmps = Vec::new();
    for (idx, block) in cfg.blocks.iter().enumerate() {
        let insts = &program.instructions[block.inst_start..block.body_end];
        let guard = if let Some(g) = detect_block_guard(insts, block.terminator, program.wave_size)
        {
            Some(g)
        } else if let Some((g, sc)) =
            detect_fused_short_circuit_guard(idx, insts, block.terminator, program.wave_size)
        {
            short_circuit_cmps.push(sc);
            Some(g)
        } else {
            None
        };
        if let Some(g) = guard {
            tracked_const_vgprs.extend([g.key().0]);
        }
        block_guards.push(guard);
        vcc_subset_of_exec.push(detect_vcc_subset_of_exec(insts, program.wave_size));
        scc_is_exec_nonzero.push(detect_scc_is_exec_nonzero(insts, program.wave_size));
    }
    if tracked_const_vgprs.is_empty() {
        return VgprGuardAnalysis {
            block_guards,
            vcc_subset_of_exec,
            scc_is_exec_nonzero,
            live_in: vec![Vec::new(); block_count],
            tracked_const_vgprs,
            short_circuit_cmps,
        };
    }

    let mut live_in: Vec<Vec<(u8, u32)>> = vec![Vec::new(); block_count];
    let mut changed = true;
    while changed {
        changed = false;
        for idx in (0..block_count).rev() {
            let block = &cfg.blocks[idx];
            let insts = &program.instructions[block.inst_start..block.body_end];
            let mut needed: BTreeSet<(u8, u32)> = BTreeSet::new();
            for &succ in &block.succs {
                let Ok(succ_idx) = usize::try_from(succ.0) else {
                    continue;
                };
                if let Some(succ_live) = live_in.get(succ_idx) {
                    for &pair in succ_live {
                        if !insts.iter().any(|i| inst_must_write_vgpr(&i.kind, pair.0)) {
                            needed.extend([pair]);
                        }
                    }
                }
            }
            if let Some(guard) = block_guards[idx] {
                needed.extend([guard.key()]);
            }
            let next: Vec<(u8, u32)> = needed.into_iter().collect();
            if next != live_in[idx] {
                live_in[idx] = next;
                changed = true;
            }
        }
    }

    VgprGuardAnalysis {
        block_guards,
        vcc_subset_of_exec,
        scc_is_exec_nonzero,
        live_in,
        tracked_const_vgprs,
        short_circuit_cmps,
    }
}

impl VgprGuardAnalysis {
    pub(crate) fn edge_feasible(
        &self,
        src_idx: usize,
        side: EdgeSide,
        state: &DescriptorFlowState,
    ) -> bool {
        let Some(guard) = self.block_guards.get(src_idx).copied().flatten() else {
            return true;
        };
        let (vreg, expected) = guard.key();
        let SgprOrigin::Const(val) = *state.vgpr(vreg) else {
            return true;
        };
        match guard {
            BlockGuard::AllActiveEq { skip_side, .. } => {
                if val == expected {
                    side != skip_side
                } else {
                    state.exec.exec_may_be_zero || side == skip_side
                }
            }
            BlockGuard::AllActiveEqOrSkip { skip_side, .. } => {
                if val == expected {
                    true
                } else {
                    state.exec.exec_may_be_zero || side == skip_side
                }
            }
            BlockGuard::AnyActiveEq { eq_side, .. } => {
                if val == expected {
                    state.exec.exec_may_be_zero || side == eq_side
                } else {
                    side != eq_side
                }
            }
        }
    }

    pub(crate) fn project_route_key(
        &self,
        target_idx: usize,
        state: &DescriptorFlowState,
    ) -> GuardRouteKey {
        let Some(live) = self.live_in.get(target_idx) else {
            return Vec::new();
        };
        if live.is_empty() {
            return Vec::new();
        }
        live.iter()
            .map(|&(vreg, expected)| {
                let m = match *state.vgpr(vreg) {
                    SgprOrigin::Const(val) if val == expected => GuardMatch::Equal,
                    SgprOrigin::Const(_) => GuardMatch::NotEqual,
                    _ => GuardMatch::Unknown,
                };
                (vreg, expected, m)
            })
            .collect()
    }
}
