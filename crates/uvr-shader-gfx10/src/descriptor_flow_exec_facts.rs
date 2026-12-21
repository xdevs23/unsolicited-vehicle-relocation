// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::WaveSize;

use crate::cfg::BranchCondKind;
use crate::cfg_flow::EdgeSide;
use crate::cfg_scalar_effects::inst_scalar_effects;
use crate::cfg_scalar_liveness::{BIT_SCC, ScalarBits};
use crate::decoder::{DecodedInst, Gfx10InstKind};
use crate::descriptor_flow_guard::{VgprGuardAnalysis, inst_writes_exec};
use crate::descriptor_flow_lattice::{ConflictSources, SgprOrigin, meet_origin};
use crate::descriptor_flow_vgpr::DescriptorFlowState;
use crate::descriptor_track::{
    BitwiseOp, inst_written_sgpr_range, matches_wave_width, ranges_overlap, sop1_is_64bit,
    sop2_is_64bit, wave_size_lane_dwords,
};
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_WQM_B32, SOP1_OP_WQM_B64, VOP2_BASE,
    sop1_writes_exec, vopc_writes_exec,
};
use crate::operand::{ScalarDst, SrcOperand};

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum ActiveVgprs {
    Empty,
    Active(BTreeMap<u8, SgprOrigin>),
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct ExecFrame {
    pub(crate) inactive_vgprs: ActiveVgprs,
    pub(crate) exec_may_be_zero: bool,
    pub(crate) covers_live_mask: bool,
    pub(crate) enclosing: BTreeSet<u8>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct ExecVgprState {
    pub(crate) active: ActiveVgprs,
    pub(crate) saved: BTreeMap<u8, ExecFrame>,
    pub(crate) top_save: Option<u8>,
    pub(crate) untracked: ActiveVgprs,
    pub(crate) has_entry_inactive_lanes: bool,
    pub(crate) exec_may_be_zero: bool,
    pub(crate) live_mask: Option<LiveMask>,
}

impl ExecVgprState {
    pub(crate) const fn new() -> Self {
        Self {
            active: ActiveVgprs::Active(BTreeMap::new()),
            saved: BTreeMap::new(),
            top_save: None,
            untracked: ActiveVgprs::Empty,
            has_entry_inactive_lanes: true,
            exec_may_be_zero: false,
            live_mask: None,
        }
    }
}

pub(crate) fn is_tracked_vgpr_origin(
    origin: &SgprOrigin,
    reg: u8,
    const_vgprs: &BTreeSet<u8>,
) -> bool {
    match origin {
        SgprOrigin::Unknown => false,
        SgprOrigin::Const(_) => const_vgprs.contains(&reg),
        SgprOrigin::Conflict(flags) => flags.intersects(ConflictSources::TRACKED_VGPR_SOURCES),
        _ => true,
    }
}

pub(crate) fn meet_vgpr_maps(
    a: &BTreeMap<u8, SgprOrigin>,
    b: &BTreeMap<u8, SgprOrigin>,
    const_vgprs: &BTreeSet<u8>,
) -> BTreeMap<u8, SgprOrigin> {
    if a.is_empty() && b.is_empty() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for (&k, va) in a {
        let vb = b.get(&k).unwrap_or(&SgprOrigin::Unknown);
        let merged = meet_origin(va, vb);
        if is_tracked_vgpr_origin(&merged, k, const_vgprs) {
            out.extend([(k, merged)]);
        }
    }
    for (&k, vb) in b {
        if a.contains_key(&k) {
            continue;
        }
        let merged = meet_origin(&SgprOrigin::Unknown, vb);
        if is_tracked_vgpr_origin(&merged, k, const_vgprs) {
            out.extend([(k, merged)]);
        }
    }
    out
}

pub(crate) fn meet_active_vgprs(
    a: &ActiveVgprs,
    b: &ActiveVgprs,
    const_vgprs: &BTreeSet<u8>,
) -> ActiveVgprs {
    match (a, b) {
        (ActiveVgprs::Empty, other) | (other, ActiveVgprs::Empty) => other.clone(),
        (ActiveVgprs::Active(ma), ActiveVgprs::Active(mb)) => {
            ActiveVgprs::Active(meet_vgpr_maps(ma, mb, const_vgprs))
        }
    }
}

pub(crate) fn deepest_enclosing(
    saved: &BTreeMap<u8, ExecFrame>,
    enclosing: &BTreeSet<u8>,
) -> Option<u8> {
    enclosing
        .iter()
        .copied()
        .filter_map(|r| saved.get(&r).map(|f| (f.enclosing.len(), r)))
        .max()
        .map(|(_, r)| r)
}

fn absorb_dropped_frame(
    saved: &mut BTreeMap<u8, ExecFrame>,
    untracked: &mut ActiveVgprs,
    dropped: &ExecFrame,
    const_vgprs: &BTreeSet<u8>,
) {
    if let Some(parent) = deepest_enclosing(saved, &dropped.enclosing)
        && let Some(p_frame) = saved.get_mut(&parent)
    {
        p_frame.inactive_vgprs = meet_active_vgprs(
            &p_frame.inactive_vgprs,
            &dropped.inactive_vgprs,
            const_vgprs,
        );
    } else {
        *untracked = meet_active_vgprs(untracked, &dropped.inactive_vgprs, const_vgprs);
    }
}

pub(crate) fn meet_exec_vgpr_states(
    a: &ExecVgprState,
    b: &ExecVgprState,
    const_vgprs: &BTreeSet<u8>,
) -> ExecVgprState {
    let mut untracked = meet_active_vgprs(&a.untracked, &b.untracked, const_vgprs);
    let mut saved = BTreeMap::new();
    for (&reg, fa) in &a.saved {
        if let Some(fb) = b.saved.get(&reg) {
            let enclosing: BTreeSet<u8> = fa
                .enclosing
                .intersection(&fb.enclosing)
                .copied()
                .filter(|k| a.saved.contains_key(k) && b.saved.contains_key(k))
                .collect();
            saved.extend([(
                reg,
                ExecFrame {
                    inactive_vgprs: meet_active_vgprs(
                        &fa.inactive_vgprs,
                        &fb.inactive_vgprs,
                        const_vgprs,
                    ),
                    exec_may_be_zero: fa.exec_may_be_zero || fb.exec_may_be_zero,
                    covers_live_mask: fa.covers_live_mask && fb.covers_live_mask,
                    enclosing,
                },
            )]);
        }
    }
    for (&reg, fa) in &a.saved {
        if !b.saved.contains_key(&reg) {
            absorb_dropped_frame(&mut saved, &mut untracked, fa, const_vgprs);
        }
    }
    for (&reg, fb) in &b.saved {
        if !a.saved.contains_key(&reg) {
            absorb_dropped_frame(&mut saved, &mut untracked, fb, const_vgprs);
        }
    }
    let top_save = if a.top_save == b.top_save {
        a.top_save.filter(|&r| {
            saved.get(&r).is_some_and(|f| {
                saved
                    .keys()
                    .all(|&other| other == r || f.enclosing.contains(&other))
            })
        })
    } else {
        None
    };
    let live_mask = meet_live_mask(a.live_mask.as_ref(), b.live_mask.as_ref());
    if live_mask.is_none() {
        for frame in saved.values_mut() {
            frame.covers_live_mask = false;
        }
    }
    ExecVgprState {
        active: meet_active_vgprs(&a.active, &b.active, const_vgprs),
        saved,
        top_save,
        untracked,
        has_entry_inactive_lanes: a.has_entry_inactive_lanes || b.has_entry_inactive_lanes,
        exec_may_be_zero: a.exec_may_be_zero || b.exec_may_be_zero,
        live_mask,
    }
}

pub(crate) fn apply_cond_edge_exec(
    cond: BranchCondKind,
    side: EdgeSide,
    src_idx: usize,
    guards: &VgprGuardAnalysis,
    edge_state: &mut DescriptorFlowState,
) -> bool {
    if matches!(
        (cond, side),
        (BranchCondKind::Scc0, EdgeSide::False) | (BranchCondKind::Scc1, EdgeSide::True)
    ) && let Some(lm) = edge_state.exec.live_mask.as_mut()
        && lm.scc_is_nonzero
    {
        lm.nonzero = true;
    }
    match (cond, side) {
        (BranchCondKind::Execz, EdgeSide::True) | (BranchCondKind::Execnz, EdgeSide::False) => {
            edge_state.on_exec_zero();
        }
        (BranchCondKind::Execz, EdgeSide::False) | (BranchCondKind::Execnz, EdgeSide::True) => {
            edge_state.on_exec_nonzero();
        }
        (BranchCondKind::Scc0, EdgeSide::True) | (BranchCondKind::Scc1, EdgeSide::False)
            if guards.scc_is_exec_nonzero[src_idx] =>
        {
            edge_state.on_exec_zero();
        }
        (BranchCondKind::Scc0, EdgeSide::False) | (BranchCondKind::Scc1, EdgeSide::True)
            if guards.scc_is_exec_nonzero[src_idx] =>
        {
            if matches!(edge_state.exec.active, ActiveVgprs::Empty) {
                return false;
            }
            edge_state.on_exec_nonzero();
        }
        (BranchCondKind::Vccnz, EdgeSide::True) | (BranchCondKind::Vccz, EdgeSide::False)
            if guards.vcc_subset_of_exec[src_idx] =>
        {
            if matches!(edge_state.exec.active, ActiveVgprs::Empty) {
                return false;
            }
            edge_state.on_exec_nonzero();
        }
        _ => {}
    }
    true
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct LiveMask {
    pub(crate) reg: u8,
    pub(crate) nonzero: bool,
    pub(crate) subset_of_exec: bool,
    pub(crate) scc_is_nonzero: bool,
    pub(crate) wqm_regs: BTreeSet<u8>,
}

pub(crate) fn meet_live_mask(a: Option<&LiveMask>, b: Option<&LiveMask>) -> Option<LiveMask> {
    let (Some(a), Some(b)) = (a, b) else {
        return None;
    };
    if a.reg != b.reg {
        return None;
    }
    Some(LiveMask {
        reg: a.reg,
        nonzero: a.nonzero && b.nonzero,
        subset_of_exec: a.subset_of_exec && b.subset_of_exec,
        scc_is_nonzero: a.scc_is_nonzero && b.scc_is_nonzero,
        wqm_regs: a.wqm_regs.intersection(&b.wqm_regs).copied().collect(),
    })
}

pub(crate) fn live_mask_on_sgpr_write(
    live_mask: &mut Option<LiveMask>,
    w_start: u8,
    w_end: u8,
    exec_width: u8,
) {
    let Some(lm) = live_mask.as_mut() else {
        return;
    };
    if ranges_overlap(lm.reg, lm.reg.saturating_add(exec_width), w_start, w_end) {
        *live_mask = None;
        return;
    }
    lm.wqm_regs
        .retain(|&r| !ranges_overlap(r, r.saturating_add(exec_width), w_start, w_end));
}

pub(crate) fn update_live_mask_non_exec(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    live_mask: &mut Option<LiveMask>,
) {
    let Some(lm) = live_mask.as_mut() else {
        return;
    };
    let w = wave_size_lane_dwords(wave_size);
    match *kind {
        Gfx10InstKind::Sop1 {
            op: op @ (SOP1_OP_WQM_B32 | SOP1_OP_WQM_B64),
            sdst: ScalarDst::Sgpr(dst),
            src0: SrcOperand::Sgpr(src),
        } if matches_wave_width(sop1_is_64bit(op), wave_size) && src == lm.reg => {
            if ranges_overlap(lm.reg, lm.reg.saturating_add(w), dst, dst.saturating_add(w)) {
                *live_mask = None;
            } else {
                lm.wqm_regs.retain(|&r| {
                    !ranges_overlap(r, r.saturating_add(w), dst, dst.saturating_add(w))
                });
                lm.wqm_regs.extend([dst]);
                lm.scc_is_nonzero = false;
            }
            return;
        }
        Gfx10InstKind::Sop2 {
            op,
            sdst: ScalarDst::Sgpr(dst),
            src0,
            src1,
        } if dst == lm.reg
            && matches_wave_width(sop2_is_64bit(op), wave_size)
            && matches!(
                (BitwiseOp::from_sop2(op), src0, src1),
                (Some(BitwiseOp::Andn2 | BitwiseOp::And), SrcOperand::Sgpr(s), _)
                    | (Some(BitwiseOp::And), _, SrcOperand::Sgpr(s))
                    if s == lm.reg
            ) =>
        {
            lm.nonzero = false;
            lm.wqm_regs.clear();
            lm.scc_is_nonzero = true;
            return;
        }
        _ => {}
    }
    if let Some((ws, we)) = inst_written_sgpr_range(kind, wave_size) {
        live_mask_on_sgpr_write(live_mask, ws, we, w);
    }
    if let Some(lm) = live_mask.as_mut()
        && inst_scalar_effects(kind, wave_size)
            .may_writes
            .contains(BIT_SCC)
    {
        lm.scc_is_nonzero = false;
    }
}

pub(crate) fn detect_vcc_subset_of_exec(insts: &[DecodedInst], wave_size: WaveSize) -> bool {
    let mut sub = false;
    for inst in insts {
        match inst.kind {
            Gfx10InstKind::Vop { op, sdst, .. }
                if op < VOP2_BASE
                    && !vopc_writes_exec(op.to_le_bytes()[0])
                    && matches!(sdst, None | Some(ScalarDst::VccLo)) =>
            {
                sub = true;
            }
            Gfx10InstKind::Sop1 {
                op: op @ (SOP1_OP_MOV_B32 | SOP1_OP_MOV_B64),
                sdst: ScalarDst::VccLo,
                src0: SrcOperand::ExecLo,
            } if matches_wave_width(sop1_is_64bit(op), wave_size) => {
                sub = true;
            }
            Gfx10InstKind::Sop2 {
                op,
                sdst: ScalarDst::VccLo,
                src0,
                src1,
            } if matches_wave_width(sop2_is_64bit(op), wave_size) => {
                sub = match (BitwiseOp::from_sop2(op), src0, src1) {
                    (Some(BitwiseOp::And | BitwiseOp::Andn2), SrcOperand::ExecLo, _)
                    | (Some(BitwiseOp::And), _, SrcOperand::ExecLo) => true,
                    (Some(BitwiseOp::And | BitwiseOp::Andn2), SrcOperand::VccLo, _)
                    | (Some(BitwiseOp::And), _, SrcOperand::VccLo) => sub,
                    _ => false,
                };
            }
            ref other => {
                if inst_scalar_effects(other, wave_size)
                    .may_writes
                    .intersects(ScalarBits::VCC)
                    || inst_writes_exec(other)
                {
                    sub = false;
                }
            }
        }
    }
    sub
}

pub(crate) fn detect_scc_is_exec_nonzero(insts: &[DecodedInst], wave_size: WaveSize) -> bool {
    let mut is_exec_nz = false;
    for inst in insts {
        match inst.kind {
            Gfx10InstKind::Sop1 { op, sdst, .. }
                if (sop1_writes_exec(op)
                    || (matches!(op, SOP1_OP_WQM_B32 | SOP1_OP_WQM_B64)
                        && sdst == ScalarDst::ExecLo))
                    && matches_wave_width(sop1_is_64bit(op), wave_size) =>
            {
                is_exec_nz = true;
            }
            Gfx10InstKind::Sop2 {
                op,
                sdst: ScalarDst::ExecLo,
                ..
            } if BitwiseOp::from_sop2(op).is_some()
                && matches_wave_width(sop2_is_64bit(op), wave_size) =>
            {
                is_exec_nz = true;
            }
            ref other => {
                if inst_writes_exec(other)
                    || inst_scalar_effects(other, wave_size)
                        .may_writes
                        .contains(BIT_SCC)
                {
                    is_exec_nz = false;
                }
            }
        }
    }
    is_exec_nz
}
