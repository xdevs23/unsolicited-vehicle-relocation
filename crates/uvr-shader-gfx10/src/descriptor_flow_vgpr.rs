// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::WaveSize;

use crate::decoder_inst::Gfx10InstKind;
use crate::descriptor_flow::DescriptorHeapKind;
use crate::descriptor_flow_handle::{CleanHandleOp, classify_clean_handle_op};
use crate::descriptor_flow_lattice::{
    ConflictSources, SgprFlowState, SgprOrigin, eval_src32, eval_src64, meet_flow_states,
    meet_origin,
};
use crate::descriptor_track::ranges_overlap;
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, VOP2_BASE, sop1_writes_exec, vopc_writes_exec,
};
use crate::operand::{OutputModifier, ScalarDst, SrcOperand, Vop3Modifiers};
use crate::vgpr_effects::{VgprWriteRange, inst_is_partial_vgpr_write, inst_written_vgpr_range};

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct DescriptorFlowState {
    pub(crate) sgprs: SgprFlowState,
    pub(crate) vgprs: BTreeMap<u8, SgprOrigin>,
    pub(crate) spill_lanes: BTreeMap<(u8, u8), SgprOrigin>,
    pub(crate) exec_may_be_partial: bool,
}

impl DescriptorFlowState {
    pub(crate) const fn from_sgprs(sgprs: SgprFlowState) -> Self {
        Self {
            sgprs,
            vgprs: BTreeMap::new(),
            spill_lanes: BTreeMap::new(),
            exec_may_be_partial: false,
        }
    }

    pub(crate) fn sgpr(&self, reg: u8) -> &SgprOrigin {
        self.sgprs
            .get(usize::from(reg))
            .unwrap_or(&SgprOrigin::Unknown)
    }

    pub(crate) fn vgpr(&self, reg: u8) -> &SgprOrigin {
        self.vgprs.get(&reg).unwrap_or(&SgprOrigin::Unknown)
    }

    pub(crate) fn spill_lane(&self, reg: u8, lane: u8) -> &SgprOrigin {
        self.spill_lanes
            .get(&(reg, lane))
            .unwrap_or(&SgprOrigin::Unknown)
    }

    fn set_vgpr_entry(&mut self, reg: u8, origin: SgprOrigin) {
        if is_tracked_vgpr_origin(&origin) {
            self.vgprs.extend([(reg, origin)]);
        } else {
            self.vgprs.retain(|&k, _| k != reg);
        }
    }

    fn write_vgpr(&mut self, reg: u8, origin: SgprOrigin) {
        if self.exec_may_be_partial {
            let merged = meet_origin(self.vgpr(reg), &origin);
            self.set_vgpr_entry(reg, merged);
        } else {
            self.spill_lanes.retain(|&(v, _), _| v != reg);
            self.set_vgpr_entry(reg, origin);
        }
    }

    fn set_spill_lane(&mut self, reg: u8, lane: u8, origin: SgprOrigin) {
        if let Some(existing) = self.vgprs.get(&reg).cloned() {
            let merged = meet_origin(&existing, &origin);
            self.set_vgpr_entry(reg, merged);
        }
        if origin == SgprOrigin::Unknown {
            self.spill_lanes.retain(|&k, _| k != (reg, lane));
        } else {
            self.spill_lanes.extend([((reg, lane), origin)]);
        }
    }

    fn overwrite_vgpr_range(&mut self, start: u8, count: u8, partial: bool) {
        if count == 0 {
            return;
        }
        let end = start.saturating_add(count);
        if partial || self.exec_may_be_partial {
            for reg in start..end {
                if let Some(existing) = self.vgprs.get(&reg).cloned() {
                    let merged = meet_origin(&existing, &SgprOrigin::Unknown);
                    self.set_vgpr_entry(reg, merged);
                }
            }
            for (&(v, _), val) in &mut self.spill_lanes {
                if ranges_overlap(v, v.saturating_add(1), start, end) {
                    *val = meet_origin(val, &SgprOrigin::Unknown);
                }
            }
            self.spill_lanes.retain(|_, o| *o != SgprOrigin::Unknown);
        } else {
            self.vgprs
                .retain(|&v, _| !ranges_overlap(v, v.saturating_add(1), start, end));
            self.spill_lanes
                .retain(|&(v, _), _| !ranges_overlap(v, v.saturating_add(1), start, end));
        }
    }

    fn overwrite_vgpr_from(&mut self, base: u8, partial: bool) {
        if partial || self.exec_may_be_partial {
            let regs: Vec<u8> = self.vgprs.keys().copied().filter(|&v| v >= base).collect();
            for reg in regs {
                if let Some(existing) = self.vgprs.get(&reg).cloned() {
                    let merged = meet_origin(&existing, &SgprOrigin::Unknown);
                    self.set_vgpr_entry(reg, merged);
                }
            }
            for (&(v, _), val) in &mut self.spill_lanes {
                if v >= base {
                    *val = meet_origin(val, &SgprOrigin::Unknown);
                }
            }
            self.spill_lanes.retain(|_, o| *o != SgprOrigin::Unknown);
        } else {
            self.vgprs.retain(|&v, _| v < base);
            self.spill_lanes.retain(|&(v, _), _| v < base);
        }
    }

    pub(crate) fn vgpr_has_sampler_spill(&self, reg: u8) -> bool {
        self.spill_lanes
            .iter()
            .any(|(&(v, _), origin)| v == reg && origin_contains_sampler_heap(origin))
    }

    pub(crate) fn vgpr_holds_sampler_heap(&self, reg: u8) -> bool {
        origin_contains_sampler_heap(self.vgpr(reg)) || self.vgpr_has_sampler_spill(reg)
    }
}

pub(crate) const fn is_exact_sampler_heap_origin(origin: &SgprOrigin) -> bool {
    matches!(
        origin,
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Sampler,
            ..
        }
    )
}

pub(crate) const fn is_exact_sampler_heap_lane(origin: &SgprOrigin, expected_lane: u8) -> bool {
    matches!(
        origin,
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Sampler,
            lane,
        } if *lane == expected_lane
    )
}

pub(crate) const fn origin_contains_sampler_heap(origin: &SgprOrigin) -> bool {
    match origin {
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Sampler,
            ..
        } => true,
        SgprOrigin::Conflict(flags) => flags.contains(ConflictSources::SAMPLER_HEAP_FETCH),
        _ => false,
    }
}

const fn is_tracked_vgpr_origin(origin: &SgprOrigin) -> bool {
    match origin {
        SgprOrigin::Const(_) | SgprOrigin::Unknown => false,
        SgprOrigin::Conflict(flags) => flags.intersects(ConflictSources::TRACKED_VGPR_SOURCES),
        _ => true,
    }
}

fn meet_origin_map<K: Ord + Copy>(
    a: &BTreeMap<K, SgprOrigin>,
    b: &BTreeMap<K, SgprOrigin>,
    keep: impl Fn(&SgprOrigin) -> bool,
) -> BTreeMap<K, SgprOrigin> {
    if a.is_empty() && b.is_empty() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for (&k, va) in a {
        let vb = b.get(&k).unwrap_or(&SgprOrigin::Unknown);
        let merged = meet_origin(va, vb);
        if keep(&merged) {
            out.extend([(k, merged)]);
        }
    }
    for (&k, vb) in b {
        if a.contains_key(&k) {
            continue;
        }
        let merged = meet_origin(&SgprOrigin::Unknown, vb);
        if keep(&merged) {
            out.extend([(k, merged)]);
        }
    }
    out
}

pub(crate) fn meet_descriptor_flow_states(
    a: &DescriptorFlowState,
    b: &DescriptorFlowState,
) -> DescriptorFlowState {
    DescriptorFlowState {
        sgprs: meet_flow_states(&a.sgprs, &b.sgprs),
        vgprs: meet_origin_map(&a.vgprs, &b.vgprs, is_tracked_vgpr_origin),
        spill_lanes: meet_origin_map(&a.spill_lanes, &b.spill_lanes, |o| {
            *o != SgprOrigin::Unknown
        }),
        exec_may_be_partial: a.exec_may_be_partial || b.exec_may_be_partial,
    }
}

pub(crate) fn const_lane_index(src: Option<SrcOperand>, wave_size: WaveSize) -> Option<u8> {
    let lanes = wave_size.lanes();
    match src {
        Some(SrcOperand::InlineInt(n)) if n >= 0 => u32::try_from(n)
            .ok()
            .filter(|&v| v < lanes)
            .and_then(|v| u8::try_from(v).ok()),
        Some(SrcOperand::Literal(n)) if n < lanes => u8::try_from(n).ok(),
        _ => None,
    }
}

pub(crate) const fn vop_has_modifiers(modifiers: Vop3Modifiers) -> bool {
    modifiers.clamp
        || !matches!(modifiers.omod, OutputModifier::None)
        || modifiers.opsel != 0
        || modifiers.src[0].abs
        || modifiers.src[0].neg
        || modifiers.src[1].abs
        || modifiers.src[1].neg
        || modifiers.src[2].abs
        || modifiers.src[2].neg
}

pub(crate) const fn vop_has_dpp_or_sdwa(src0: SrcOperand) -> bool {
    matches!(
        src0,
        SrcOperand::Dpp16(_) | SrcOperand::Dpp8(_) | SrcOperand::Sdwa(_)
    )
}

pub(crate) fn eval_val32(src: SrcOperand, state: &DescriptorFlowState) -> SgprOrigin {
    match src {
        SrcOperand::Vgpr(reg) => state.vgpr(reg).clone(),
        other => eval_src32(other, &state.sgprs),
    }
}

pub(crate) fn eval_val64(src: SrcOperand, state: &DescriptorFlowState) -> (SgprOrigin, SgprOrigin) {
    match src {
        SrcOperand::Vgpr(reg) => (
            state.vgpr(reg).clone(),
            state.vgpr(reg.saturating_add(1)).clone(),
        ),
        other => eval_src64(other, &state.sgprs),
    }
}

fn write_sgpr(state: &mut DescriptorFlowState, reg: u8, val: SgprOrigin) {
    if let Some(slot) = state.sgprs.get_mut(usize::from(reg)) {
        *slot = val;
    }
}

fn update_exec_mask_state(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    state: &mut DescriptorFlowState,
) {
    let restores_full_exec = match *kind {
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B32,
            sdst: ScalarDst::ExecLo,
            src0: SrcOperand::InlineInt(-1) | SrcOperand::Literal(u32::MAX),
        } => wave_size == WaveSize::Wave32,
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B64,
            sdst: ScalarDst::ExecLo,
            src0: SrcOperand::InlineInt(-1),
        } => true,
        _ => false,
    };
    if restores_full_exec {
        state.exec_may_be_partial = false;
        return;
    }
    let writes_exec = match *kind {
        Gfx10InstKind::Sop1 { op, sdst, .. } => sop1_writes_exec(op) || sdst.is_exec(),
        Gfx10InstKind::Sop2 { sdst, .. } | Gfx10InstKind::Sopk { sdst, .. } => sdst.is_exec(),
        Gfx10InstKind::Smem { sdata, .. } => sdata.is_exec(),
        Gfx10InstKind::Vop { op, sdst, .. } => {
            (op < VOP2_BASE && vopc_writes_exec(op.to_le_bytes()[0]))
                || sdst.is_some_and(ScalarDst::is_exec)
        }
        _ => false,
    };
    if writes_exec {
        state.exec_may_be_partial = true;
    }
}

fn apply_clean_handle_op(op: CleanHandleOp, state: &mut DescriptorFlowState) -> bool {
    match op {
        CleanHandleOp::ScalarMove | CleanHandleOp::CompareOnly => false,
        CleanHandleOp::ScalarCmov32 { dst, src0 } => {
            let val = meet_origin(state.sgpr(dst), &eval_src32(src0, &state.sgprs));
            write_sgpr(state, dst, val);
            true
        }
        CleanHandleOp::ScalarCmov64 { dst, src0 } => {
            let (lo, hi) = eval_src64(src0, &state.sgprs);
            let next_lo = meet_origin(state.sgpr(dst), &lo);
            let next_hi = meet_origin(state.sgpr(dst.saturating_add(1)), &hi);
            write_sgpr(state, dst, next_lo);
            write_sgpr(state, dst.saturating_add(1), next_hi);
            true
        }
        CleanHandleOp::ScalarCselect32 { dst, src0, src1 } => {
            let val = meet_origin(
                &eval_src32(src0, &state.sgprs),
                &eval_src32(src1, &state.sgprs),
            );
            write_sgpr(state, dst, val);
            true
        }
        CleanHandleOp::ScalarCselect64 { dst, src0, src1 } => {
            let (lo0, hi0) = eval_src64(src0, &state.sgprs);
            let (lo1, hi1) = eval_src64(src1, &state.sgprs);
            write_sgpr(state, dst, meet_origin(&lo0, &lo1));
            write_sgpr(state, dst.saturating_add(1), meet_origin(&hi0, &hi1));
            true
        }
        CleanHandleOp::WriteLane { vdst, src0, lane } => {
            let val = eval_val32(src0, state);
            state.set_spill_lane(vdst, lane, val);
            true
        }
        CleanHandleOp::ReadLane { sdst, vsrc, lane } => {
            if let Some(dst) = sdst {
                let val = state
                    .spill_lanes
                    .get(&(vsrc, lane))
                    .unwrap_or_else(|| state.vgpr(vsrc))
                    .clone();
                write_sgpr(state, dst, val);
            }
            true
        }
        CleanHandleOp::ReadFirstLane { sdst, src0 } => {
            let val = eval_val32(src0, state);
            write_sgpr(state, sdst, val);
            true
        }
        CleanHandleOp::VgprMov { vdst, src0 } => {
            let val = eval_val32(src0, state);
            state.write_vgpr(vdst, val);
            true
        }
        CleanHandleOp::VgprCndMask { vdst, src0, src1 } => {
            let merged = meet_origin(&eval_val32(src0, state), &eval_val32(src1, state));
            state.write_vgpr(vdst, merged);
            true
        }
        CleanHandleOp::VgprSwap { vdst, src_v } => {
            let a = state.vgpr(vdst).clone();
            let b = state.vgpr(src_v).clone();
            state.write_vgpr(vdst, b);
            state.write_vgpr(src_v, a);
            true
        }
    }
}

pub(crate) fn step_handle_transport(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    state: &mut DescriptorFlowState,
) -> bool {
    let handled = classify_clean_handle_op(kind, state, wave_size)
        .is_some_and(|op| apply_clean_handle_op(op, state));
    if !handled && (!state.vgprs.is_empty() || !state.spill_lanes.is_empty()) {
        let partial = inst_is_partial_vgpr_write(kind);
        match inst_written_vgpr_range(kind) {
            VgprWriteRange::None => {}
            VgprWriteRange::Range(start, count) => {
                state.overwrite_vgpr_range(start, count, partial);
            }
            VgprWriteRange::FromBase(base) => state.overwrite_vgpr_from(base, partial),
        }
    }
    update_exec_mask_state(kind, wave_size, state);
    handled
}
