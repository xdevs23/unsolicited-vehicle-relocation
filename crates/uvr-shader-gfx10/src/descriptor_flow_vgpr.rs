// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use uvr_shader_core::WaveSize;

use crate::decoder_inst::Gfx10InstKind;
use crate::descriptor_flow::DescriptorHeapKind;
use crate::descriptor_flow_exec::{
    ActiveVgprs, ExecVgprState, is_tracked_vgpr_origin, meet_exec_vgpr_states, update_exec_state,
};
use crate::descriptor_flow_handle::{CleanHandleOp, classify_clean_handle_op};
use crate::descriptor_flow_lattice::{
    ConflictSources, SgprFlowState, SgprOrigin, eval_src32, eval_src64, meet_flow_states,
    meet_origin, set_sgpr,
};
use crate::descriptor_track::ranges_overlap;
use crate::operand::{OutputModifier, SrcOperand, Vop3Modifiers};
use crate::vgpr_effects::{VgprWriteRange, inst_is_partial_vgpr_write, inst_written_vgpr_range};

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct DescriptorFlowState {
    pub(crate) sgprs: Arc<SgprFlowState>,
    pub(crate) exec: ExecVgprState,
    pub(crate) spill_lanes: BTreeMap<(u8, u8), SgprOrigin>,
}

impl DescriptorFlowState {
    pub(crate) fn from_sgprs(sgprs: SgprFlowState) -> Self {
        Self {
            sgprs: Arc::new(sgprs),
            exec: ExecVgprState::new(),
            spill_lanes: BTreeMap::new(),
        }
    }

    pub(crate) fn sgpr(&self, reg: u8) -> &SgprOrigin {
        self.sgprs
            .get(usize::from(reg))
            .unwrap_or(&SgprOrigin::Unknown)
    }

    pub(crate) fn vgpr(&self, reg: u8) -> &SgprOrigin {
        match &self.exec.active {
            ActiveVgprs::Empty => &SgprOrigin::Unknown,
            ActiveVgprs::Active(map) => map.get(&reg).unwrap_or(&SgprOrigin::Unknown),
        }
    }

    pub(crate) fn active_vgpr_keys(&self) -> impl Iterator<Item = u8> + '_ {
        match &self.exec.active {
            ActiveVgprs::Empty => None.into_iter().flatten(),
            ActiveVgprs::Active(map) => Some(map.keys().copied()).into_iter().flatten(),
        }
    }

    pub(crate) fn spill_lane(&self, reg: u8, lane: u8) -> &SgprOrigin {
        self.spill_lanes
            .get(&(reg, lane))
            .unwrap_or(&SgprOrigin::Unknown)
    }

    pub(crate) fn on_exec_zero(&mut self) {
        self.exec.active = ActiveVgprs::Empty;
        self.exec.exec_may_be_zero = true;
        if let Some(lm) = self.exec.live_mask.as_mut() {
            lm.subset_of_exec = false;
        }
    }

    pub(crate) const fn on_exec_nonzero(&mut self) {
        self.exec.exec_may_be_zero = false;
    }

    fn set_active_vgpr_entry(&mut self, reg: u8, origin: SgprOrigin, const_vgprs: &BTreeSet<u8>) {
        let ActiveVgprs::Active(map) = &mut self.exec.active else {
            return;
        };
        if is_tracked_vgpr_origin(&origin, reg, const_vgprs) {
            map.extend([(reg, origin)]);
        } else {
            map.retain(|&k, _| k != reg);
        }
    }

    fn write_vgpr(&mut self, reg: u8, origin: SgprOrigin, const_vgprs: &BTreeSet<u8>) {
        if matches!(self.exec.active, ActiveVgprs::Empty) {
            return;
        }
        self.spill_lanes.retain(|&(v, _), _| v != reg);
        self.set_active_vgpr_entry(reg, origin, const_vgprs);
    }

    fn set_spill_lane(
        &mut self,
        reg: u8,
        lane: u8,
        origin: SgprOrigin,
        const_vgprs: &BTreeSet<u8>,
    ) {
        if let ActiveVgprs::Active(map) = &self.exec.active
            && let Some(existing) = map.get(&reg).cloned()
        {
            let merged = meet_origin(&existing, &origin);
            self.set_active_vgpr_entry(reg, merged, const_vgprs);
        }
        if origin == SgprOrigin::Unknown {
            self.spill_lanes.retain(|&k, _| k != (reg, lane));
        } else {
            self.spill_lanes.extend([((reg, lane), origin)]);
        }
    }

    fn overwrite_vgpr_range(
        &mut self,
        start: u8,
        count: u8,
        partial: bool,
        const_vgprs: &BTreeSet<u8>,
    ) {
        if count == 0 || matches!(self.exec.active, ActiveVgprs::Empty) {
            return;
        }
        let end = start.saturating_add(count);
        if partial {
            for reg in start..end {
                let existing = match &self.exec.active {
                    ActiveVgprs::Active(map) => map.get(&reg).cloned(),
                    ActiveVgprs::Empty => None,
                };
                if let Some(existing) = existing {
                    let merged = meet_origin(&existing, &SgprOrigin::Unknown);
                    self.set_active_vgpr_entry(reg, merged, const_vgprs);
                }
            }
            for (&(v, _), val) in &mut self.spill_lanes {
                if ranges_overlap(v, v.saturating_add(1), start, end) {
                    *val = meet_origin(val, &SgprOrigin::Unknown);
                }
            }
            self.spill_lanes.retain(|_, o| *o != SgprOrigin::Unknown);
        } else {
            if let ActiveVgprs::Active(map) = &mut self.exec.active {
                map.retain(|&v, _| !ranges_overlap(v, v.saturating_add(1), start, end));
            }
            self.spill_lanes
                .retain(|&(v, _), _| !ranges_overlap(v, v.saturating_add(1), start, end));
        }
    }

    fn overwrite_vgpr_from(&mut self, base: u8, partial: bool, const_vgprs: &BTreeSet<u8>) {
        if matches!(self.exec.active, ActiveVgprs::Empty) {
            return;
        }
        if partial {
            let regs: Vec<u8> = self.active_vgpr_keys().filter(|&v| v >= base).collect();
            for reg in regs {
                let existing = match &self.exec.active {
                    ActiveVgprs::Active(map) => map.get(&reg).cloned(),
                    ActiveVgprs::Empty => None,
                };
                if let Some(existing) = existing {
                    let merged = meet_origin(&existing, &SgprOrigin::Unknown);
                    self.set_active_vgpr_entry(reg, merged, const_vgprs);
                }
            }
            for (&(v, _), val) in &mut self.spill_lanes {
                if v >= base {
                    *val = meet_origin(val, &SgprOrigin::Unknown);
                }
            }
            self.spill_lanes.retain(|_, o| *o != SgprOrigin::Unknown);
        } else {
            if let ActiveVgprs::Active(map) = &mut self.exec.active {
                map.retain(|&v, _| v < base);
            }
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

    pub(crate) fn vgpr_holds_sampler_in_any_lane(&self, reg: u8) -> bool {
        let map_has = |vgprs: &ActiveVgprs| match vgprs {
            ActiveVgprs::Empty => false,
            ActiveVgprs::Active(map) => map.get(&reg).is_some_and(origin_contains_sampler_heap),
        };
        map_has(&self.exec.active)
            || map_has(&self.exec.untracked)
            || self.exec.saved.values().any(|f| map_has(&f.inactive_vgprs))
    }

    pub(crate) fn vgpr_in_any_lane(&self, reg: u8) -> SgprOrigin {
        let mut merged: Option<SgprOrigin> = None;
        let mut include = |vgprs: &ActiveVgprs| {
            if let ActiveVgprs::Active(map) = vgprs {
                let origin = map.get(&reg).unwrap_or(&SgprOrigin::Unknown);
                merged = Some(match merged.as_ref() {
                    Some(prev) => meet_origin(prev, origin),
                    None => origin.clone(),
                });
            }
        };
        include(&self.exec.active);
        include(&self.exec.untracked);
        for frame in self.exec.saved.values() {
            include(&frame.inactive_vgprs);
        }
        merged.unwrap_or(SgprOrigin::Unknown)
    }

    pub(crate) fn any_lane_sampler_vgprs(&self) -> BTreeSet<u8> {
        let mut regs = BTreeSet::new();
        let mut collect = |vgprs: &ActiveVgprs| {
            if let ActiveVgprs::Active(map) = vgprs {
                for (&reg, origin) in map {
                    if origin_contains_sampler_heap(origin) {
                        regs.extend([reg]);
                    }
                }
            }
        };
        collect(&self.exec.active);
        collect(&self.exec.untracked);
        for frame in self.exec.saved.values() {
            collect(&frame.inactive_vgprs);
        }
        for (&(reg, _), origin) in &self.spill_lanes {
            if origin_contains_sampler_heap(origin) {
                regs.extend([reg]);
            }
        }
        regs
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

fn meet_spill_maps(
    a: &BTreeMap<(u8, u8), SgprOrigin>,
    b: &BTreeMap<(u8, u8), SgprOrigin>,
) -> BTreeMap<(u8, u8), SgprOrigin> {
    if a.is_empty() && b.is_empty() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for (&k, va) in a {
        let vb = b.get(&k).unwrap_or(&SgprOrigin::Unknown);
        let merged = meet_origin(va, vb);
        if merged != SgprOrigin::Unknown {
            out.extend([(k, merged)]);
        }
    }
    for (&k, vb) in b {
        if a.contains_key(&k) {
            continue;
        }
        let merged = meet_origin(&SgprOrigin::Unknown, vb);
        if merged != SgprOrigin::Unknown {
            out.extend([(k, merged)]);
        }
    }
    out
}

pub(crate) fn meet_descriptor_flow_states(
    a: &DescriptorFlowState,
    b: &DescriptorFlowState,
    const_vgprs: &BTreeSet<u8>,
) -> DescriptorFlowState {
    DescriptorFlowState {
        sgprs: meet_flow_states(&a.sgprs, &b.sgprs),
        exec: meet_exec_vgpr_states(&a.exec, &b.exec, const_vgprs),
        spill_lanes: meet_spill_maps(&a.spill_lanes, &b.spill_lanes),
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

fn apply_clean_handle_op(
    op: CleanHandleOp,
    state: &mut DescriptorFlowState,
    const_vgprs: &BTreeSet<u8>,
) -> bool {
    match op {
        CleanHandleOp::ScalarMove | CleanHandleOp::CompareOnly => false,
        CleanHandleOp::ScalarCmov32 { dst, src0 } => {
            let val = meet_origin(state.sgpr(dst), &eval_src32(src0, &state.sgprs));
            set_sgpr(&mut state.sgprs, dst, val);
            true
        }
        CleanHandleOp::ScalarCmov64 { dst, src0 } => {
            let (lo, hi) = eval_src64(src0, &state.sgprs);
            let next_lo = meet_origin(state.sgpr(dst), &lo);
            let next_hi = meet_origin(state.sgpr(dst.saturating_add(1)), &hi);
            set_sgpr(&mut state.sgprs, dst, next_lo);
            set_sgpr(&mut state.sgprs, dst.saturating_add(1), next_hi);
            true
        }
        CleanHandleOp::ScalarCselect32 { dst, src0, src1 } => {
            let val = meet_origin(
                &eval_src32(src0, &state.sgprs),
                &eval_src32(src1, &state.sgprs),
            );
            set_sgpr(&mut state.sgprs, dst, val);
            true
        }
        CleanHandleOp::ScalarCselect64 { dst, src0, src1 } => {
            let (lo0, hi0) = eval_src64(src0, &state.sgprs);
            let (lo1, hi1) = eval_src64(src1, &state.sgprs);
            set_sgpr(&mut state.sgprs, dst, meet_origin(&lo0, &lo1));
            set_sgpr(
                &mut state.sgprs,
                dst.saturating_add(1),
                meet_origin(&hi0, &hi1),
            );
            true
        }
        CleanHandleOp::WriteLane { vdst, src0, lane } => {
            let val = eval_val32(src0, state);
            state.set_spill_lane(vdst, lane, val, const_vgprs);
            true
        }
        CleanHandleOp::ReadLane { sdst, vsrc, lane } => {
            if let Some(dst) = sdst {
                let any_lane = state.vgpr_in_any_lane(vsrc);
                let val = match state.spill_lanes.get(&(vsrc, lane)) {
                    Some(spilled) => {
                        if origin_contains_sampler_heap(&any_lane) {
                            meet_origin(spilled, &any_lane)
                        } else {
                            spilled.clone()
                        }
                    }
                    None => any_lane,
                };
                set_sgpr(&mut state.sgprs, dst, val);
            }
            true
        }
        CleanHandleOp::ReadFirstLane { sdst, src0 } => {
            let val = eval_val32(src0, state);
            set_sgpr(&mut state.sgprs, sdst, val);
            true
        }
        CleanHandleOp::VgprMov { vdst, src0 } => {
            let val = eval_val32(src0, state);
            state.write_vgpr(vdst, val, const_vgprs);
            true
        }
        CleanHandleOp::VgprCndMask { vdst, src0, src1 } => {
            let merged = meet_origin(&eval_val32(src0, state), &eval_val32(src1, state));
            state.write_vgpr(vdst, merged, const_vgprs);
            true
        }
        CleanHandleOp::VgprSwap { vdst, src_v } => {
            let a = state.vgpr(vdst).clone();
            let b = state.vgpr(src_v).clone();
            state.write_vgpr(vdst, b, const_vgprs);
            state.write_vgpr(src_v, a, const_vgprs);
            true
        }
    }
}

pub(crate) fn step_handle_transport(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    state: &mut DescriptorFlowState,
    const_vgprs: &BTreeSet<u8>,
) -> bool {
    let handled = classify_clean_handle_op(kind, state, wave_size)
        .is_some_and(|op| apply_clean_handle_op(op, state, const_vgprs));
    let has_vgprs = matches!(&state.exec.active, ActiveVgprs::Active(m) if !m.is_empty())
        || !state.spill_lanes.is_empty();
    if !handled && has_vgprs {
        let partial = inst_is_partial_vgpr_write(kind);
        match inst_written_vgpr_range(kind) {
            VgprWriteRange::None => {}
            VgprWriteRange::Range(start, count) => {
                state.overwrite_vgpr_range(start, count, partial, const_vgprs);
            }
            VgprWriteRange::FromBase(base) => {
                state.overwrite_vgpr_from(base, partial, const_vgprs);
            }
        }
    }
    update_exec_state(kind, wave_size, &mut state.exec, const_vgprs);
    handled
}
