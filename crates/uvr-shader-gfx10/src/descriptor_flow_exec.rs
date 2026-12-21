// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::WaveSize;

use crate::decoder_inst::Gfx10InstKind;
pub(crate) use crate::descriptor_flow_exec_facts::{
    ActiveVgprs, ExecFrame, ExecVgprState, is_tracked_vgpr_origin, meet_active_vgprs,
    meet_exec_vgpr_states,
};
use crate::descriptor_flow_exec_facts::{
    LiveMask, deepest_enclosing, live_mask_on_sgpr_write, update_live_mask_non_exec,
};
use crate::descriptor_flow_guard::inst_writes_exec;
use crate::descriptor_track::{
    BitwiseOp, inst_written_sgpr_range, matches_wave_width, ranges_overlap, sop1_is_64bit,
    sop2_is_64bit, wave_size_lane_dwords,
};
use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_ANDN1_WREXEC_B32,
    SOP1_OP_ANDN1_WREXEC_B64, SOP1_OP_ANDN2_WREXEC_B32, SOP1_OP_ANDN2_WREXEC_B64,
    SOP1_OP_BITSET0_B32, SOP1_OP_BITSET0_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_WQM_B32,
    SOP1_OP_WQM_B64, VOP2_BASE, vopc_writes_exec,
};
use crate::operand::{ScalarDst, SrcOperand};

fn remove_overwritten_frames(
    exec: &mut ExecVgprState,
    w_start: u8,
    w_end: u8,
    exec_width: u8,
    const_vgprs: &BTreeSet<u8>,
) {
    let to_remove: Vec<u8> = exec
        .saved
        .keys()
        .copied()
        .filter(|&reg| ranges_overlap(reg, reg.saturating_add(exec_width), w_start, w_end))
        .collect();
    if to_remove.is_empty() {
        return;
    }
    for reg in to_remove {
        let Some(removed) = exec.saved.remove(&reg) else {
            continue;
        };
        for frame in exec.saved.values_mut() {
            frame.enclosing.retain(|&k| k != reg);
        }
        let parent = deepest_enclosing(&exec.saved, &removed.enclosing);
        if let Some(p) = parent
            && let Some(p_frame) = exec.saved.get_mut(&p)
        {
            p_frame.inactive_vgprs = meet_active_vgprs(
                &p_frame.inactive_vgprs,
                &removed.inactive_vgprs,
                const_vgprs,
            );
        } else {
            exec.untracked =
                meet_active_vgprs(&exec.untracked, &removed.inactive_vgprs, const_vgprs);
        }
        if exec.top_save == Some(reg) {
            exec.top_save = parent;
        }
    }
}

fn merge_all_inactive_into_active(exec: &mut ExecVgprState, const_vgprs: &BTreeSet<u8>) {
    if exec.has_entry_inactive_lanes {
        exec.active = meet_active_vgprs(
            &exec.active,
            &ActiveVgprs::Active(BTreeMap::new()),
            const_vgprs,
        );
    }
    exec.active = meet_active_vgprs(&exec.active, &exec.untracked, const_vgprs);
    for frame in exec.saved.values() {
        exec.active = meet_active_vgprs(&exec.active, &frame.inactive_vgprs, const_vgprs);
    }
}

fn clear_live_mask_if_overwritten(
    exec: &mut ExecVgprState,
    w_start: u8,
    w_end: u8,
    exec_width: u8,
) {
    let had = exec.live_mask.is_some();
    live_mask_on_sgpr_write(&mut exec.live_mask, w_start, w_end, exec_width);
    if had && exec.live_mask.is_none() {
        for frame in exec.saved.values_mut() {
            frame.covers_live_mask = false;
        }
    }
}

fn push_frame(
    exec: &mut ExecVgprState,
    dst: u8,
    inactive_vgprs: ActiveVgprs,
    exec_width: u8,
    const_vgprs: &BTreeSet<u8>,
) {
    let w_end = dst.saturating_add(exec_width);
    remove_overwritten_frames(exec, dst, w_end, exec_width, const_vgprs);
    clear_live_mask_if_overwritten(exec, dst, w_end, exec_width);
    let covers_live_mask = exec.live_mask.as_ref().is_some_and(|lm| lm.subset_of_exec);
    let enclosing: BTreeSet<u8> = exec.saved.keys().copied().collect();
    exec.saved.extend([(
        dst,
        ExecFrame {
            inactive_vgprs,
            exec_may_be_zero: exec.exec_may_be_zero,
            covers_live_mask,
            enclosing,
        },
    )]);
    exec.top_save = Some(dst);
}

fn narrow_current_exec(exec: &mut ExecVgprState, const_vgprs: &BTreeSet<u8>) {
    if let Some(top) = exec.top_save
        && let Some(frame) = exec.saved.get_mut(&top)
    {
        frame.inactive_vgprs = meet_active_vgprs(&frame.inactive_vgprs, &exec.active, const_vgprs);
    } else {
        for frame in exec.saved.values_mut() {
            frame.inactive_vgprs =
                meet_active_vgprs(&frame.inactive_vgprs, &exec.active, const_vgprs);
        }
        exec.untracked = meet_active_vgprs(&exec.untracked, &exec.active, const_vgprs);
    }
    exec.exec_may_be_zero = true;
    if let Some(lm) = exec.live_mask.as_mut() {
        lm.subset_of_exec = false;
    }
}

fn drain_nested_into_active(exec: &mut ExecVgprState, save: u8, const_vgprs: &BTreeSet<u8>) {
    let nested: Vec<u8> = exec
        .saved
        .iter()
        .filter_map(|(&reg, frame)| frame.enclosing.contains(&save).then_some(reg))
        .collect();
    for reg in nested {
        if let Some(removed) = exec.saved.remove(&reg) {
            exec.active = meet_active_vgprs(&exec.active, &removed.inactive_vgprs, const_vgprs);
        }
        for frame in exec.saved.values_mut() {
            frame.enclosing.retain(|&k| k != reg);
        }
    }
}

fn restore_to_frame(exec: &mut ExecVgprState, save: u8, const_vgprs: &BTreeSet<u8>) {
    drain_nested_into_active(exec, save, const_vgprs);
    let mut covered = false;
    if let Some(frame) = exec.saved.get_mut(&save) {
        exec.active = meet_active_vgprs(&exec.active, &frame.inactive_vgprs, const_vgprs);
        frame.inactive_vgprs = ActiveVgprs::Empty;
        exec.exec_may_be_zero = frame.exec_may_be_zero;
        covered = frame.covers_live_mask;
        exec.top_save = Some(save);
    }
    if let Some(lm) = exec.live_mask.as_mut() {
        lm.subset_of_exec = covered;
        if covered && lm.nonzero {
            exec.exec_may_be_zero = false;
        }
    }
}

fn untracked_exec_widen(exec: &mut ExecVgprState, const_vgprs: &BTreeSet<u8>) {
    merge_all_inactive_into_active(exec, const_vgprs);
    exec.untracked = meet_active_vgprs(&exec.untracked, &exec.active, const_vgprs);
    exec.exec_may_be_zero = true;
    if let Some(lm) = exec.live_mask.as_mut() {
        lm.subset_of_exec = false;
    }
}

fn step_waterfall_wrexec(exec: &mut ExecVgprState, const_vgprs: &BTreeSet<u8>) {
    if let Some(top) = exec.top_save
        && let Some(frame) = exec.saved.get_mut(&top)
    {
        let merged = meet_active_vgprs(&exec.active, &frame.inactive_vgprs, const_vgprs);
        frame.inactive_vgprs = merged.clone();
        exec.active = merged;
        exec.exec_may_be_zero = true;
        if let Some(lm) = exec.live_mask.as_mut() {
            lm.subset_of_exec = false;
        }
    } else {
        untracked_exec_widen(exec, const_vgprs);
    }
}

fn flip_or_widen(exec: &mut ExecVgprState, save: u8, const_vgprs: &BTreeSet<u8>) {
    if exec.saved.contains_key(&save) {
        drain_nested_into_active(exec, save, const_vgprs);
        if let Some(frame) = exec.saved.get_mut(&save) {
            std::mem::swap(&mut exec.active, &mut frame.inactive_vgprs);
            exec.exec_may_be_zero = true;
            exec.top_save = Some(save);
        }
        if let Some(lm) = exec.live_mask.as_mut() {
            lm.subset_of_exec = false;
        }
    } else {
        untracked_exec_widen(exec, const_vgprs);
    }
}

fn restore_or_widen(exec: &mut ExecVgprState, save: u8, const_vgprs: &BTreeSet<u8>) {
    if exec.saved.contains_key(&save) {
        restore_to_frame(exec, save, const_vgprs);
    } else {
        untracked_exec_widen(exec, const_vgprs);
    }
}

fn restore_full_exec(exec: &mut ExecVgprState, const_vgprs: &BTreeSet<u8>) {
    merge_all_inactive_into_active(exec, const_vgprs);
    exec.saved.clear();
    exec.top_save = None;
    exec.untracked = ActiveVgprs::Empty;
    exec.has_entry_inactive_lanes = false;
    exec.exec_may_be_zero = false;
    if let Some(lm) = exec.live_mask.as_mut() {
        lm.subset_of_exec = true;
    }
}

fn remove_dst_frame(
    exec: &mut ExecVgprState,
    sdst: ScalarDst,
    exec_width: u8,
    const_vgprs: &BTreeSet<u8>,
) {
    if let ScalarDst::Sgpr(dst) = sdst {
        let w_end = dst.saturating_add(exec_width);
        remove_overwritten_frames(exec, dst, w_end, exec_width, const_vgprs);
        clear_live_mask_if_overwritten(exec, dst, w_end, exec_width);
    }
}

fn handle_sop1_exec(
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
    wave_size: WaveSize,
    exec: &mut ExecVgprState,
    const_vgprs: &BTreeSet<u8>,
) -> bool {
    let exec_width = wave_size_lane_dwords(wave_size);
    let matches_wave = matches_wave_width(sop1_is_64bit(op), wave_size);
    match (op, sdst, src0) {
        (SOP1_OP_MOV_B32 | SOP1_OP_MOV_B64, ScalarDst::Sgpr(dst), SrcOperand::ExecLo)
            if matches_wave =>
        {
            push_frame(exec, dst, ActiveVgprs::Empty, exec_width, const_vgprs);
            true
        }
        (SOP1_OP_AND_SAVEEXEC_B32 | SOP1_OP_AND_SAVEEXEC_B64, ScalarDst::Sgpr(dst), _)
            if matches_wave =>
        {
            let snap = exec.active.clone();
            push_frame(exec, dst, snap, exec_width, const_vgprs);
            exec.exec_may_be_zero = true;
            if let Some(lm) = exec.live_mask.as_mut() {
                lm.subset_of_exec = false;
                lm.scc_is_nonzero = false;
            }
            true
        }
        (SOP1_OP_ANDN1_WREXEC_B32 | SOP1_OP_ANDN1_WREXEC_B64, _, _) if matches_wave => {
            narrow_current_exec(exec, const_vgprs);
            remove_dst_frame(exec, sdst, exec_width, const_vgprs);
            if let Some(lm) = exec.live_mask.as_mut() {
                lm.scc_is_nonzero = false;
            }
            true
        }
        (SOP1_OP_ANDN2_WREXEC_B32 | SOP1_OP_ANDN2_WREXEC_B64, _, SrcOperand::Sgpr(save))
            if matches_wave =>
        {
            if sdst == ScalarDst::Sgpr(save) {
                remove_dst_frame(exec, sdst, exec_width, const_vgprs);
                step_waterfall_wrexec(exec, const_vgprs);
            } else {
                flip_or_widen(exec, save, const_vgprs);
                remove_dst_frame(exec, sdst, exec_width, const_vgprs);
            }
            if let Some(lm) = exec.live_mask.as_mut() {
                lm.scc_is_nonzero = false;
            }
            true
        }
        (
            SOP1_OP_MOV_B32,
            ScalarDst::ExecLo,
            SrcOperand::InlineInt(-1) | SrcOperand::Literal(u32::MAX),
        ) if wave_size == WaveSize::Wave32 => {
            restore_full_exec(exec, const_vgprs);
            true
        }
        (SOP1_OP_MOV_B64, ScalarDst::ExecLo, SrcOperand::InlineInt(-1)) => {
            restore_full_exec(exec, const_vgprs);
            true
        }
        (SOP1_OP_MOV_B32 | SOP1_OP_MOV_B64, ScalarDst::ExecLo, SrcOperand::Sgpr(save))
            if matches_wave =>
        {
            restore_or_widen(exec, save, const_vgprs);
            true
        }
        (SOP1_OP_WQM_B32 | SOP1_OP_WQM_B64, ScalarDst::ExecLo, SrcOperand::ExecLo)
            if matches_wave =>
        {
            merge_all_inactive_into_active(exec, const_vgprs);
            if exec.live_mask.is_none()
                && let Some(top) = exec.top_save
                && let Some(frame) = exec.saved.get_mut(&top)
                && !frame.exec_may_be_zero
                && matches!(frame.inactive_vgprs, ActiveVgprs::Empty)
            {
                frame.covers_live_mask = true;
                exec.live_mask = Some(LiveMask {
                    reg: top,
                    nonzero: true,
                    subset_of_exec: true,
                    scc_is_nonzero: false,
                    wqm_regs: BTreeSet::new(),
                });
            } else if let Some(lm) = exec.live_mask.as_mut() {
                lm.scc_is_nonzero = false;
            }
            true
        }
        (SOP1_OP_BITSET0_B32 | SOP1_OP_BITSET0_B64, ScalarDst::ExecLo | ScalarDst::ExecHi, _) => {
            narrow_current_exec(exec, const_vgprs);
            true
        }
        _ => false,
    }
}

fn handle_sop2_exec(
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
    src1: SrcOperand,
    wave_size: WaveSize,
    exec: &mut ExecVgprState,
    const_vgprs: &BTreeSet<u8>,
) -> bool {
    if sdst != ScalarDst::ExecLo || !matches_wave_width(sop2_is_64bit(op), wave_size) {
        return false;
    }
    let handled = match (BitwiseOp::from_sop2(op), src0, src1) {
        (Some(BitwiseOp::Andn2 | BitwiseOp::Xor), SrcOperand::Sgpr(save), SrcOperand::ExecLo)
        | (Some(BitwiseOp::Xor), SrcOperand::ExecLo, SrcOperand::Sgpr(save)) => {
            flip_or_widen(exec, save, const_vgprs);
            true
        }
        (Some(BitwiseOp::Or), SrcOperand::ExecLo, SrcOperand::Sgpr(save))
        | (Some(BitwiseOp::Or), SrcOperand::Sgpr(save), SrcOperand::ExecLo) => {
            restore_or_widen(exec, save, const_vgprs);
            true
        }
        (Some(BitwiseOp::And | BitwiseOp::Andn2), SrcOperand::ExecLo, _)
        | (Some(BitwiseOp::And), _, SrcOperand::ExecLo) => {
            narrow_current_exec(exec, const_vgprs);
            true
        }
        (Some(BitwiseOp::And), SrcOperand::Sgpr(a), SrcOperand::Sgpr(b)) => {
            let pair = if exec.saved.contains_key(&a) {
                Some((a, b))
            } else if exec.saved.contains_key(&b) {
                Some((b, a))
            } else {
                None
            };
            if let Some((save, other)) = pair {
                let covered = exec.saved.get(&save).is_some_and(|f| f.covers_live_mask);
                restore_to_frame(exec, save, const_vgprs);
                narrow_current_exec(exec, const_vgprs);
                if covered
                    && let Some(lm) = exec.live_mask.as_mut()
                    && lm.wqm_regs.contains(&other)
                {
                    lm.subset_of_exec = true;
                    if lm.nonzero {
                        exec.exec_may_be_zero = false;
                    }
                }
            } else {
                untracked_exec_widen(exec, const_vgprs);
            }
            true
        }
        _ => false,
    };
    if handled && let Some(lm) = exec.live_mask.as_mut() {
        lm.scc_is_nonzero = false;
    }
    handled
}

pub(crate) fn update_exec_state(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    exec: &mut ExecVgprState,
    const_vgprs: &BTreeSet<u8>,
) {
    let handled = match *kind {
        Gfx10InstKind::Sop1 { op, sdst, src0 } => {
            handle_sop1_exec(op, sdst, src0, wave_size, exec, const_vgprs)
        }
        Gfx10InstKind::Sop2 {
            op,
            sdst,
            src0,
            src1,
        } => handle_sop2_exec(op, sdst, src0, src1, wave_size, exec, const_vgprs),
        Gfx10InstKind::Vop { op, sdst, .. }
            if op < VOP2_BASE && vopc_writes_exec(op.to_le_bytes()[0]) && sdst.is_none() =>
        {
            narrow_current_exec(exec, const_vgprs);
            true
        }
        _ => false,
    };
    if handled {
        return;
    }
    if let Some((w_start, w_end)) = inst_written_sgpr_range(kind, wave_size) {
        let exec_width = wave_size_lane_dwords(wave_size);
        remove_overwritten_frames(exec, w_start, w_end, exec_width, const_vgprs);
    }
    let had_lm = exec.live_mask.is_some();
    update_live_mask_non_exec(kind, wave_size, &mut exec.live_mask);
    if had_lm && exec.live_mask.is_none() {
        for frame in exec.saved.values_mut() {
            frame.covers_live_mask = false;
        }
    }
    if inst_writes_exec(kind) {
        untracked_exec_widen(exec, const_vgprs);
    }
}
