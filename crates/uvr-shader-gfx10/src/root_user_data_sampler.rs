// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{DecodedContainer, UserSgprContent, WaveSize};

use crate::cfg::ControlFlowGraph;
use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::descriptor_track::{
    GFX10_SGPR_COUNT, inst_written_sgpr_range, mimg_uses_sampler, smem_load_dwords,
    smem_uses_buffer_descriptor,
};
use crate::opcodes::{SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOPK_OP_MOVK_I32};
use crate::operand::{SMEM_SOFFSET_NULL, ScalarDst, SrcOperand};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamOrigin {
    Unvisited,
    Const,
    TableBase(u32),
    TableFetch(u32),
    Unknown,
}

const fn meet_param_origin(a: ParamOrigin, b: ParamOrigin) -> ParamOrigin {
    match (a, b) {
        (ParamOrigin::Unvisited, other) | (other, ParamOrigin::Unvisited) => other,
        (ParamOrigin::Const, ParamOrigin::Const) => ParamOrigin::Const,
        (ParamOrigin::TableBase(p1), ParamOrigin::TableBase(p2)) if p1 == p2 => {
            ParamOrigin::TableBase(p1)
        }
        (ParamOrigin::TableFetch(p1), ParamOrigin::TableFetch(p2)) if p1 == p2 => {
            ParamOrigin::TableFetch(p1)
        }
        _ => ParamOrigin::Unknown,
    }
}

fn eval_param_src32(src: SrcOperand, state: &[ParamOrigin; GFX10_SGPR_COUNT]) -> ParamOrigin {
    match src {
        SrcOperand::Literal(_)
        | SrcOperand::InlineInt(_)
        | SrcOperand::InlineFloat(_)
        | SrcOperand::Null => ParamOrigin::Const,
        SrcOperand::Sgpr(reg) => state
            .get(usize::from(reg))
            .copied()
            .unwrap_or(ParamOrigin::Unknown),
        _ => ParamOrigin::Unknown,
    }
}

fn step_param_inst(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    state: &mut [ParamOrigin; GFX10_SGPR_COUNT],
) {
    match kind {
        Gfx10InstKind::Sopk {
            op: SOPK_OP_MOVK_I32,
            sdst: ScalarDst::Sgpr(reg),
            ..
        } => {
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = ParamOrigin::Const;
            }
        }
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B32,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let val = eval_param_src32(*src0, state);
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = val;
            }
        }
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B64,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let (lo, hi) = match *src0 {
                SrcOperand::InlineInt(_)
                | SrcOperand::InlineFloat(_)
                | SrcOperand::Literal(_)
                | SrcOperand::Null => (ParamOrigin::Const, ParamOrigin::Const),
                SrcOperand::Sgpr(src) => (
                    state
                        .get(usize::from(src))
                        .copied()
                        .unwrap_or(ParamOrigin::Unknown),
                    state
                        .get(usize::from(src.saturating_add(1)))
                        .copied()
                        .unwrap_or(ParamOrigin::Unknown),
                ),
                _ => (ParamOrigin::Unknown, ParamOrigin::Unknown),
            };
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = lo;
            }
            if let Some(slot) = state.get_mut(usize::from(reg.saturating_add(1))) {
                *slot = hi;
            }
        }
        Gfx10InstKind::Smem {
            op,
            sdata: ScalarDst::Sgpr(dst),
            sbase,
            soffset,
            ..
        } if !smem_uses_buffer_descriptor(*op) && matches!(smem_load_dwords(*op), 4 | 8 | 16) => {
            let dwords = smem_load_dwords(*op);
            let lo = state
                .get(usize::from(*sbase))
                .copied()
                .unwrap_or(ParamOrigin::Unknown);
            let hi = state
                .get(usize::from(sbase.saturating_add(1)))
                .copied()
                .unwrap_or(ParamOrigin::Unknown);
            let fill = match (lo, hi) {
                (ParamOrigin::TableBase(parameter), ParamOrigin::Const)
                    if *soffset == SMEM_SOFFSET_NULL =>
                {
                    ParamOrigin::TableFetch(parameter)
                }
                _ => ParamOrigin::Unknown,
            };
            for lane in 0..dwords {
                if let Some(slot) = state.get_mut(usize::from(dst.saturating_add(lane))) {
                    *slot = fill;
                }
            }
        }
        _ => {
            if let Some((start, end)) = inst_written_sgpr_range(kind, wave_size) {
                for reg in start..end {
                    if let Some(slot) = state.get_mut(usize::from(reg)) {
                        *slot = ParamOrigin::Unknown;
                    }
                }
            }
        }
    }
}

pub(crate) fn detect_sampler_table_parameters(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
) -> BTreeSet<u32> {
    let mut sampler_params = BTreeSet::new();
    let mut entry = [ParamOrigin::Unknown; GFX10_SGPR_COUNT];
    let hw_limit = u32::from(container.register_contract.user_sgpr_count);
    for slot in container
        .user_sgpr_layout
        .slots
        .iter()
        .chain(&container.user_sgpr_layout.spilled_slots)
    {
        if let UserSgprContent::DescriptorTable {
            parameter,
            max_dword_offset,
        } = slot.content
            && max_dword_offset % 8 == 4
        {
            sampler_params.extend([parameter]);
        }
    }
    for slot in &container.user_sgpr_layout.slots {
        if let UserSgprContent::DescriptorTable { parameter, .. } = slot.content
            && u32::from(slot.first_sgpr) < hw_limit
            && let Some(entry_slot) = entry.get_mut(usize::from(slot.first_sgpr))
        {
            *entry_slot = ParamOrigin::TableBase(parameter);
        }
    }
    let block_count = cfg.blocks.len();
    let mut entry_states = vec![[ParamOrigin::Unvisited; GFX10_SGPR_COUNT]; block_count];
    let mut exit_states = vec![[ParamOrigin::Unvisited; GFX10_SGPR_COUNT]; block_count];
    let mut visited = vec![false; block_count];

    let mut changed = true;
    while changed {
        changed = false;
        for (idx, block) in cfg.blocks.iter().enumerate() {
            let mut next_entry = if idx == 0 {
                entry
            } else {
                [ParamOrigin::Unvisited; GFX10_SGPR_COUNT]
            };
            let mut has_input = idx == 0;
            for &pred in &block.preds {
                if let Ok(pred_idx) = usize::try_from(pred.0)
                    && pred_idx < block_count
                    && visited[pred_idx]
                {
                    has_input = true;
                    for reg in 0..GFX10_SGPR_COUNT {
                        next_entry[reg] =
                            meet_param_origin(next_entry[reg], exit_states[pred_idx][reg]);
                    }
                }
            }
            if !has_input || (visited[idx] && next_entry == entry_states[idx]) {
                continue;
            }
            entry_states[idx] = next_entry;
            visited[idx] = true;
            let mut cur = next_entry;
            for inst in &program.instructions[block.inst_start..block.body_end] {
                if cfg.folded_execz_pcs.contains(&inst.pc) {
                    continue;
                }
                step_param_inst(&inst.kind, program.wave_size, &mut cur);
            }
            if cur != exit_states[idx] {
                exit_states[idx] = cur;
                changed = true;
            }
        }
    }

    for (idx, block) in cfg.blocks.iter().enumerate() {
        if !visited[idx] {
            continue;
        }
        let mut cur = entry_states[idx];
        for inst in &program.instructions[block.inst_start..block.body_end] {
            if cfg.folded_execz_pcs.contains(&inst.pc) {
                continue;
            }
            if let Gfx10InstKind::Mimg { op, ssamp, .. } = inst.kind
                && mimg_uses_sampler(op)
                && let Some(&ParamOrigin::TableFetch(parameter)) = cur.get(usize::from(ssamp))
            {
                sampler_params.extend([parameter]);
            }
            step_param_inst(&inst.kind, program.wave_size, &mut cur);
        }
    }
    sampler_params
}
