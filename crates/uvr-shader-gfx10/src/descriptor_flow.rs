// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_shader_core::{
    BlockId, DecodedContainer, IrErrorKind, RootArgumentLayout, ShaderError, UserSgprContent,
};

use crate::cfg::{CfgTerminator, ControlFlowGraph};
use crate::cfg_flow_solve::{RoutedFlowResult, solve_routed_flow_routes};
use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::descriptor_flow_cmp128::is_paired_sampler_cmp64_hi;
use crate::descriptor_flow_exec_facts::apply_cond_edge_exec;
use crate::descriptor_flow_guard::{VgprGuardAnalysis, analyze_vgpr_guards};
use crate::descriptor_flow_handle::{CleanHandleOp, validate_sampler_heap_access};
use crate::descriptor_flow_lattice::{
    ConflictSources, FlowStepEnv, SgprFlowState, SgprOrigin, build_entry_state, step_flow_inst,
};
use crate::descriptor_flow_resolve::{
    DescriptorOriginResolution, record_inst_descriptor_resolutions, validate_smem_table_fetch,
};
use crate::descriptor_flow_shortcircuit::verified_annihilated_cmp_pcs;
use crate::descriptor_flow_vgpr::{
    DescriptorFlowState, meet_descriptor_flow_states, step_handle_transport,
};
use crate::descriptor_track::{
    mimg_uses_sampler, smem_is_cache_op, smem_load_dwords, smem_uses_buffer_descriptor,
};
use crate::operand::ScalarDst;
use crate::spill_table::{SpillFetchInfo, validate_smem_spill_fetch};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorHeapKind {
    Sampler,
    Resource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MimgSamplerSource {
    InlineConst,
    SamplerHeap,
    TableBinding,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedBindings {
    Single(u32),
    RootDescriptor(u32),
    Multi(Vec<u32>),
    Fallback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TableFetchInfo {
    pub(crate) slot_dwords: u8,
    pub(crate) bindings: Vec<Option<u32>>,
}

#[derive(Debug, Default)]
pub struct DescriptorFlowAnalysis {
    sampler_heap_fetch_pcs: HashSet<usize>,
    table_fetch_pcs: HashSet<usize>,
    table_fetches: HashMap<(BlockId, usize), TableFetchInfo>,
    spill_fetch_pcs: HashSet<usize>,
    spill_fetches: HashMap<(BlockId, usize), SpillFetchInfo>,
    resource_heap_fetch_pcs: HashSet<usize>,
    mimg_sampler_sources: HashMap<(BlockId, usize), MimgSamplerSource>,
    descriptor_resolutions: HashMap<(BlockId, usize, u8, u8), DescriptorOriginResolution>,
}

impl DescriptorFlowAnalysis {
    pub(crate) fn record_sampler_heap_fetch(&mut self, pc: usize) {
        self.sampler_heap_fetch_pcs.extend([pc]);
    }

    pub(crate) fn record_table_fetch(&mut self, block: BlockId, pc: usize, info: TableFetchInfo) {
        self.table_fetch_pcs.extend([pc]);
        self.table_fetches.extend([((block, pc), info)]);
    }

    pub(crate) fn record_spill_fetch(&mut self, block: BlockId, pc: usize, info: SpillFetchInfo) {
        self.spill_fetch_pcs.extend([pc]);
        self.spill_fetches.extend([((block, pc), info)]);
    }

    pub(crate) fn record_resource_heap_fetch(&mut self, pc: usize) {
        self.resource_heap_fetch_pcs.extend([pc]);
    }

    pub(crate) fn record_descriptor_resolution(
        &mut self,
        block: BlockId,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
        resolution: DescriptorOriginResolution,
    ) {
        self.descriptor_resolutions
            .extend([((block, pc, base_sgpr, dwords), resolution)]);
    }

    pub(crate) fn mimg_sampler_source(
        &self,
        block: BlockId,
        pc: usize,
    ) -> Option<MimgSamplerSource> {
        self.mimg_sampler_sources.get(&(block, pc)).copied()
    }

    pub(crate) fn table_fetch_info(&self, block: BlockId, pc: usize) -> Option<&TableFetchInfo> {
        self.table_fetches.get(&(block, pc))
    }

    pub(crate) fn spill_fetch_info(&self, block: BlockId, pc: usize) -> Option<&SpillFetchInfo> {
        self.spill_fetches.get(&(block, pc))
    }

    #[must_use]
    pub fn is_spill_fetch(&self, pc: usize) -> bool {
        self.spill_fetch_pcs.contains(&pc)
    }

    #[must_use]
    pub fn is_sampler_heap_fetch(&self, pc: usize) -> bool {
        self.sampler_heap_fetch_pcs.contains(&pc)
    }

    #[must_use]
    pub fn is_table_fetch(&self, pc: usize) -> bool {
        self.table_fetch_pcs.contains(&pc)
    }

    #[must_use]
    pub fn is_resource_heap_fetch(&self, pc: usize) -> bool {
        self.resource_heap_fetch_pcs.contains(&pc)
    }

    #[must_use]
    pub fn is_sampler_heap_mimg(&self, block: BlockId, pc: usize) -> bool {
        self.mimg_sampler_sources.get(&(block, pc)) == Some(&MimgSamplerSource::SamplerHeap)
    }

    pub fn resolve_descriptor_bindings(
        &self,
        block: BlockId,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
    ) -> Result<ResolvedBindings, ShaderError> {
        match self
            .descriptor_resolutions
            .get(&(block, pc, base_sgpr, dwords))
        {
            Some(DescriptorOriginResolution::Single(binding)) => {
                Ok(ResolvedBindings::Single(*binding))
            }
            Some(DescriptorOriginResolution::RootDescriptor(binding)) => {
                Ok(ResolvedBindings::RootDescriptor(*binding))
            }
            Some(DescriptorOriginResolution::Multi(bindings)) => {
                Ok(ResolvedBindings::Multi(bindings.clone()))
            }
            Some(DescriptorOriginResolution::Error(reason)) => Err(ShaderError::InvalidIr {
                block,
                reason: *reason,
            }),
            Some(DescriptorOriginResolution::ResourceHeap) | None => Ok(ResolvedBindings::Fallback),
        }
    }

    #[must_use]
    pub fn is_resource_heap_descriptor(
        &self,
        block: BlockId,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
    ) -> bool {
        self.descriptor_resolutions
            .get(&(block, pc, base_sgpr, dwords))
            == Some(&DescriptorOriginResolution::ResourceHeap)
    }
}

const fn origin_reaches_sampler_heap_base(origin: &SgprOrigin) -> bool {
    match origin {
        SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase) => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::SAMPLER_HEAP_BASE),
        _ => false,
    }
}

const fn origin_reaches_resource_heap_base(origin: &SgprOrigin) -> bool {
    match origin {
        SgprOrigin::UserBase(UserSgprContent::ResourceHeapBase) => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::RESOURCE_HEAP_BASE),
        _ => false,
    }
}

fn validate_smem_heap_fetch(
    block: BlockId,
    pc: usize,
    kind: &Gfx10InstKind,
    state: &SgprFlowState,
) -> Result<(), ShaderError> {
    let Gfx10InstKind::Smem {
        op, sdata, sbase, ..
    } = *kind
    else {
        return Ok(());
    };
    if smem_is_cache_op(op) {
        return Ok(());
    }
    let lo = state
        .get(usize::from(sbase))
        .unwrap_or(&SgprOrigin::Unknown);
    let reaches_sampler = origin_reaches_sampler_heap_base(lo);
    let reaches_resource = origin_reaches_resource_heap_base(lo);
    if !reaches_sampler && !reaches_resource {
        return Ok(());
    }
    let hi = state
        .get(usize::from(sbase.saturating_add(1)))
        .unwrap_or(&SgprOrigin::Unknown);
    let valid_base = if reaches_sampler {
        *lo == SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase) && *hi == SgprOrigin::Const(0)
    } else {
        *lo == SgprOrigin::UserBase(UserSgprContent::ResourceHeapBase)
            && matches!(hi, SgprOrigin::Const(_))
    };
    let dwords = smem_load_dwords(op);
    let valid_dwords = if reaches_sampler {
        matches!(dwords, 4 | 8)
    } else {
        matches!(dwords, 4 | 8 | 16)
    };
    let valid_load =
        !smem_uses_buffer_descriptor(op) && valid_dwords && matches!(sdata, ScalarDst::Sgpr(_));
    if !valid_base || !valid_load {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource {
                pc,
                base_sgpr: sbase,
            },
        });
    }
    Ok(())
}

fn classify_mimg_sampler(
    block: BlockId,
    pc: usize,
    ssamp: u8,
    state: &SgprFlowState,
) -> Result<MimgSamplerSource, ShaderError> {
    let idx = usize::from(ssamp);
    let Some(slice) = idx.checked_add(4).and_then(|end| state.get(idx..end)) else {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource {
                pc,
                base_sgpr: ssamp,
            },
        });
    };
    if slice.iter().all(|o| matches!(o, SgprOrigin::Const(_))) {
        return Ok(MimgSamplerSource::InlineConst);
    }
    if matches!(
        slice,
        [
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: 0
            },
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: 1
            },
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: 2
            },
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: 3
            },
        ]
    ) {
        return Ok(MimgSamplerSource::SamplerHeap);
    }
    let has_heap = slice.iter().any(|o| match o {
        SgprOrigin::HeapFetch { .. } => true,
        SgprOrigin::Conflict(sources) => {
            sources.contains(ConflictSources::SAMPLER_HEAP_FETCH)
                || sources.contains(ConflictSources::RESOURCE_HEAP_FETCH)
        }
        _ => false,
    });
    if has_heap {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource {
                pc,
                base_sgpr: ssamp,
            },
        });
    }
    let has_const = slice.iter().any(|o| match o {
        SgprOrigin::Const(_) => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::CONST),
        _ => false,
    });
    let has_table = slice.iter().any(|o| match o {
        SgprOrigin::TableFetch { .. } | SgprOrigin::TableSet { .. } => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::TABLE_FETCH),
        _ => false,
    });
    if has_const && has_table {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource {
                pc,
                base_sgpr: ssamp,
            },
        });
    }
    Ok(MimgSamplerSource::TableBinding)
}

pub(crate) fn step_descriptor_flow_inst(
    kind: &Gfx10InstKind,
    env: FlowStepEnv<'_>,
    state: &mut DescriptorFlowState,
    block: BlockId,
    pc: usize,
    guards: &VgprGuardAnalysis,
    analysis: &mut Option<&mut DescriptorFlowAnalysis>,
) {
    if !step_handle_transport(kind, env.wave_size, state, &guards.tracked_const_vgprs) {
        step_flow_inst(kind, env, &mut state.sgprs, block, pc, analysis);
    }
}

fn solve_descriptor_flow_states(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
    root_layout: &RootArgumentLayout,
    guards: &VgprGuardAnalysis,
) -> RoutedFlowResult<DescriptorFlowState> {
    let entry_init = DescriptorFlowState::from_sgprs(build_entry_state(container));
    let entry_guard_key = guards.project_route_key(0, &entry_init);
    let env = FlowStepEnv {
        wave_size: program.wave_size,
        root_layout,
        spilled_slots: &container.user_sgpr_layout.spilled_slots,
    };
    let const_vgprs = &guards.tracked_const_vgprs;
    solve_routed_flow_routes(
        cfg,
        entry_init,
        entry_guard_key,
        |a, b| meet_descriptor_flow_states(a, b, const_vgprs),
        |idx, cur| {
            let block = &cfg.blocks[idx];
            let mut none_out = None;
            for inst in &program.instructions[block.inst_start..block.body_end] {
                if cfg.folded_execz_pcs.contains(&inst.pc) {
                    continue;
                }
                step_descriptor_flow_inst(
                    &inst.kind,
                    env,
                    cur,
                    block.id,
                    inst.pc,
                    guards,
                    &mut none_out,
                );
            }
        },
        |src_idx, side, target_idx, entry_st, exit_st| {
            if !guards.edge_feasible(src_idx, side, entry_st) {
                return None;
            }
            let mut edge_state = exit_st.clone();
            if let CfgTerminator::CondBranch { cond, .. } = cfg.blocks[src_idx].terminator
                && !apply_cond_edge_exec(cond, side, src_idx, guards, &mut edge_state)
            {
                return None;
            }
            let guard_key = guards.project_route_key(target_idx, &edge_state);
            Some((edge_state, guard_key))
        },
    )
}

pub fn analyze_descriptor_flow(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
    root_layout: &RootArgumentLayout,
) -> Result<DescriptorFlowAnalysis, ShaderError> {
    let guards = analyze_vgpr_guards(program, cfg);
    let routed = solve_descriptor_flow_states(container, program, cfg, root_layout, &guards);
    let env = FlowStepEnv {
        wave_size: program.wave_size,
        root_layout,
        spilled_slots: &container.user_sgpr_layout.spilled_slots,
    };
    let annihilated_cmp_pcs = verified_annihilated_cmp_pcs(program, cfg, env, &guards, &routed);
    let const_vgprs = &guards.tracked_const_vgprs;
    let mut analysis = DescriptorFlowAnalysis::default();
    for (idx, block) in cfg.blocks.iter().enumerate() {
        let Some(mut cur) = routed.states[idx]
            .iter()
            .cloned()
            .reduce(|acc, st| meet_descriptor_flow_states(&acc, &st, const_vgprs))
        else {
            continue;
        };
        let block_insts = &program.instructions[block.inst_start..block.body_end];
        for (inst_offset, inst) in block_insts.iter().enumerate() {
            if cfg.folded_execz_pcs.contains(&inst.pc) {
                continue;
            }
            validate_smem_heap_fetch(block.id, inst.pc, &inst.kind, &cur.sgprs)?;
            validate_smem_table_fetch(block.id, &inst.kind, root_layout, &cur.sgprs)?;
            validate_smem_spill_fetch(
                block.id,
                inst.pc,
                &inst.kind,
                &container.user_sgpr_layout.spilled_slots,
                &cur.sgprs,
            )?;
            let verified_clean_op = (annihilated_cmp_pcs.contains(&inst.pc)
                || is_paired_sampler_cmp64_hi(block_insts, inst_offset, &cur, program.wave_size))
            .then_some(CleanHandleOp::CompareOnly);
            validate_sampler_heap_access(
                block.id,
                inst.pc,
                &inst.kind,
                &cur,
                program.wave_size,
                verified_clean_op,
            )?;
            if let Gfx10InstKind::Mimg { op, ssamp, .. } = inst.kind
                && mimg_uses_sampler(op)
            {
                let source = classify_mimg_sampler(block.id, inst.pc, ssamp, &cur.sgprs)?;
                if let Some(prev) = analysis
                    .mimg_sampler_sources
                    .insert((block.id, inst.pc), source)
                    && prev != source
                {
                    return Err(ShaderError::InvalidIr {
                        block: block.id,
                        reason: IrErrorKind::ConflictingDescriptorSource {
                            pc: inst.pc,
                            base_sgpr: ssamp,
                        },
                    });
                }
            }
            record_inst_descriptor_resolutions(
                block.id,
                inst.pc,
                &inst.kind,
                root_layout,
                &cur.sgprs,
                &mut analysis,
            );
            let mut out_ref = Some(&mut analysis);
            step_descriptor_flow_inst(
                &inst.kind,
                env,
                &mut cur,
                block.id,
                inst.pc,
                &guards,
                &mut out_ref,
            );
        }
    }

    Ok(analysis)
}
