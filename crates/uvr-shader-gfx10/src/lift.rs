// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_shader_core::{
    BlockId, DecodedContainer, FragmentExecutionControl, InterpolationMode, IrErrorKind, IrModule,
    RootArgumentLayout, ShaderError, ShaderStage, ValueId, WaveSize, reduce_whole_wave_ladders,
};

use crate::cfg::ControlFlowGraph;
use crate::code_data::embed_code_data;
use crate::code_pointer::CodePointers;
use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::dense_val::DenseValSet;
use crate::descriptor_flow::{DescriptorFlowAnalysis, ResolvedBindings, analyze_descriptor_flow};
use crate::descriptor_track::{DescriptorFetchKind, find_descriptor_fetch_pcs, ranges_overlap};
use crate::image_descriptor_words::ImageDescriptorWords;
use crate::inline_sampler::InlineSamplerTracker;
use crate::ir_dce::eliminate_dead_instructions;
use crate::ir_lane_fold::fold_lane_mask_bits;
use crate::ir_select_fold::fold_select_chains;
use crate::lift_atomic::lift_ds_or_flat;
use crate::lift_bindings::reconcile_bindings;
use crate::lift_cfg::emit_cfg_terminator;
use crate::lift_dispatch::{ActiveLoopHeader, BlockCseCache};
use crate::lift_dpp::ActiveDpp;
use crate::lift_exp::{ExpArgs, lift_exp, lift_vintrp, lift_vintrp_f16};
use crate::lift_image::{MimgArgs, lift_mimg};
use crate::lift_lane_spill::{LaneWrites, forward_lane_spills};
use crate::lift_mem::{BufferArgs, SmemArgs, lift_mtbuf, lift_mubuf, lift_smem};
use crate::lift_scalar::{lift_sop1, lift_sopp_body};
use crate::lift_sdwa::ActiveSdwa;
use crate::lift_sop2::{lift_sop2, lift_sopc};
use crate::lift_sopk::lift_sopk;
use crate::lift_vector::{VopArgs, lift_vop};
use crate::lift_vop3p::{Vop3pArgs, lift_vop3p};
use crate::program_scan::{
    program_has_vintrp, program_max_vgpr, program_reads_pc, program_writes_exec, uses_fetch_shader,
};
use crate::root_user_data::{find_legacy_resource_table_param, resolve_effective_root_layout};
use crate::ssa::SsaBuilder;
use crate::texel_scalar_rewrite::retype_integer_images;
use crate::uniformity::resolve_heap_uniformity;

pub struct LiftContext<'a> {
    pub container: &'a DecodedContainer,
    pub ssa: SsaBuilder,
    pub descriptor_fetch_pcs: HashMap<usize, DescriptorFetchKind>,
    pub descriptor_flow: DescriptorFlowAnalysis,
    pub root_layout: RootArgumentLayout,
    pub legacy_resource_table_param: Option<u32>,
    pub sgpr_descriptor_slot: HashMap<u8, (u32, u8)>,
    pub cse_cache: BlockCseCache,
    pub inline_samplers: InlineSamplerTracker,
    pub max_vgpr: u8,
    pub active_dpp: Option<ActiveDpp>,
    pub active_sdwa: Option<ActiveSdwa>,
    pub cur_cfg_block: BlockId,
    pub(crate) active_loop_header: Option<ActiveLoopHeader>,
    pub ps_barycentrics: HashMap<u8, InterpolationMode>,
    pub(crate) lane_writes: LaneWrites,
    pub(crate) masked_writes: DenseValSet,
    pub(crate) code_pointers: CodePointers,
    pub(crate) image_descriptor_words: ImageDescriptorWords,
}

struct LiftInit {
    has_exec_writes: bool,
    descriptor_fetch_pcs: HashMap<usize, DescriptorFetchKind>,
    descriptor_flow: DescriptorFlowAnalysis,
    root_layout: RootArgumentLayout,
    legacy_resource_table_param: Option<u32>,
    inline_samplers: InlineSamplerTracker,
    max_vgpr: u8,
    program_reads_pc: bool,
}

impl<'a> LiftContext<'a> {
    fn new(
        container: &'a DecodedContainer,
        wave_size: WaveSize,
        cfg: &ControlFlowGraph,
        init: LiftInit,
    ) -> Self {
        let preds = cfg.blocks.iter().map(|b| b.preds.clone()).collect();
        let mut ssa = SsaBuilder::new(preds, wave_size);
        ssa.set_exec_modified(init.has_exec_writes);
        Self {
            container,
            ssa,
            descriptor_fetch_pcs: init.descriptor_fetch_pcs,
            descriptor_flow: init.descriptor_flow,
            root_layout: init.root_layout,
            legacy_resource_table_param: init.legacy_resource_table_param,
            sgpr_descriptor_slot: HashMap::new(),
            cse_cache: BlockCseCache::default(),
            inline_samplers: init.inline_samplers,
            max_vgpr: init.max_vgpr,
            active_dpp: None,
            active_sdwa: None,
            cur_cfg_block: BlockId(0),
            active_loop_header: None,
            ps_barycentrics: HashMap::new(),
            lane_writes: LaneWrites::default(),
            masked_writes: DenseValSet::default(),
            code_pointers: CodePointers {
                program_reads_pc: init.program_reads_pc,
                ..CodePointers::default()
            },
            image_descriptor_words: ImageDescriptorWords::default(),
        }
    }

    #[must_use]
    pub fn active_dpp_write_mask(&self) -> Option<ValueId> {
        self.active_dpp.and_then(|dpp| dpp.write_mask)
    }

    pub fn map_legacy_resource_slot(&self, slot: u32) -> Result<u32, ShaderError> {
        let Some(param_idx) = self.legacy_resource_table_param else {
            return Ok(slot);
        };
        self.root_layout
            .table_binding(param_idx, slot)
            .ok_or(ShaderError::InvalidIr {
                block: self.cur_cfg_block,
                reason: IrErrorKind::DescriptorBindingOverflow,
            })
    }

    pub fn resolve_sampler_slots(&self, pc: usize, base_sgpr: u8) -> Result<Vec<u32>, ShaderError> {
        match self.descriptor_flow.resolve_descriptor_bindings(
            self.cur_cfg_block,
            pc,
            base_sgpr,
            4,
        )? {
            ResolvedBindings::Single(binding) => Ok(vec![binding]),
            ResolvedBindings::Multi(bindings) => Ok(bindings),
            ResolvedBindings::Fallback => {
                Ok(vec![self.sgpr_descriptor_slot.get(&base_sgpr).map_or_else(
                    || u32::from(base_sgpr / 4),
                    |&(slot, _)| slot,
                )])
            }
        }
    }

    pub fn clear_descriptor_slot_range(&mut self, base: u8, count: u8) {
        let end = base.saturating_add(count);
        self.sgpr_descriptor_slot
            .retain(|&k, &mut (_, len)| !ranges_overlap(k, k.saturating_add(len), base, end));
    }

    pub fn resolve_fragment_attr_location(&self, attr: u8) -> u32 {
        self.container
            .register_contract
            .fragment_attr_locations
            .get(usize::from(attr))
            .copied()
            .unwrap_or_else(|| u32::from(attr))
    }

    pub fn interpolant_mode(&self, location: u32) -> InterpolationMode {
        self.container
            .register_contract
            .interpolants
            .iter()
            .find_map(|&(loc, mode)| (loc == location).then_some(mode))
            .unwrap_or(InterpolationMode::Smooth)
    }

    fn lift_image_or_exp(
        &mut self,
        cur_block: &mut BlockId,
        inst: &Gfx10InstKind,
        pc: usize,
    ) -> Result<(), ShaderError> {
        match inst {
            Gfx10InstKind::Vintrp {
                op,
                vdst,
                attr,
                attr_chan,
                vsrc,
            } => {
                lift_vintrp(self, *cur_block, *op, *vdst, *attr, *attr_chan, *vsrc);
                Ok(())
            }
            Gfx10InstKind::VintrpF16(args) => {
                lift_vintrp_f16(self, *cur_block, *args);
                Ok(())
            }
            Gfx10InstKind::Mimg { .. } => {
                if let Some(args) = MimgArgs::from_inst(inst) {
                    lift_mimg(self, cur_block, &args, pc)?;
                }
                Ok(())
            }
            Gfx10InstKind::Exp {
                en,
                target,
                compr,
                done,
                vm,
                vsrc,
            } => {
                lift_exp(
                    self,
                    *cur_block,
                    &ExpArgs {
                        en: *en,
                        target: *target,
                        compr: *compr,
                        done: *done,
                        vm: *vm,
                        vsrc: *vsrc,
                    },
                );
                Ok(())
            }
            _ => lift_ds_or_flat(self, cur_block, inst, pc),
        }
    }

    fn lift_mem_instruction(
        &mut self,
        cur_block: &mut BlockId,
        inst: &Gfx10InstKind,
        pc: usize,
    ) -> Result<(), ShaderError> {
        match inst {
            Gfx10InstKind::Smem {
                op,
                sdata,
                sbase,
                soffset,
                offset,
                ..
            } => lift_smem(
                self,
                cur_block,
                &SmemArgs {
                    op: *op,
                    sdata: *sdata,
                    sbase: *sbase,
                    soffset: *soffset,
                    offset: *offset,
                },
                pc,
            ),
            Gfx10InstKind::Mubuf {
                op,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                ..
            }
            | Gfx10InstKind::Mtbuf {
                op,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                ..
            } => {
                let (glc, instruction_format) = match inst {
                    Gfx10InstKind::Mubuf { glc, .. } => (*glc, None),
                    Gfx10InstKind::Mtbuf { format, .. } => (false, Some(*format)),
                    _ => (false, None),
                };
                let args = BufferArgs {
                    op: *op,
                    vdata: *vdata,
                    vaddr: *vaddr,
                    srsrc: *srsrc,
                    soffset: *soffset,
                    offset: *offset,
                    offen: *offen,
                    idxen: *idxen,
                    glc,
                };
                match instruction_format {
                    None => lift_mubuf(self, cur_block, &args, pc),
                    Some(format) => lift_mtbuf(self, cur_block, &args, format, pc),
                }
            }
            _ => self.lift_image_or_exp(cur_block, inst, pc),
        }
    }

    fn lift_instruction(
        &mut self,
        cur_block: &mut BlockId,
        inst: &Gfx10InstKind,
        pc: usize,
    ) -> Result<(), ShaderError> {
        match inst {
            Gfx10InstKind::Sopp { op, simm16 } => {
                lift_sopp_body(self, *cur_block, *op, *simm16, pc)
            }
            Gfx10InstKind::Sopc { op, src0, src1 } => {
                lift_sopc(self, *cur_block, *op, *src0, *src1, pc)
            }
            Gfx10InstKind::Sop1 { op, sdst, src0 } => {
                lift_sop1(self, *cur_block, *op, *sdst, *src0, pc)
            }
            Gfx10InstKind::Sopk {
                op, sdst, simm16, ..
            } => lift_sopk(self, *cur_block, *op, *sdst, *simm16, pc),
            Gfx10InstKind::Sop2 {
                op,
                sdst,
                src0,
                src1,
            } => lift_sop2(self, *cur_block, *op, *sdst, *src0, *src1, pc),
            Gfx10InstKind::Vop {
                op,
                vdst,
                sdst,
                src0,
                src1,
                src2,
                literal,
                modifiers,
            } => lift_vop(
                self,
                *cur_block,
                &VopArgs {
                    op: *op,
                    vdst: *vdst,
                    sdst: *sdst,
                    src0: *src0,
                    src1: *src1,
                    src2: *src2,
                    literal: *literal,
                    modifiers: *modifiers,
                },
                pc,
            ),
            Gfx10InstKind::Vop3p {
                op,
                vdst,
                src0,
                src1,
                src2,
                clamp,
                opsel,
                opsel_hi,
                neg,
                neg_hi,
            } => lift_vop3p(
                self,
                *cur_block,
                &Vop3pArgs {
                    op: *op,
                    vdst: *vdst,
                    src0: *src0,
                    src1: *src1,
                    src2: *src2,
                    clamp: *clamp,
                    opsel: *opsel,
                    opsel_hi: *opsel_hi,
                    neg: *neg,
                    neg_hi: *neg_hi,
                },
                pc,
            ),
            _ => self.lift_mem_instruction(cur_block, inst, pc),
        }
    }
}

fn fragment_control_of(container: &DecodedContainer) -> FragmentExecutionControl {
    if container.stage != ShaderStage::Fragment {
        return FragmentExecutionControl::default();
    }
    container
        .register_contract
        .ps_stage
        .as_ref()
        .map_or_else(FragmentExecutionControl::default, |ps| {
            ps.execution_control()
        })
}

pub fn lift_module(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
    root_layout: Option<&RootArgumentLayout>,
) -> Result<IrModule, ShaderError> {
    let effective_root_layout =
        resolve_effective_root_layout(container, program, cfg, root_layout)?;
    let legacy_resource_table_param = find_legacy_resource_table_param(container, root_layout);
    let has_exec_writes = program_writes_exec(program);
    let descriptor_fetch_pcs = find_descriptor_fetch_pcs(program);
    let descriptor_flow = analyze_descriptor_flow(container, program, cfg, &effective_root_layout)?;
    let inline_samplers = InlineSamplerTracker::analyze(
        program,
        cfg,
        &descriptor_fetch_pcs,
        &descriptor_flow,
        &container.bindings,
    );
    let max_vgpr = program_max_vgpr(program, container.register_contract.input_vgpr_count);
    let mut ctx = LiftContext::new(
        container,
        program.wave_size,
        cfg,
        LiftInit {
            has_exec_writes,
            descriptor_fetch_pcs,
            descriptor_flow,
            root_layout: effective_root_layout,
            legacy_resource_table_param,
            inline_samplers,
            max_vgpr,
            program_reads_pc: program_reads_pc(program),
        },
    );
    ctx.seed_entry_registers(
        program_has_vintrp(program),
        uses_fetch_shader(container, program),
    );

    for cfg_block in &cfg.blocks {
        ctx.cse_cache.clear();
        ctx.cur_cfg_block = cfg_block.id;
        ctx.active_loop_header = cfg_block.loop_header.map(|info| ActiveLoopHeader {
            header_block: cfg_block.id,
            merge_block: info.merge_block,
            continue_block: info.continue_block,
            split_done: false,
            synthetic_continue: None,
        });
        if !cfg.back_edge_preds.contains_key(&cfg_block.id) {
            ctx.ssa.seal_block(cfg_block.id);
        }

        let mut cur_block = cfg_block.id;
        for inst in &program.instructions[cfg_block.inst_start..cfg_block.body_end] {
            if cfg.folded_execz_pcs.contains(&inst.pc) {
                continue;
            }
            ctx.lift_instruction(&mut cur_block, &inst.kind, inst.pc)?;
        }

        emit_cfg_terminator(&mut ctx, cfg_block, cur_block)?;
    }

    for &header_id in cfg.back_edge_preds.keys() {
        ctx.ssa.seal_block(header_id);
    }

    let inline_samplers = ctx.inline_samplers.bindings_by_slot().clone();
    let root_argument_layout = ctx.root_layout;
    let mut blocks = ctx.ssa.finish();
    forward_lane_spills(&mut blocks, &ctx.lane_writes);
    ctx.image_descriptor_words
        .restore_index_uses(&mut blocks, &mut ctx.masked_writes);
    ctx.code_pointers
        .set_instruction_extents(&program.instructions);
    let code_data = embed_code_data(&mut blocks, &ctx.code_pointers, &container.bytecode)?;
    resolve_heap_uniformity(&mut blocks);
    let mut module = IrModule {
        stage: container.stage,
        hw_stage: container.hw_stage,
        wave_size: program.wave_size,
        workgroup_size: container.register_contract.workgroup_size,
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout,
        mesh: container.register_contract.mesh.clone(),
        fragment_control: fragment_control_of(container),
        code_data,
        blocks,
    };
    fold_lane_mask_bits(&mut module);
    fold_select_chains(&mut module);
    reduce_whole_wave_ladders(&mut module);
    retype_integer_images(&mut module, &ctx.masked_writes)?;
    eliminate_dead_instructions(&mut module);
    ctx.image_descriptor_words
        .resolve_reads(&mut module, &ctx.masked_writes);
    module.bindings = reconcile_bindings(&container.bindings, &module.blocks, &inline_samplers);
    Ok(module)
}
