// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_shader_core::{
    BlockId, DecodedContainer, InterpolationMode, IrModule, IrOp, ScalarType, ShaderError, WaveSize,
};

use crate::cfg::{CfgTerminator, ControlFlowGraph};
use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::descriptor_track::{DescriptorFetchKind, find_descriptor_fetch_pcs, ranges_overlap};
use crate::inline_sampler::InlineSamplerTracker;
use crate::ir_dce::eliminate_dead_instructions;
use crate::lift_atomic::lift_ds_or_flat;
use crate::lift_bindings::reconcile_bindings;
use crate::lift_exp::{ExpArgs, lift_exp, lift_vintrp};
use crate::lift_image::{MimgArgs, lift_mimg};
use crate::lift_lanes::BlockCseCache;
use crate::lift_mem::{BufferArgs, SmemArgs, lift_mtbuf, lift_mubuf, lift_smem};
use crate::lift_scalar::{lift_sop1, lift_sopp_body};
use crate::lift_sop2::{lift_sop2, lift_sopc};
use crate::lift_sopk::lift_sopk;
use crate::lift_vector::{VopArgs, lift_vop};
use crate::lift_vop3p::{Vop3pArgs, lift_vop3p};
use crate::opcodes::{
    SOP1_OP_SWAPPC_B64, SOPP_OP_BRANCH, VOP_SWAP_B32, VOP2_BASE, is_sopp_endpgm, sop1_writes_exec,
    vopc_writes_exec,
};
use crate::operand::{ScalarDst, SrcOperand};
use crate::ssa::{RegKey, SsaBuilder};

pub struct LiftContext<'a> {
    pub container: &'a DecodedContainer,
    pub ssa: SsaBuilder,
    pub descriptor_fetch_pcs: HashMap<usize, DescriptorFetchKind>,
    pub sgpr_descriptor_slot: HashMap<u8, (u32, u8)>,
    pub cse_cache: BlockCseCache,
    pub inline_samplers: InlineSamplerTracker,
    pub max_vgpr: u8,
}

fn is_exec_dst(dst: ScalarDst) -> bool {
    matches!(dst, ScalarDst::ExecLo | ScalarDst::ExecHi)
}

fn program_writes_exec(program: &DecodedProgram) -> bool {
    program.instructions.iter().any(|inst| match &inst.kind {
        Gfx10InstKind::Sop1 { op, sdst, .. } => is_exec_dst(*sdst) || sop1_writes_exec(*op),
        Gfx10InstKind::Sop2 { sdst, .. }
        | Gfx10InstKind::Sopk { sdst, .. }
        | Gfx10InstKind::Smem { sdata: sdst, .. } => is_exec_dst(*sdst),
        Gfx10InstKind::Vop { op, sdst, .. } => {
            sdst.is_some_and(is_exec_dst)
                || (*op < VOP2_BASE && u8::try_from(*op).is_ok_and(vopc_writes_exec))
        }
        _ => false,
    })
}

fn program_has_vintrp(program: &DecodedProgram) -> bool {
    program
        .instructions
        .iter()
        .any(|inst| matches!(inst.kind, Gfx10InstKind::Vintrp { .. }))
}

fn program_has_fetch_shader(program: &DecodedProgram) -> bool {
    program.instructions.iter().any(|inst| {
        matches!(
            inst.kind,
            Gfx10InstKind::Sop1 {
                op: SOP1_OP_SWAPPC_B64,
                ..
            }
        )
    })
}

fn program_max_vgpr(program: &DecodedProgram, input_vgprs: u8) -> u8 {
    let mut max_v = input_vgprs.saturating_sub(1);
    for inst in &program.instructions {
        match &inst.kind {
            Gfx10InstKind::Vop { op, vdst, src0, .. } => {
                max_v = max_v.max(*vdst);
                if *op == VOP_SWAP_B32
                    && let SrcOperand::Vgpr(src_v) = *src0
                {
                    max_v = max_v.max(src_v);
                }
            }
            Gfx10InstKind::Vop3p { vdst, .. }
            | Gfx10InstKind::Vintrp { vdst, .. }
            | Gfx10InstKind::Ds { vdst, .. }
            | Gfx10InstKind::Flat { vdst, .. } => max_v = max_v.max(*vdst),
            Gfx10InstKind::Mubuf { vdata, .. }
            | Gfx10InstKind::Mtbuf { vdata, .. }
            | Gfx10InstKind::Mimg { vdata, .. } => max_v = max_v.max(vdata.saturating_add(3)),
            _ => {}
        }
    }
    max_v
}

impl<'a> LiftContext<'a> {
    pub fn new(
        container: &'a DecodedContainer,
        wave_size: WaveSize,
        cfg: &ControlFlowGraph,
        has_exec_writes: bool,
        descriptor_fetch_pcs: HashMap<usize, DescriptorFetchKind>,
        inline_samplers: InlineSamplerTracker,
        max_vgpr: u8,
    ) -> Self {
        let preds = cfg.blocks.iter().map(|b| b.preds.clone()).collect();
        let mut ssa = SsaBuilder::new(preds, wave_size);
        ssa.set_exec_modified(has_exec_writes);
        Self {
            container,
            ssa,
            descriptor_fetch_pcs,
            sgpr_descriptor_slot: HashMap::new(),
            cse_cache: BlockCseCache::default(),
            inline_samplers,
            max_vgpr,
        }
    }

    pub fn resolve_descriptor_slot(&self, base_sgpr: u8) -> u32 {
        self.sgpr_descriptor_slot
            .get(&base_sgpr)
            .map_or_else(|| u32::from(base_sgpr / 4), |&(slot, _)| slot)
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
        block: BlockId,
        inst: &Gfx10InstKind,
        pc: usize,
    ) -> Result<(), ShaderError> {
        match inst {
            Gfx10InstKind::Vintrp {
                op,
                vdst,
                attr,
                attr_chan,
                ..
            } => {
                lift_vintrp(self, block, *op, *vdst, *attr, *attr_chan);
                Ok(())
            }
            Gfx10InstKind::Mimg {
                op,
                dmask,
                dim,
                vdata,
                vaddrs,
                srsrc,
                ssamp,
                glc,
                ..
            } => lift_mimg(
                self,
                block,
                &MimgArgs {
                    op: *op,
                    dmask: *dmask,
                    dim: *dim,
                    vdata: *vdata,
                    vaddrs,
                    srsrc: *srsrc,
                    ssamp: *ssamp,
                    glc: *glc,
                },
                pc,
            ),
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
                    block,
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
            _ => lift_ds_or_flat(self, block, inst, pc),
        }
    }

    fn lift_mem_instruction(
        &mut self,
        block: BlockId,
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
                block,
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
                let (is_mubuf, glc) = match inst {
                    Gfx10InstKind::Mubuf { glc, .. } => (true, *glc),
                    _ => (false, false),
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
                if is_mubuf {
                    lift_mubuf(self, block, &args, pc)
                } else {
                    lift_mtbuf(self, block, &args, pc)
                }
            }
            _ => self.lift_image_or_exp(block, inst, pc),
        }
    }

    fn lift_instruction(
        &mut self,
        block: BlockId,
        inst: &Gfx10InstKind,
        pc: usize,
    ) -> Result<(), ShaderError> {
        match inst {
            Gfx10InstKind::Sopp { op, .. } => lift_sopp_body(self, block, *op, pc),
            Gfx10InstKind::Sopc { op, src0, src1 } => lift_sopc(self, block, *op, *src0, *src1, pc),
            Gfx10InstKind::Sop1 { op, sdst, src0 } => lift_sop1(self, block, *op, *sdst, *src0, pc),
            Gfx10InstKind::Sopk {
                op, sdst, simm16, ..
            } => lift_sopk(self, block, *op, *sdst, *simm16, pc),
            Gfx10InstKind::Sop2 {
                op,
                sdst,
                src0,
                src1,
            } => lift_sop2(self, block, *op, *sdst, *src0, *src1, pc),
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
                block,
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
                block,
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
            _ => self.lift_mem_instruction(block, inst, pc),
        }
    }
}

fn emit_cfg_terminator(ctx: &mut LiftContext<'_>, cfg_block: &crate::cfg::CfgBlock) {
    let cond_val = match cfg_block.terminator {
        CfgTerminator::CondBranch { cond, .. } => Some(ctx.eval_branch_cond(cfg_block.id, cond)),
        CfgTerminator::Branch { .. } | CfgTerminator::Endpgm | CfgTerminator::Unreachable => None,
    };
    if let Some(loop_info) = cfg_block.loop_header {
        ctx.ssa.emit_void(
            cfg_block.id,
            IrOp::LoopMerge {
                merge_block: loop_info.merge_block,
                continue_block: loop_info.continue_block,
            },
        );
    }
    match cfg_block.terminator {
        CfgTerminator::Branch { target } => {
            ctx.ssa.emit_void(cfg_block.id, IrOp::Branch { target });
        }
        CfgTerminator::CondBranch {
            true_target,
            false_target,
            merge_block,
            ..
        } => {
            if let Some(cond) = cond_val {
                ctx.ssa.emit_void(
                    cfg_block.id,
                    IrOp::BranchConditional {
                        cond,
                        true_target,
                        false_target,
                        merge_block,
                    },
                );
            }
        }
        CfgTerminator::Endpgm => ctx.ssa.emit_void(cfg_block.id, IrOp::Return),
        CfgTerminator::Unreachable => ctx.ssa.emit_void(cfg_block.id, IrOp::Unreachable),
    }
}

pub fn lift_module(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
) -> Result<IrModule, ShaderError> {
    let has_exec_writes = program_writes_exec(program);
    let descriptor_fetch_pcs = find_descriptor_fetch_pcs(program);
    let inline_samplers =
        InlineSamplerTracker::analyze(program, cfg, &descriptor_fetch_pcs, &container.bindings);
    let max_vgpr = program_max_vgpr(program, container.register_contract.input_vgpr_count);
    let mut ctx = LiftContext::new(
        container,
        program.wave_size,
        cfg,
        has_exec_writes,
        descriptor_fetch_pcs,
        inline_samplers,
        max_vgpr,
    );
    ctx.seed_entry_registers(
        program_has_vintrp(program),
        program_has_fetch_shader(program),
    );

    for cfg_block in &cfg.blocks {
        ctx.cse_cache.clear();
        if !cfg.back_edge_preds.contains_key(&cfg_block.id) {
            ctx.ssa.seal_block(cfg_block.id);
        }

        let body_end = if cfg_block.inst_start >= cfg_block.inst_end {
            cfg_block.inst_start
        } else {
            match cfg_block.terminator {
                CfgTerminator::Endpgm
                | CfgTerminator::Unreachable
                | CfgTerminator::CondBranch { .. } => cfg_block.inst_end.saturating_sub(1),
                CfgTerminator::Branch { .. } => {
                    let last = &program.instructions[cfg_block.inst_end - 1];
                    if matches!(
                        last.kind,
                        Gfx10InstKind::Sopp { op, .. } if op == SOPP_OP_BRANCH || is_sopp_endpgm(op)
                    ) {
                        cfg_block.inst_end.saturating_sub(1)
                    } else {
                        cfg_block.inst_end
                    }
                }
            }
        };

        for inst in &program.instructions[cfg_block.inst_start..body_end] {
            ctx.lift_instruction(cfg_block.id, &inst.kind, inst.pc)?;
        }

        if let Some((slot, val)) = cfg_block.cfg_route_write {
            let route_val = ctx.ssa.emit_const(ScalarType::U32, u64::from(val));
            ctx.ssa
                .write_reg(RegKey::CfgRoute(slot), cfg_block.id, route_val);
        }

        emit_cfg_terminator(&mut ctx, cfg_block);
    }

    for &header_id in cfg.back_edge_preds.keys() {
        ctx.ssa.seal_block(header_id);
    }

    let inline_samplers = ctx.inline_samplers.bindings_by_slot().clone();
    let blocks = ctx.ssa.finish();
    let mut module = IrModule {
        stage: container.stage,
        hw_stage: container.hw_stage,
        wave_size: program.wave_size,
        workgroup_size: container.register_contract.workgroup_size,
        entry_block: BlockId(0),
        bindings: Vec::new(),
        blocks,
    };
    eliminate_dead_instructions(&mut module);
    module.bindings = reconcile_bindings(&container.bindings, &module.blocks, &inline_samplers);
    Ok(module)
}
