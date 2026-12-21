// SPDX-License-Identifier: MIT

use crate::ir::IrModule;
use crate::ir_opt_algebra::run_algebraic_simplify;
use crate::ir_opt_cfg::{normalize_cfg, simplify_cfg};
use crate::ir_opt_gvn::run_gvn;
use crate::ir_opt_licm::run_licm;
use crate::ir_opt_local::{eliminate_dead_code, propagate_copies_and_constants};
use crate::ir_opt_mem::run_memory_opt;
use crate::ir_opt_sccp::run_sccp;
use crate::ir_verify::{IrVerifyError, verify_module};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptimizationProfile {
    Tier1FastCold,
    Tier2HotThroughput,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptimizationPass {
    NormalizeCfg,
    LocalCopyConstProp,
    DeadCodeElimination,
    Sccp,
    AlgebraicSimplify,
    Gvn,
    Licm,
    MemoryForwardAndDse,
    SimplifyCfg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimizationConfig {
    pub profile: OptimizationProfile,
}

impl OptimizationConfig {
    #[must_use]
    pub const fn new(profile: OptimizationProfile) -> Self {
        Self { profile }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptimizationReport {
    pub profile: OptimizationProfile,
    pub passes_run: Vec<OptimizationPass>,
    pub iterations: usize,
    pub changed: bool,
    pub converged: bool,
}

const TIER1_PASSES: &[OptimizationPass] = &[
    OptimizationPass::NormalizeCfg,
    OptimizationPass::LocalCopyConstProp,
    OptimizationPass::DeadCodeElimination,
];

const TIER2_PASSES: &[OptimizationPass] = &[
    OptimizationPass::NormalizeCfg,
    OptimizationPass::Sccp,
    OptimizationPass::AlgebraicSimplify,
    OptimizationPass::Gvn,
    OptimizationPass::MemoryForwardAndDse,
    OptimizationPass::Licm,
    OptimizationPass::SimplifyCfg,
    OptimizationPass::DeadCodeElimination,
];

#[must_use]
pub const fn profile_passes(profile: OptimizationProfile) -> &'static [OptimizationPass] {
    match profile {
        OptimizationProfile::Tier1FastCold => TIER1_PASSES,
        OptimizationProfile::Tier2HotThroughput => TIER2_PASSES,
    }
}

pub fn run_pass(module: &mut IrModule, pass: OptimizationPass) -> bool {
    match pass {
        OptimizationPass::NormalizeCfg => normalize_cfg(module),
        OptimizationPass::LocalCopyConstProp => propagate_copies_and_constants(module),
        OptimizationPass::DeadCodeElimination => eliminate_dead_code(module),
        OptimizationPass::Sccp => run_sccp(module),
        OptimizationPass::AlgebraicSimplify => run_algebraic_simplify(module),
        OptimizationPass::Gvn => run_gvn(module),
        OptimizationPass::Licm => run_licm(module),
        OptimizationPass::MemoryForwardAndDse => run_memory_opt(module),
        OptimizationPass::SimplifyCfg => simplify_cfg(module),
    }
}

fn execute_pass(
    module: &mut IrModule,
    pass: OptimizationPass,
    passes_run: &mut Vec<OptimizationPass>,
) -> bool {
    let changed = run_pass(module, pass);
    passes_run.push(pass);
    changed
}

pub fn optimize_module(
    module: &IrModule,
    profile: OptimizationProfile,
) -> Result<IrModule, IrVerifyError> {
    let (optimized, _) = optimize_module_with_config(module, OptimizationConfig::new(profile))?;
    Ok(optimized)
}

pub fn optimize_module_with_config(
    module: &IrModule,
    config: OptimizationConfig,
) -> Result<(IrModule, OptimizationReport), IrVerifyError> {
    verify_module(module)?;
    let mut working = module.clone();
    let mut passes_run = Vec::new();
    let mut any_changed = false;
    let mut iterations = 0usize;
    let mut converged = true;

    match config.profile {
        OptimizationProfile::Tier1FastCold => {
            iterations = 1;
            for &pass in TIER1_PASSES {
                if execute_pass(&mut working, pass, &mut passes_run) {
                    any_changed = true;
                }
            }
        }
        OptimizationProfile::Tier2HotThroughput => {
            if execute_pass(&mut working, TIER2_PASSES[0], &mut passes_run) {
                any_changed = true;
            }
            let inst_count: usize = working.blocks.iter().map(|b| b.instructions.len()).sum();
            let iteration_budget = inst_count
                .saturating_add(working.blocks.len())
                .saturating_add(1);
            converged = false;
            for _ in 0..iteration_budget {
                iterations += 1;
                let mut iter_changed = false;
                for &pass in &TIER2_PASSES[1..] {
                    if execute_pass(&mut working, pass, &mut passes_run) {
                        iter_changed = true;
                    }
                }
                if iter_changed {
                    any_changed = true;
                } else {
                    converged = true;
                    break;
                }
            }
        }
    }

    verify_module(&working)?;

    let report = OptimizationReport {
        profile: config.profile,
        passes_run,
        iterations,
        changed: any_changed,
        converged,
    };
    Ok((working, report))
}
