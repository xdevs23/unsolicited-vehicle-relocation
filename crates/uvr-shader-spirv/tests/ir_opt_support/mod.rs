// SPDX-License-Identifier: MIT

use std::io::Write;
use std::process::{Command, Stdio};

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    IrModule, LoweringFeatureFlags, LoweringTarget, OptimizationConfig, OptimizationProfile,
    SpirvEmitterSlot, optimize_module_with_config, profile_passes, run_pass, verify_module,
};

pub fn spirv_lowering_target() -> LoweringTarget {
    LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(16),
        subgroup_max_size: Some(32),
        max_compute_workgroup_subgroups: Some(64),
        max_compute_shared_memory_bytes: 32_768,
        max_uniform_buffer_bytes: 65_536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE | PipelineStageMask::MESH,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features: LoweringFeatureFlags::all(),
    }
}

pub fn validate_spirv(words: &[u32]) {
    let explicit_bin = std::env::var_os("SPIRV_VAL_BIN");
    let program = explicit_bin
        .as_deref()
        .unwrap_or_else(|| std::ffi::OsStr::new("spirv-val"));
    let mut child = match Command::new(program)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) => {
            if explicit_bin.is_none() && err.kind() == std::io::ErrorKind::NotFound {
                return;
            }
            panic!(
                "failed spawning spirv validator ({}): {err}",
                program.to_string_lossy()
            );
        }
    };
    let Some(mut stdin) = child.stdin.take() else {
        panic!("spirv validator stdin pipe unavailable");
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Err(err) = stdin.write_all(&bytes) {
        panic!("failed writing SPIR-V to spirv-val: {err}");
    }
    drop(stdin);
    match child.wait_with_output() {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
    }
}

pub fn optimize_verifying_each_pass(module: &IrModule, profile: OptimizationProfile) -> IrModule {
    let mut stepped = module.clone();
    let passes = profile_passes(profile);
    match profile {
        OptimizationProfile::Tier1FastCold => {
            for &pass in passes {
                if run_pass(&mut stepped, pass) {
                    assert_eq!(verify_module(&stepped), Ok(()));
                }
                assert_eq!(verify_module(&stepped), Ok(()));
            }
        }
        OptimizationProfile::Tier2HotThroughput => {
            if run_pass(&mut stepped, passes[0]) {
                assert_eq!(verify_module(&stepped), Ok(()));
            }
            let inst_count: usize = stepped.blocks.iter().map(|b| b.instructions.len()).sum();
            let budget = inst_count
                .saturating_add(stepped.blocks.len())
                .saturating_add(1);
            for _ in 0..budget {
                let mut iter_changed = false;
                for &pass in &passes[1..] {
                    if run_pass(&mut stepped, pass) {
                        iter_changed = true;
                    }
                    assert_eq!(verify_module(&stepped), Ok(()));
                }
                if !iter_changed {
                    break;
                }
            }
        }
    }
    let Ok((direct, report)) =
        optimize_module_with_config(module, OptimizationConfig::new(profile))
    else {
        panic!("optimize_module_with_config failed");
    };
    assert!(report.converged);
    assert_eq!(direct, stepped);
    direct
}

pub fn emit_and_validate_all_profiles(module: &IrModule) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    assert_eq!(verify_module(module), Ok(()));
    let mut store = LayerStore::new();
    uvr_shader_spirv::register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("spirv emitter must register");
    };
    let target = spirv_lowering_target();
    let emit_valid = |m: &IrModule| {
        let Ok(bin) = emitter.emit(m, &target) else {
            panic!("module must emit");
        };
        validate_spirv(&bin.words);
        bin.words
    };
    let orig = emit_valid(module);
    let t1 = emit_valid(&optimize_verifying_each_pass(
        module,
        OptimizationProfile::Tier1FastCold,
    ));
    let t2 = emit_valid(&optimize_verifying_each_pass(
        module,
        OptimizationProfile::Tier2HotThroughput,
    ));
    (orig, t1, t2)
}
