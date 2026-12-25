// SPDX-License-Identifier: MIT

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use uvr_shader_core::{
    ContainerDecoderSlot, IrModule, IrOp, IsaLifterSlot, OptimizationProfile, ShaderStage,
    SpirvEmitterSlot, optimize_module,
};

use crate::tests_spirv_support::{targets_with_and_without_16bit, validate_spirv_vulkan13};

const DUMP_DIR_VAR: &str = "UVR_SHADER_DUMP_DIR";

fn dumped_containers(dir: &Path) -> Vec<PathBuf> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => panic!("shader dump directory {} unreadable: {err}", dir.display()),
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|ext| ext == "bin" || ext == "dxbc")
        })
        .collect();
    paths.sort();
    paths
}

fn memory_effect_count(module: &IrModule) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| {
            matches!(
                inst.op,
                IrOp::BufferStore { .. }
                    | IrOp::GlobalStore { .. }
                    | IrOp::ImageStore { .. }
                    | IrOp::SharedStore { .. }
                    | IrOp::BufferAtomic { .. }
                    | IrOp::GlobalAtomic { .. }
                    | IrOp::SharedAtomic { .. }
                    | IrOp::ImageAtomic { .. }
                    | IrOp::ImageAtomicCompareExchange { .. }
                    | IrOp::Barrier { .. }
            )
        })
        .count()
}

fn branch_count(module: &IrModule) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| matches!(inst.op, IrOp::BranchConditional { .. }))
        .count()
}

fn check_dumped_compute_shader(path: &Path) -> bool {
    let store = uvr_shader_registry::build_store();
    let (Ok(decoders), Ok(lifters), Ok(emitters)) = (
        store.all::<ContainerDecoderSlot>(),
        store.all::<IsaLifterSlot>(),
        store.all::<SpirvEmitterSlot>(),
    ) else {
        panic!("shader stages must be registered");
    };
    let raw = match fs::read(path) {
        Ok(raw) => raw,
        Err(err) => panic!("{} unreadable: {err}", path.display()),
    };
    let Some(container) = decoders.iter().find_map(|d| d.decode(&raw).ok()) else {
        panic!("{} did not decode", path.display());
    };
    if container.stage != ShaderStage::Compute {
        return false;
    }
    let lifted = match lifters[0].lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("{} did not lift: {err}", path.display()),
    };
    let optimized = match optimize_module(&lifted, OptimizationProfile::Tier2HotThroughput) {
        Ok(module) => module,
        Err(err) => panic!("{} did not optimize: {err}", path.display()),
    };
    let lifted_effects = memory_effect_count(&lifted);
    let optimized_effects = memory_effect_count(&optimized);
    assert!(
        optimized_effects * 5 >= lifted_effects * 4,
        "{} lost too many memory side effects: {optimized_effects}/{lifted_effects}",
        path.display()
    );
    let lifted_branches = branch_count(&lifted);
    let optimized_branches = branch_count(&optimized);
    assert!(
        optimized_branches * 10 >= lifted_branches * 7,
        "{} lost too many conditional branches: {optimized_branches}/{lifted_branches}",
        path.display()
    );
    for target in targets_with_and_without_16bit() {
        for module in [&lifted, &optimized] {
            match emitters[0].emit(module, &target) {
                Ok(spv) => validate_spirv_vulkan13(&spv.words),
                Err(err) => panic!("{} did not emit: {err}", path.display()),
            }
        }
    }
    true
}

#[test]
#[ignore = "requires UVR_SHADER_DUMP_DIR pointing to real dumped shader containers"]
fn dumped_compute_shaders_survive_tier2_and_validate() {
    let Some(dir) = std::env::var_os(DUMP_DIR_VAR) else {
        panic!("{DUMP_DIR_VAR} must be set when running dumped shader corpus test");
    };
    let paths = dumped_containers(Path::new(&dir));
    let cursor = AtomicUsize::new(0);
    let checked = AtomicUsize::new(0);
    let workers = thread::available_parallelism().map_or(1, usize::from);
    let check_remaining = || {
        while let Some(path) = paths.get(cursor.fetch_add(1, Ordering::Relaxed)) {
            if check_dumped_compute_shader(path) {
                assert!(checked.fetch_add(1, Ordering::Relaxed) < paths.len());
            }
        }
    };
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(paths.len()))
            .map(|_| scope.spawn(check_remaining))
            .collect();
        for handle in handles {
            if let Err(panic) = handle.join() {
                std::panic::resume_unwind(panic);
            }
        }
    });
    let checked = checked.load(Ordering::Relaxed);
    eprintln!("checked {checked} dumped compute shaders");
    assert!(checked > 0, "no compute shader found in the dump directory");
}
