// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::thread;

use ash::vk::{self, Handle};
use uvr_actor::ActorHandle;
use uvr_gfx_core::{
    CompiledShaderStage, DeviceOpenRequest, GfxOperation, GraphicsDevice, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineLibraryHandle, ShaderStage,
};

use super::super::actor::PipelineTableCommand;
use super::{
    BuildPinCacheMode, CacheDeltaExportPin, FakeCacheDevice, PipelineBuildPin,
    destroy_actor_cleanly, export_bytes, import_pipeline_cache_batch_with,
    import_pipeline_cache_with, insert_layout, insert_library, merge_pipeline_cache_blobs_with,
    spawn_test_actor_with,
};
use crate::cache_probe::build_noop_compute_spirv;
use crate::device::VulkanDevice;
use crate::error::VulkanError;
use crate::instance::VulkanInstance;
use crate::pipeline_build::RawCreatedPipeline;
use crate::probe::probe_and_select_device;

const TWO_TIER_FEEDBACK: BuildPinCacheMode = BuildPinCacheMode::TwoTier {
    creation_feedback: true,
};
const TWO_TIER_NO_FEEDBACK: BuildPinCacheMode = BuildPinCacheMode::TwoTier {
    creation_feedback: false,
};

fn acquire_pin<'a>(
    actor: &'a ActorHandle<PipelineTableCommand>,
    device: &'a FakeCacheDevice,
    mode: BuildPinCacheMode,
    layout: PipelineLayoutHandle,
    libs: &[PipelineLibraryHandle],
) -> PipelineBuildPin<'a, FakeCacheDevice> {
    let Ok(pin) = PipelineBuildPin::acquire(actor, device, mode, layout, libs) else {
        panic!("build pin must acquire");
    };
    pin
}

fn build_simulated_pipeline_with_feedback(
    device: &FakeCacheDevice,
    pin: &mut PipelineBuildPin<'_, FakeCacheDevice>,
    tag: u8,
    feedback_reports_hit: bool,
) -> Result<RawCreatedPipeline, VulkanError> {
    pin.build_with_cache(|cache, flags, _, _| {
        if flags.contains(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED) {
            if device.cache_contains(cache, tag) {
                return Ok(RawCreatedPipeline {
                    pipeline: vk::Pipeline::from_raw(u64::from(tag)),
                    driver_cache_hit: feedback_reports_hit,
                });
            }
            return Err(VulkanError::driver(
                GfxOperation::CreateComputePipeline,
                vk::Result::PIPELINE_COMPILE_REQUIRED,
            ));
        }
        device.simulate_compile_into(cache, tag);
        Ok(RawCreatedPipeline {
            pipeline: vk::Pipeline::from_raw(u64::from(tag)),
            driver_cache_hit: false,
        })
    })
}

fn build_simulated_pipeline(
    device: &FakeCacheDevice,
    pin: &mut PipelineBuildPin<'_, FakeCacheDevice>,
    tag: u8,
) -> Result<RawCreatedPipeline, VulkanError> {
    build_simulated_pipeline_with_feedback(device, pin, tag, true)
}

fn export_delta_bytes(
    actor: &ActorHandle<PipelineTableCommand>,
    device: &FakeCacheDevice,
) -> Vec<u8> {
    let Ok(lease) = CacheDeltaExportPin::acquire(actor, device) else {
        panic!("delta export pin must acquire");
    };
    let Some(mut lease) = lease else {
        return Vec::new();
    };
    let Ok(bytes) = lease.export_delta() else {
        panic!("delta export must succeed");
    };
    bytes
}

#[test]
fn cache_control_base_seed_hit_skips_worker_cache_and_preserves_feedback() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor_with(true);
    let layout = insert_layout(&actor, 100);

    assert!(import_pipeline_cache_with(&actor, &device, &[1, 2, 3]).is_ok());
    assert_eq!(device.store.read().live_caches.len(), 1);

    let mut pin = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[]);
    let Ok(created) = build_simulated_pipeline_with_feedback(&device, &mut pin, 2, true) else {
        panic!("base seed hit must succeed");
    };
    assert!(created.driver_cache_hit);
    assert_eq!(pin.cache(), vk::PipelineCache::null());
    drop(pin);

    let mut pin_false_fb = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[]);
    let Ok(created_false_fb) =
        build_simulated_pipeline_with_feedback(&device, &mut pin_false_fb, 2, false)
    else {
        panic!("base seed hit with false feedback must succeed");
    };
    assert!(!created_false_fb.driver_cache_hit);
    drop(pin_false_fb);

    let mut pin_no_fb = acquire_pin(&actor, &device, TWO_TIER_NO_FEEDBACK, layout, &[]);
    let Ok(created_no_fb) =
        build_simulated_pipeline_with_feedback(&device, &mut pin_no_fb, 2, false)
    else {
        panic!("base seed hit without feedback must succeed");
    };
    assert!(created_no_fb.driver_cache_hit);
    drop(pin_no_fb);

    assert_eq!(device.store.read().live_caches.len(), 1);
    assert_eq!(export_delta_bytes(&actor, &device), Vec::<u8>::new());

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn cache_control_miss_exports_only_new_delta_and_promotes_session_seed() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor_with(true);
    let layout = insert_layout(&actor, 101);

    assert!(import_pipeline_cache_with(&actor, &device, &[1, 2]).is_ok());

    let mut miss_pin = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[]);
    let Ok(created_miss) = build_simulated_pipeline(&device, &mut miss_pin, 42) else {
        panic!("miss compile must succeed");
    };
    assert!(!created_miss.driver_cache_hit);
    assert!(!device.cache_contains(miss_pin.cache(), 1));
    assert!(!device.cache_contains(miss_pin.cache(), 2));
    assert!(device.cache_contains(miss_pin.cache(), 42));
    drop(miss_pin);

    assert_eq!(export_delta_bytes(&actor, &device), vec![42]);
    assert_eq!(export_delta_bytes(&actor, &device), Vec::<u8>::new());
    assert_eq!(device.store.read().live_caches.len(), 2);

    let mut session_hit_pin = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[]);
    let Ok(created_hit) = build_simulated_pipeline(&device, &mut session_hit_pin, 42) else {
        panic!("session seed hit must succeed");
    };
    assert!(created_hit.driver_cache_hit);
    assert_eq!(session_hit_pin.cache(), vk::PipelineCache::null());
    drop(session_hit_pin);
    assert_eq!(export_delta_bytes(&actor, &device), Vec::<u8>::new());

    let mut second_miss_pin = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[]);
    assert!(build_simulated_pipeline(&device, &mut second_miss_pin, 43).is_ok());
    drop(second_miss_pin);

    assert_eq!(export_delta_bytes(&actor, &device), vec![43]);
    assert_eq!(export_delta_bytes(&actor, &device), Vec::<u8>::new());
    assert_eq!(export_bytes(&actor, &device), vec![1, 2, 42, 43]);

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn gpl_library_fast_link_skips_probes_and_delta_while_lto_uses_two_tier_cache() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor_with(true);
    let layout = insert_layout(&actor, 105);
    assert!(import_pipeline_cache_with(&actor, &device, &[10]).is_ok());

    let mut lib_pin = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[]);
    assert!(build_simulated_pipeline(&device, &mut lib_pin, 11).is_ok());
    drop(lib_pin);
    let lib = insert_library(&actor, 205);
    assert_eq!(export_delta_bytes(&actor, &device), vec![11]);
    let live_before_fast_link = device.store.read().live_caches.len();

    let mut fast_link_pin = acquire_pin(&actor, &device, BuildPinCacheMode::None, layout, &[lib]);
    let mut fast_link_calls = 0usize;
    let fast_res = fast_link_pin.build_with_cache(|cache, flags, vk_layout, vk_libs| {
        fast_link_calls += 1;
        assert_eq!(cache, vk::PipelineCache::null());
        assert_eq!(flags, vk::PipelineCreateFlags::empty());
        assert_eq!(vk_layout.as_raw(), 105);
        assert_eq!(vk_libs.len(), 1);
        assert_eq!(vk_libs[0].as_raw(), 205);
        Ok(RawCreatedPipeline {
            pipeline: vk::Pipeline::from_raw(305),
            driver_cache_hit: false,
        })
    });
    assert!(fast_res.is_ok());
    assert_eq!(fast_link_calls, 1);
    assert_eq!(fast_link_pin.cache(), vk::PipelineCache::null());
    drop(fast_link_pin);
    assert_eq!(device.store.read().live_caches.len(), live_before_fast_link);
    assert_eq!(export_delta_bytes(&actor, &device), Vec::<u8>::new());

    let mut lto_pin = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[lib]);
    assert!(build_simulated_pipeline(&device, &mut lto_pin, 12).is_ok());
    drop(lto_pin);
    assert_eq!(export_delta_bytes(&actor, &device), vec![12]);

    let mut lto_hit_pin = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[lib]);
    let Ok(lto_hit) = build_simulated_pipeline(&device, &mut lto_hit_pin, 12) else {
        panic!("lto session hit must succeed");
    };
    assert!(lto_hit.driver_cache_hit);
    drop(lto_hit_pin);
    assert_eq!(export_delta_bytes(&actor, &device), Vec::<u8>::new());

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn cache_control_concurrent_builds_exports_imports_and_destroy_all_never_deadlock_or_leak() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor_with(true);
    let layout = insert_layout(&actor, 106);

    assert!(import_pipeline_cache_batch_with(&actor, &device, &[&[1, 2], &[3]]).is_ok());

    thread::scope(|scope| {
        let workers: Vec<_> = (0u8..4)
            .map(|worker_idx| {
                let (actor_ref, device_ref) = (&actor, &device);
                scope.spawn(move || {
                    for step in 0u8..20 {
                        let tag = 20 + worker_idx * 20 + step;
                        let mut pin =
                            acquire_pin(actor_ref, device_ref, TWO_TIER_FEEDBACK, layout, &[]);
                        assert!(build_simulated_pipeline(device_ref, &mut pin, tag).is_ok());
                    }
                })
            })
            .collect();

        let delta_exporter = scope.spawn(|| {
            for _ in 0..20 {
                let delta = export_delta_bytes(&actor, &device);
                assert!(!delta.contains(&1));
            }
        });
        let full_exporter = scope.spawn(|| {
            for _ in 0..10 {
                let bytes = export_bytes(&actor, &device);
                for seed in [1u8, 2, 3] {
                    assert!(bytes.contains(&seed));
                }
            }
        });
        let importer = scope.spawn(|| {
            for tag in 200u8..205 {
                assert!(import_pipeline_cache_batch_with(&actor, &device, &[&[tag]]).is_ok());
            }
        });

        for handle in workers {
            assert!(handle.join().is_ok());
        }
        assert!(delta_exporter.join().is_ok());
        assert!(full_exporter.join().is_ok());
        assert!(importer.join().is_ok());
    });

    let exported = export_bytes(&actor, &device);
    for expected in [1u8, 2, 3].into_iter().chain(20u8..100).chain(200u8..205) {
        assert!(exported.contains(&expected));
    }

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn delta_export_failure_rolls_back_dirty_workers_without_leaking_handles() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor_with(true);
    let layout = insert_layout(&actor, 102);

    let mut pin1 = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[]);
    assert!(build_simulated_pipeline(&device, &mut pin1, 50).is_ok());
    drop(pin1);
    assert_eq!(device.store.read().live_caches.len(), 1);

    device.set_merge_failure(Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    let Ok(Some(mut failed_merge_lease)) = CacheDeltaExportPin::acquire(&actor, &device) else {
        panic!("delta lease must acquire");
    };
    assert!(matches!(
        failed_merge_lease.export_delta(),
        Err(VulkanError::Driver {
            operation: GfxOperation::MergePipelineCaches,
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        })
    ));
    drop(failed_merge_lease);
    assert_eq!(device.store.read().live_caches.len(), 1);

    device.set_merge_failure(None);
    device.set_export_failure(Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    let Ok(Some(mut failed_export_lease)) = CacheDeltaExportPin::acquire(&actor, &device) else {
        panic!("delta lease 2 must acquire");
    };
    assert!(matches!(
        failed_export_lease.export_delta(),
        Err(VulkanError::Driver {
            operation: GfxOperation::ExportPipelineCache,
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        })
    ));
    drop(failed_export_lease);
    assert_eq!(device.store.read().live_caches.len(), 1);

    device.set_export_failure(None);
    assert_eq!(export_delta_bytes(&actor, &device), vec![50]);
    assert_eq!(device.store.read().live_caches.len(), 1);

    let mut pin2 = acquire_pin(&actor, &device, TWO_TIER_FEEDBACK, layout, &[]);
    assert!(build_simulated_pipeline(&device, &mut pin2, 51).is_ok());
    drop(pin2);
    assert_eq!(device.store.read().live_caches.len(), 2);

    device.set_fail_merge_on_call(Some((2, vk::Result::ERROR_OUT_OF_HOST_MEMORY)));
    let Ok(Some(mut failed_promote_lease)) = CacheDeltaExportPin::acquire(&actor, &device) else {
        panic!("delta lease 3 must acquire");
    };
    assert!(matches!(
        failed_promote_lease.export_delta(),
        Err(VulkanError::Driver {
            operation: GfxOperation::MergePipelineCaches,
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        })
    ));
    drop(failed_promote_lease);
    assert_eq!(device.store.read().live_caches.len(), 2);

    device.set_fail_merge_on_call(None);
    assert_eq!(export_delta_bytes(&actor, &device), vec![51]);
    assert_eq!(export_bytes(&actor, &device), vec![50, 51]);

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn batch_import_and_blob_merge_destroy_temporary_caches_on_success_and_error() {
    let device = FakeCacheDevice::new();
    let (actor, _) = spawn_test_actor_with(true);

    assert!(
        import_pipeline_cache_batch_with(&actor, &device, &[&[1, 2], &[3], &[], &[4, 5]]).is_ok()
    );
    assert_eq!(device.store.read().live_caches.len(), 1);
    assert_eq!(export_bytes(&actor, &device), vec![1, 2, 3, 4, 5]);
    let live_after_export = device.store.read().live_caches.len();

    device.set_merge_failure(Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    assert!(import_pipeline_cache_batch_with(&actor, &device, &[&[6], &[7]]).is_err());
    assert_eq!(device.store.read().live_caches.len(), live_after_export);

    assert!(merge_pipeline_cache_blobs_with(&device, &[&[10], &[11]]).is_err());
    assert_eq!(device.store.read().live_caches.len(), live_after_export);

    device.set_merge_failure(None);
    assert_eq!(
        merge_pipeline_cache_blobs_with(&device, &[]).ok(),
        Some(Some(Vec::new()))
    );
    assert_eq!(
        merge_pipeline_cache_blobs_with(&device, &[&[], &[9]]).ok(),
        Some(Some(vec![9]))
    );
    assert_eq!(
        merge_pipeline_cache_blobs_with(&device, &[&[10, 11], &[], &[12]]).ok(),
        Some(Some(vec![10, 11, 12]))
    );
    assert_eq!(device.store.read().live_caches.len(), live_after_export);

    destroy_actor_cleanly(&actor, &device);
    assert!(device.store.read().live_caches.is_empty());
}

#[test]
fn hardware_vulkan_delta_export_and_base_seed_hit_round_trip() {
    if !VulkanInstance::is_loader_available() {
        return;
    }
    let Ok(instance) = VulkanInstance::new(false) else {
        return;
    };
    let instance = Arc::new(instance);
    let Ok(probed) = probe_and_select_device(&instance, None, false) else {
        return;
    };
    let cache_control = probed.plan.supports_pipeline_cache_control();
    let request = DeviceOpenRequest {
        enable_presentation: false,
        preferred_device_uuid: None,
        run_pipeline_cache_probe: false,
    };
    let Ok(dev1) = VulkanDevice::open(Arc::clone(&instance), probed, &request) else {
        return;
    };

    let Ok(spirv_words) = build_noop_compute_spirv() else {
        panic!("noop compute spirv must assemble");
    };
    let stage = CompiledShaderStage {
        stage: ShaderStage::Compute,
        spirv_words,
        entry_point: String::from("main"),
        required_subgroup_size: None,
        require_full_subgroups: false,
    };
    let layout_desc = PipelineLayoutDesc {
        bindings: Vec::new(),
        push_constant_bytes: 0,
    };

    let Ok(layout1) = dev1.create_pipeline_layout(&layout_desc) else {
        panic!("layout1 creation must succeed");
    };
    let Ok(pipe1) = dev1.create_compute_pipeline(&stage, layout1) else {
        panic!("compute pipeline 1 creation must succeed");
    };
    assert!(dev1.destroy_pipeline(pipe1.handle).is_ok());
    assert!(dev1.destroy_pipeline_layout(layout1).is_ok());

    let Ok(delta_opt) = dev1.export_pipeline_cache_delta() else {
        panic!("delta export 1 must succeed");
    };
    if !cache_control {
        assert_eq!(delta_opt, None);
        return;
    }
    let Some(delta_bytes) = delta_opt else {
        panic!("cache_control device must support delta export");
    };
    assert_ne!(delta_bytes.len(), 0);
    assert_eq!(dev1.export_pipeline_cache_delta(), Ok(Some(Vec::new())));

    let Ok(merged_opt) = dev1.merge_pipeline_cache_blobs(&[&delta_bytes, &delta_bytes]) else {
        panic!("merge_pipeline_cache_blobs must succeed");
    };
    assert!(merged_opt.is_some_and(|b| !b.is_empty()));

    let Ok(probed2) = probe_and_select_device(&instance, None, false) else {
        panic!("second probe must succeed");
    };
    let Ok(dev2) = VulkanDevice::open(Arc::clone(&instance), probed2, &request) else {
        panic!("second device open must succeed");
    };
    assert!(dev2.import_pipeline_cache_batch(&[&delta_bytes]).is_ok());
    let Ok(layout2) = dev2.create_pipeline_layout(&layout_desc) else {
        panic!("layout2 creation must succeed");
    };
    let Ok(pipe2) = dev2.create_compute_pipeline(&stage, layout2) else {
        panic!("compute pipeline 2 creation must succeed");
    };
    assert!(pipe2.driver_cache_hit);
    assert_eq!(dev2.export_pipeline_cache_delta(), Ok(Some(Vec::new())));
    assert!(dev2.destroy_pipeline(pipe2.handle).is_ok());
    assert!(dev2.destroy_pipeline_layout(layout2).is_ok());
}
