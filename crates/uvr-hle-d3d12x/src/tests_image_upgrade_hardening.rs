// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Mutex;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    GfxError, ImageCopyOp, ImageHandle, ImageUsageFlags, PixelFormat, RecordedGpuOp,
};
use uvr_runtime_core::CreatedComObject;

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::D3D12XError;
use crate::resource_image::{BackingCreateOutcome, ImageCommitOutcome};
use crate::resource_image_upgrade::{ImageUpgradeCommit, commit_image_upgrade};
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::tests::mock_gfx::MockGpuState;
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_image_aliasing_and_upgrade::{
    make_guest_buf, mip_tex_desc, placed_tex, release_objs, setup_module, sync_state,
};
use crate::tests_root_uma_and_upgrade::{
    create_queue_alloc_cmd, execute_cmd, resource_gpu_image as image_info,
};
use crate::uma_image_sync::mark_cpu_dirty_image;

fn copy_resource_cmd(
    module: &D3D12XModule,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    dst: CreatedComObject,
    src: CreatedComObject,
) {
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
    let src_p = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    ok_slot(
        module,
        cmd,
        17,
        &[ptr_u64(&raw const dst_p), ptr_u64(&raw const src_p)],
    );
    execute_cmd(module, queue, cmd);
}

fn recorded_image_copies(mock: &Mutex<MockGpuState>) -> Vec<ImageCopyOp> {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    guard
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyImage(copy) => Some(*copy),
            _ => None,
        })
        .collect()
}

fn created_image_format(mock: &Mutex<MockGpuState>, handle: ImageHandle) -> Option<PixelFormat> {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    guard
        .created_image_formats
        .iter()
        .find_map(|&(img, fmt)| (img == handle).then_some(fmt))
}

fn synthetic_image_handle(raw: u64) -> ImageHandle {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("synthetic handle must be non-zero");
    };
    ImageHandle::new(nz)
}

#[test]
fn upgrade_of_gpu_written_and_cpu_dirty_image_copies_gpu_and_preserves_cpu_dirty() {
    let (module, mock, dev) = setup_module(false, false);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, None);
    let uma_backing = make_guest_buf(65_536, 0x5A);
    let base_desc = mip_tex_desc(32, 32, 2, 0);
    let dst = placed_tex(&module, dev, uma_backing.addr(), &base_desc);
    let src = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &base_desc);
    copy_resource_cmd(&module, queue, cmd, dst, src);

    let Some((old_img, _)) = image_info(&module, dst.handle) else {
        panic!("missing old image");
    };
    assert_eq!(sync_state(&module, dev.handle, old_img), (true, false));
    {
        let Ok(mut tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        mark_cpu_dirty_image(&mut tables, dev.handle, old_img);
    }
    assert_eq!(sync_state(&module, dev.handle, old_img), (true, true));
    if let Ok(mut guard) = mock.lock() {
        guard.submitted_ops.clear();
    }

    let rtv_desc = mip_tex_desc(32, 32, 2, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rtv_sibling = placed_tex(&module, dev, uma_backing.addr(), &rtv_desc);
    assert!(ensure_resource_backing_gpu(&module.inner, rtv_sibling.handle).is_ok());

    let Some((new_img, _)) = image_info(&module, dst.handle) else {
        panic!("missing upgraded image");
    };
    assert_ne!(new_img, old_img);
    assert_eq!(
        image_info(&module, rtv_sibling.handle).map(|(i, _)| i),
        Some(new_img)
    );
    assert_eq!(sync_state(&module, dev.handle, new_img), (true, true));
    let copies = recorded_image_copies(&mock);
    assert_eq!(copies.len(), 2);
    assert_eq!((copies[0].src, copies[0].dst), (old_img, new_img));
    assert_eq!((copies[1].src, copies[1].dst), (old_img, new_img));

    release_objs(&module, &[rtv_sibling, src, dst, cmd, alloc, queue, dev]);
    drop(uma_backing);
}

#[test]
fn failed_gpu_copy_aborts_upgrade_and_preserves_old_image() {
    let (module, mock, dev) = setup_module(false, false);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, None);
    let va = 0x0000_0900_0000_0000u64;
    let base_desc = mip_tex_desc(64, 64, 2, 0);
    let dst = placed_tex(&module, dev, va, &base_desc);
    let src = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &base_desc);
    copy_resource_cmd(&module, queue, cmd, dst, src);

    let Some((old_img, old_usage)) = image_info(&module, dst.handle) else {
        panic!("missing old image");
    };
    assert_eq!(sync_state(&module, dev.handle, old_img), (true, false));
    {
        let Ok(mut guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        guard.submitted_ops.clear();
        guard.fail_next_submit = true;
    }

    let rtv_desc = mip_tex_desc(64, 64, 2, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rtv_sibling = placed_tex(&module, dev, va, &rtv_desc);
    let result = ensure_resource_backing_gpu(&module.inner, rtv_sibling.handle);
    assert_eq!(
        result,
        Err(D3D12XError::Graphics(GfxError::DeviceUnavailable))
    );

    assert_eq!(image_info(&module, dst.handle), Some((old_img, old_usage)));
    assert_eq!(image_info(&module, rtv_sibling.handle), None);
    assert_eq!(sync_state(&module, dev.handle, old_img), (true, false));
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    assert_eq!(guard.created_images, 3);
    assert_eq!(guard.destroyed_images, 1);
    drop(guard);

    release_objs(&module, &[rtv_sibling, src, dst, cmd, alloc, queue, dev]);
}

#[test]
fn srgb_srv_and_unorm_uav_alias_uses_unorm_backing_for_storage() {
    let (module, mock, dev) = setup_module(false, false);

    let va_pre = 0x0000_0A00_0000_0000u64;
    let srgb_srv = placed_tex(&module, dev, va_pre, &tex2d_desc(128, 128, 29, 0));
    let unorm_uav = placed_tex(
        &module,
        dev,
        va_pre,
        &tex2d_desc(128, 128, 28, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    assert!(ensure_resource_backing_gpu(&module.inner, srgb_srv.handle).is_ok());
    assert!(ensure_resource_backing_gpu(&module.inner, unorm_uav.handle).is_ok());

    let Some((pre_img, pre_usage)) = image_info(&module, srgb_srv.handle) else {
        panic!("missing aliased srgb/uav image");
    };
    assert_eq!(
        image_info(&module, unorm_uav.handle),
        Some((pre_img, pre_usage))
    );
    assert!(pre_usage.contains(ImageUsageFlags::STORAGE));
    assert_eq!(
        created_image_format(&mock, pre_img),
        Some(PixelFormat::Rgba8Unorm)
    );

    let va_late = 0x0000_0A10_0000_0000u64;
    let late_srgb = placed_tex(&module, dev, va_late, &tex2d_desc(64, 64, 29, 0));
    assert!(ensure_resource_backing_gpu(&module.inner, late_srgb.handle).is_ok());
    let Some((initial_srgb_img, initial_usage)) = image_info(&module, late_srgb.handle) else {
        panic!("missing initial srgb image");
    };
    assert!(!initial_usage.contains(ImageUsageFlags::STORAGE));
    assert_eq!(
        created_image_format(&mock, initial_srgb_img),
        Some(PixelFormat::Rgba8UnormSrgb)
    );

    let late_uav = placed_tex(
        &module,
        dev,
        va_late,
        &tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    assert!(ensure_resource_backing_gpu(&module.inner, late_uav.handle).is_ok());
    let Some((upgraded_img, upgraded_usage)) = image_info(&module, late_srgb.handle) else {
        panic!("missing upgraded srgb/uav image");
    };
    assert_ne!(upgraded_img, initial_srgb_img);
    assert_eq!(
        image_info(&module, late_uav.handle),
        Some((upgraded_img, upgraded_usage))
    );
    assert!(upgraded_usage.contains(ImageUsageFlags::STORAGE));
    assert_eq!(
        created_image_format(&mock, upgraded_img),
        Some(PixelFormat::Rgba8Unorm)
    );

    release_objs(&module, &[late_uav, late_srgb, unorm_uav, srgb_srv, dev]);
}

#[test]
fn upgrade_copies_all_layers_and_mips_for_2d_array_texture() {
    let (module, mock, dev) = setup_module(false, false);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, None);

    let va_arr = 0x0000_0B00_0000_0000u64;
    let arr_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 32,
        height: 16,
        depth_or_array_size: 3,
        mip_levels: 2,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        flags: 0,
        ..D3D12ResourceDesc::default()
    };
    let arr_dst = placed_tex(&module, dev, va_arr, &arr_desc);
    let arr_src = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &arr_desc);
    copy_resource_cmd(&module, queue, cmd, arr_dst, arr_src);
    let Some((arr_old, _)) = image_info(&module, arr_dst.handle) else {
        panic!("missing old 2d array image");
    };
    if let Ok(mut guard) = mock.lock() {
        guard.submitted_ops.clear();
    }
    let arr_rtv_desc = D3D12ResourceDesc {
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..arr_desc
    };
    let arr_rtv = placed_tex(&module, dev, va_arr, &arr_rtv_desc);
    assert!(ensure_resource_backing_gpu(&module.inner, arr_rtv.handle).is_ok());
    let Some((arr_new, _)) = image_info(&module, arr_dst.handle) else {
        panic!("missing upgraded 2d array image");
    };
    let arr_copies = recorded_image_copies(&mock);
    let arr_got: Vec<_> = arr_copies
        .iter()
        .map(|c| {
            assert_eq!((c.src, c.dst), (arr_old, arr_new));
            assert_eq!(c.src_layer, c.dst_layer);
            assert_eq!(c.src_mip, c.dst_mip);
            (c.src_layer, c.src_mip, c.extent)
        })
        .collect();
    assert_eq!(
        arr_got,
        vec![
            (0, 0, [32, 16, 1]),
            (0, 1, [16, 8, 1]),
            (1, 0, [32, 16, 1]),
            (1, 1, [16, 8, 1]),
            (2, 0, [32, 16, 1]),
            (2, 1, [16, 8, 1]),
        ]
    );
    release_objs(
        &module,
        &[arr_rtv, arr_src, arr_dst, cmd, alloc, queue, dev],
    );
}

#[test]
fn upgrade_copies_all_mips_for_3d_texture() {
    let (module, mock, dev) = setup_module(false, false);
    let (queue3d, alloc3d, cmd3d) = create_queue_alloc_cmd(&module, dev, None);
    let va_3d = 0x0000_0B10_0000_0000u64;
    let tex3d_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        width: 16,
        height: 8,
        depth_or_array_size: 4,
        mip_levels: 3,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        flags: 0,
        ..D3D12ResourceDesc::default()
    };
    let dst_3d = placed_tex(&module, dev, va_3d, &tex3d_desc);
    let src_3d = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &tex3d_desc);
    copy_resource_cmd(&module, queue3d, cmd3d, dst_3d, src_3d);
    let Some((old_3d, _)) = image_info(&module, dst_3d.handle) else {
        panic!("missing old 3d image");
    };
    if let Ok(mut guard) = mock.lock() {
        guard.submitted_ops.clear();
    }
    let uav_3d_desc = D3D12ResourceDesc {
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..tex3d_desc
    };
    let uav_3d = placed_tex(&module, dev, va_3d, &uav_3d_desc);
    assert!(ensure_resource_backing_gpu(&module.inner, uav_3d.handle).is_ok());
    let Some((new_3d, _)) = image_info(&module, dst_3d.handle) else {
        panic!("missing upgraded 3d image");
    };
    let copies_3d = recorded_image_copies(&mock);
    let got_3d: Vec<_> = copies_3d
        .iter()
        .map(|c| {
            assert_eq!((c.src, c.dst), (old_3d, new_3d));
            assert_eq!((c.src_layer, c.dst_layer), (0, 0));
            assert_eq!(c.src_mip, c.dst_mip);
            (c.src_mip, c.extent)
        })
        .collect();
    assert_eq!(
        got_3d,
        vec![(0, [16, 8, 4]), (1, [8, 4, 2]), (2, [4, 2, 1])]
    );
    release_objs(
        &module,
        &[uav_3d, src_3d, dst_3d, cmd3d, alloc3d, queue3d, dev],
    );
}

#[test]
fn commit_upgrade_retries_on_gpu_written_race_and_handles_missing_old_holders() {
    let (module, mock, dev) = setup_module(false, false);
    let va = 0x0000_0C00_0000_0000u64;
    let base_desc = tex2d_desc(64, 64, 28, 0);
    let rtv_desc = tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let srv_res = placed_tex(&module, dev, va, &base_desc);
    assert!(ensure_resource_backing_gpu(&module.inner, srv_res.handle).is_ok());
    let Some((old_img, old_usage)) = image_info(&module, srv_res.handle) else {
        panic!("missing initial image");
    };

    let rtv_res = placed_tex(&module, dev, va, &rtv_desc);
    let req_usage = old_usage | ImageUsageFlags::COLOR_ATTACHMENT;
    let candidate_a = synthetic_image_handle(9001);
    let candidate_b = synthetic_image_handle(9002);
    let candidate_c = synthetic_image_handle(9003);
    {
        let Ok(mut tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        if let Some(d) = tables.devices.get_mut(&dev.handle) {
            d.image_sync.entry(old_img).or_default().gpu_written = true;
        }
        let race_outcome = commit_image_upgrade(
            &mut tables,
            ImageUpgradeCommit {
                resource_handle: rtv_res.handle,
                device_handle: dev.handle,
                old_image: old_img,
                required_usage: req_usage,
                copied_gpu_contents: false,
            },
            BackingCreateOutcome::Created((candidate_a, req_usage)),
        );
        assert_eq!(
            race_outcome,
            ImageCommitOutcome::Retry {
                discard: candidate_a,
            }
        );

        let missing_old = synthetic_image_handle(8888);
        let incompat_outcome = commit_image_upgrade(
            &mut tables,
            ImageUpgradeCommit {
                resource_handle: rtv_res.handle,
                device_handle: dev.handle,
                old_image: missing_old,
                required_usage: req_usage,
                copied_gpu_contents: true,
            },
            BackingCreateOutcome::Created((candidate_b, req_usage)),
        );
        assert_eq!(
            incompat_outcome,
            ImageCommitOutcome::Retry {
                discard: candidate_b,
            }
        );
    }

    assert_eq!(
        image_info(&module, srv_res.handle),
        Some((old_img, old_usage))
    );
    assert_eq!(image_info(&module, rtv_res.handle), None);

    let solo_rtv = placed_tex(&module, dev, 0x0000_0C10_0000_0000, &rtv_desc);
    {
        let Ok(mut tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let direct_outcome = commit_image_upgrade(
            &mut tables,
            ImageUpgradeCommit {
                resource_handle: solo_rtv.handle,
                device_handle: dev.handle,
                old_image: synthetic_image_handle(7777),
                required_usage: req_usage,
                copied_gpu_contents: true,
            },
            BackingCreateOutcome::Created((candidate_c, req_usage)),
        );
        assert_eq!(direct_outcome, ImageCommitOutcome::Done { discard: None });
    }
    assert_eq!(
        image_info(&module, solo_rtv.handle),
        Some((candidate_c, req_usage))
    );
    assert_eq!(sync_state(&module, dev.handle, candidate_c), (true, false));
    assert_eq!(mock.lock().map_or(0, |g| g.created_images), 1);

    release_objs(&module, &[solo_rtv, rtv_res, srv_res, dev]);
}
