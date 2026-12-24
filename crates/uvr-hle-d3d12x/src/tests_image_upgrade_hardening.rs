// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    GfxError, ImageCopyOp, ImageHandle, ImageUsageFlags, PixelFormat, RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12Range, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::D3D12XError;
use crate::resource_image::{BackingCreateOutcome, ImageCommitOutcome};
use crate::resource_image_upgrade::{ImageUpgradeCommit, commit_image_upgrade};
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::MockGpuHandle;
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_image_aliasing_and_upgrade::{
    make_guest_buf, mip_tex_desc, placed_tex, release_objs, setup_module,
};
use crate::tests_root_uma_and_upgrade::{create_queue_alloc_cmd, execute_cmd};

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

fn recorded_image_copies(mock: &MockGpuHandle) -> Vec<ImageCopyOp> {
    mock.snapshot()
        .submitted_ops
        .into_iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyImage(copy) => Some(copy),
            _ => None,
        })
        .collect()
}

fn created_image_format(mock: &MockGpuHandle, handle: ImageHandle) -> Option<PixelFormat> {
    mock.snapshot()
        .created_image_formats
        .into_iter()
        .find_map(|(img, fmt)| (img == handle).then_some(fmt))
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
    let base_desc = D3D12ResourceDesc {
        layout: 1,
        ..mip_tex_desc(32, 32, 2, 0)
    };
    let dst = placed_tex(&module, dev, uma_backing.addr(), &base_desc);
    let src = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &base_desc);
    copy_resource_cmd(&module, queue, cmd, dst, src);

    let copies_before = recorded_image_copies(&mock);
    assert_eq!(copies_before.len(), 2);
    let old_img = copies_before[0].dst;

    ok_slot(&module, dst, 8, &[0, 0, 0]);
    let range = D3D12Range { begin: 0, end: 64 };
    ok_slot(&module, dst, 9, &[0, ptr_u64(&raw const range)]);
    mock.clear_submitted_ops();

    let rtv_desc = D3D12ResourceDesc {
        layout: 1,
        ..mip_tex_desc(32, 32, 2, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
    };
    let rtv_sibling = placed_tex(&module, dev, uma_backing.addr(), &rtv_desc);
    assert!(ensure_resource_backing_gpu(&module.inner, rtv_sibling.handle).is_ok());

    let Some(&(new_img, _)) = mock.snapshot().created_image_usages.last() else {
        panic!("missing upgraded image");
    };
    assert_ne!(new_img, old_img);
    let copies = recorded_image_copies(&mock);
    assert_eq!(copies.len(), 2);
    assert_eq!((copies[0].src, copies[0].dst), (old_img, new_img));
    assert_eq!((copies[1].src, copies[1].dst), (old_img, new_img));

    mock.clear_submitted_ops();
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let src_p = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    let live_ctx = ComInvokeContext {
        has_host_allocator: true,
        ..ComInvokeContext::default()
    };
    ok_slot(&module, cmd, 10, &[ptr_u64(&raw const alloc_p), 0]);
    ok_slot(
        &module,
        cmd,
        17,
        &[ptr_u64(&raw const src_p), ptr_u64(&raw const dst_p)],
    );
    ok_slot(&module, cmd, 9, &[]);
    assert!(matches!(
        module.invoke_com_with_context(
            queue.iface_id,
            queue.handle,
            10,
            &[1, ptr_u64(lists.as_ptr())],
            live_ctx,
        ),
        ComInvokeOutcome::Completed(out) if out.return_value == 0
    ));
    assert!(mock.snapshot().submitted_ops.iter().any(|op| {
        matches!(op, RecordedGpuOp::CopyBufferToImage(copy) if copy.image == new_img)
    }));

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

    let copies_before = recorded_image_copies(&mock);
    assert_eq!(copies_before.len(), 2);
    mock.clear_submitted_ops();
    mock.set_fail_next_submit(true);

    let rtv_desc = mip_tex_desc(64, 64, 2, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rtv_sibling = placed_tex(&module, dev, va, &rtv_desc);
    let result = ensure_resource_backing_gpu(&module.inner, rtv_sibling.handle);
    assert!(matches!(
        result,
        Err(D3D12XError::Graphics(GfxError::DeviceUnavailable))
    ));

    let snap = mock.snapshot();
    assert_eq!(snap.created_images, 3);
    assert_eq!(snap.destroyed_images, 1);

    module.release_com(rtv_sibling.iface_id, rtv_sibling.handle);
    assert_eq!(mock.snapshot().destroyed_images, 1);
    module.release_com(dst.iface_id, dst.handle);
    assert_eq!(mock.snapshot().destroyed_images, 2);
    release_objs(&module, &[src, cmd, alloc, queue, dev]);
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

    let snap = mock.snapshot();
    assert_eq!(snap.created_image_usages.len(), 1);
    let (pre_img, pre_usage) = snap.created_image_usages[0];
    assert!(pre_usage.contains(ImageUsageFlags::STORAGE));
    assert_eq!(
        created_image_format(&mock, pre_img),
        Some(PixelFormat::Rgba8Unorm)
    );

    let va_late = 0x0000_0A10_0000_0000u64;
    let late_srgb = placed_tex(&module, dev, va_late, &tex2d_desc(64, 64, 29, 0));
    assert!(ensure_resource_backing_gpu(&module.inner, late_srgb.handle).is_ok());
    let snap = mock.snapshot();
    assert_eq!(snap.created_image_usages.len(), 2);
    let (initial_srgb_img, initial_usage) = snap.created_image_usages[1];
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
    let snap = mock.snapshot();
    assert_eq!(snap.created_image_usages.len(), 3);
    let (upgraded_img, upgraded_usage) = snap.created_image_usages[2];
    assert_ne!(upgraded_img, initial_srgb_img);
    assert!(upgraded_usage.contains(ImageUsageFlags::STORAGE));
    assert_eq!(
        created_image_format(&mock, upgraded_img),
        Some(PixelFormat::Rgba8Unorm)
    );
    assert_eq!(snap.destroyed_images, 1);

    module.release_com(late_srgb.iface_id, late_srgb.handle);
    assert_eq!(mock.snapshot().destroyed_images, 1);
    module.release_com(late_uav.iface_id, late_uav.handle);
    assert_eq!(mock.snapshot().destroyed_images, 2);
    release_objs(&module, &[unorm_uav, srgb_srv, dev]);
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
    let arr_old = recorded_image_copies(&mock)[0].dst;
    mock.clear_submitted_ops();

    let arr_rtv_desc = D3D12ResourceDesc {
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..arr_desc
    };
    let arr_rtv = placed_tex(&module, dev, va_arr, &arr_rtv_desc);
    assert!(ensure_resource_backing_gpu(&module.inner, arr_rtv.handle).is_ok());
    let Some(&(arr_new, _)) = mock.snapshot().created_image_usages.last() else {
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
    let old_3d = recorded_image_copies(&mock)[0].dst;
    mock.clear_submitted_ops();

    let uav_3d_desc = D3D12ResourceDesc {
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..tex3d_desc
    };
    let uav_3d = placed_tex(&module, dev, va_3d, &uav_3d_desc);
    assert!(ensure_resource_backing_gpu(&module.inner, uav_3d.handle).is_ok());
    let Some(&(new_3d, _)) = mock.snapshot().created_image_usages.last() else {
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

fn create_dt_placed(
    dt: &mut DirectTables,
    dev: CreatedComObject,
    va: u64,
    desc: &D3D12ResourceDesc,
) -> CreatedComObject {
    let mut out = 0u64;
    dt.create_com_obj(
        dev,
        133,
        &[va, ptr_u64(desc), 0, 0, 0, ptr_u64(&raw mut out)],
    )
}

#[test]
fn commit_upgrade_retries_on_gpu_written_race_and_handles_missing_old_holders() {
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None);
    let va = 0x0000_0C00_0000_0000u64;
    let base_desc = tex2d_desc(64, 64, 28, 0);
    let rtv_desc = tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let srv_res = create_dt_placed(&mut dt, dev, va, &base_desc);
    let old_img = synthetic_image_handle(1001);
    let old_usage = ImageUsageFlags::SAMPLED | ImageUsageFlags::TRANSFER_DST;
    if let Some(res) = dt.tables.resources.get_mut(&srv_res.handle) {
        res.gpu_image = Some(old_img);
        res.gpu_image_usage = old_usage;
    }
    if let Some(d) = dt.tables.devices.get_mut(&dev.handle) {
        d.image_refcounts.extend([(old_img, 1)]);
        d.image_sync.entry(old_img).or_default().gpu_written = true;
    }

    let rtv_res = create_dt_placed(&mut dt, dev, va, &rtv_desc);
    let req_usage = old_usage | ImageUsageFlags::COLOR_ATTACHMENT;
    let (candidate_a, candidate_b, candidate_c) = (
        synthetic_image_handle(9001),
        synthetic_image_handle(9002),
        synthetic_image_handle(9003),
    );
    let race = ImageUpgradeCommit {
        resource_handle: rtv_res.handle,
        device_handle: dev.handle,
        old_image: old_img,
        old_content_version: 0,
        old_stencil_version: 0,
        required_usage: req_usage,
        copied_gpu_contents: false,
    };
    assert_eq!(
        commit_image_upgrade(
            &mut dt.tables,
            race,
            BackingCreateOutcome::Created((candidate_a, req_usage)),
        ),
        ImageCommitOutcome::Retry {
            discard: candidate_a,
        }
    );
    let incompat = ImageUpgradeCommit {
        old_image: synthetic_image_handle(8888),
        copied_gpu_contents: true,
        ..race
    };
    assert_eq!(
        commit_image_upgrade(
            &mut dt.tables,
            incompat,
            BackingCreateOutcome::Created((candidate_b, req_usage)),
        ),
        ImageCommitOutcome::Retry {
            discard: candidate_b,
        }
    );
    let res_img = |tables: &crate::state::ObjectTables, h: u64| {
        tables
            .resources
            .get(&h)
            .and_then(|r| r.gpu_image.map(|i| (i, r.gpu_image_usage)))
    };
    assert_eq!(
        res_img(&dt.tables, srv_res.handle),
        Some((old_img, old_usage))
    );
    assert_eq!(res_img(&dt.tables, rtv_res.handle), None);

    let solo_rtv = create_dt_placed(&mut dt, dev, 0x0000_0C10_0000_0000, &rtv_desc);
    let direct = ImageUpgradeCommit {
        resource_handle: solo_rtv.handle,
        old_image: synthetic_image_handle(7777),
        ..incompat
    };
    assert_eq!(
        commit_image_upgrade(
            &mut dt.tables,
            direct,
            BackingCreateOutcome::Created((candidate_c, req_usage)),
        ),
        ImageCommitOutcome::Done { discard: None }
    );
    assert_eq!(
        res_img(&dt.tables, solo_rtv.handle),
        Some((candidate_c, req_usage))
    );
    let sync = dt
        .tables
        .devices
        .get(&dev.handle)
        .and_then(|d| d.image_sync.get(&candidate_c))
        .map(|s| (s.gpu_written, s.cpu_image_dirty));
    assert_eq!(sync, Some((true, false)));
}
