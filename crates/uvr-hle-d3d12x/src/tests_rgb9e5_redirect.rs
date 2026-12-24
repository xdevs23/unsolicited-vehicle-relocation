// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{ImageHandle, ImageUsageFlags, PixelFormat, RecordedGpuOp, SAMPLED_IMAGE_SET};
use uvr_runtime_core::ComDispatcher;

use super::{
    R9G9B9E5, R32_UINT, UAV, bindless_scene, create_typed_srv, formats_and_swizzles,
    latest_heap_slot,
};
use crate::abi::D3D12HeapProperties;
use crate::error::HRESULT_S_OK;
use crate::fast_views::FastTableViews;
use crate::image_binding_resolve::{ImageWriteOverlay, resolve_redirected_image_with_overlay};
use crate::state::{
    DeviceState, ImageSyncState, ObjectMeta, ObjectTables, ResourceBackingFlags, ResourceState,
};
use crate::tests::render_present_tests::ok_slot;
use crate::tests_resource_heap_sync::{HEAP_SAMPLED_MARKER, TABLE_LOAD_ONLY_MARKER, new_guest_buf};
use crate::tests_uma_image_sync_state::{create_placed_tex, placed_tex_desc};

const LINEAR: u32 = 1;
const TEX_LEN: usize = 64 * 32 * 4;

fn uploaded_images(ops: &[RecordedGpuOp]) -> Vec<ImageHandle> {
    ops.iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyBufferToImage(copy) => Some(copy.image),
            _ => None,
        })
        .collect()
}

fn map_write_unmap(
    s: &crate::tests_depth_alias_fixture::AliasScene,
    res: uvr_runtime_core::CreatedComObject,
    mem: &uvr_guest_mem::GuestBuffer,
    fill: u8,
) {
    ok_slot(&s.module, res, 8, &[0, 0, 0]);
    assert!(mem.write_at(0, &vec![fill; TEX_LEN]));
    ok_slot(&s.module, res, 9, &[0, 0]);
}

#[test]
fn unwritten_r32_sibling_does_not_hide_rgb9e5_cpu_writes_or_break_dirty_tracking() {
    let s = bindless_scene();
    let mem = new_guest_buf(TEX_LEN);
    let packed_desc = placed_tex_desc(64, 32, R9G9B9E5, LINEAR, 0);
    let words_desc = placed_tex_desc(64, 32, R32_UINT, LINEAR, UAV);
    let packed = create_placed_tex(&s.module, s.dev, mem.addr(), &packed_desc);
    let words = create_placed_tex(&s.module, s.dev, mem.addr(), &words_desc);
    create_typed_srv(&s, packed, R9G9B9E5, s.uav_cpu + 32);

    map_write_unmap(&s, packed, &mem, 0x11);
    s.record_storage_dispatch();
    let ops1 = s.submit_live();
    let packed_img = s.image_with_format(PixelFormat::Rgb9E5Ufloat);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(packed_img));
    assert!(uploaded_images(&ops1).contains(&packed_img));

    map_write_unmap(&s, packed, &mem, 0x22);
    s.record_storage_dispatch();
    let ops2 = s.submit_live();
    assert!(uploaded_images(&ops2).contains(&packed_img));
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(packed_img));

    s.module.release_com(words.iface_id, words.handle);
    map_write_unmap(&s, packed, &mem, 0x33);
    s.record_storage_dispatch();
    let ops3 = s.submit_live();
    assert!(uploaded_images(&ops3).contains(&packed_img));
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(packed_img));
    s.release(&[packed]);
}

#[test]
fn rgb9e5_redirects_to_gpu_written_r32_and_switches_back_on_copy_or_cpu_write() {
    let mut s = bindless_scene();
    let sampling_pso = s.add_compute_pso(crate::tests_resource_heap_sync::HEAP_SAMPLED_MARKER);
    let mem = new_guest_buf(TEX_LEN);
    let src_mem = new_guest_buf(TEX_LEN);
    assert!(src_mem.write_at(0, &vec![0x77; TEX_LEN]));
    let packed_desc = placed_tex_desc(64, 32, R9G9B9E5, LINEAR, 0);
    let words_desc = placed_tex_desc(64, 32, R32_UINT, LINEAR, UAV);
    let packed = create_placed_tex(&s.module, s.dev, mem.addr(), &packed_desc);
    let words = create_placed_tex(&s.module, s.dev, mem.addr(), &words_desc);
    let copy_src = create_placed_tex(&s.module, s.dev, src_mem.addr(), &packed_desc);
    s.create_uav(words, R32_UINT);
    create_typed_srv(&s, packed, R9G9B9E5, s.uav_cpu + 32);

    s.record_storage_dispatch();
    assert_ne!(s.submit_live(), []);
    let packed_img = s.image_with_format(PixelFormat::Rgb9E5Ufloat);
    let words_img = s.image_with_format(PixelFormat::R32Uint);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(words_img));

    map_write_unmap(&s, packed, &mem, 0x44);
    s.record_uav_heap_dispatch_with(sampling_pso);
    let ops_cpu = s.submit_live();
    assert!(
        uploaded_images(&ops_cpu).contains(&packed_img),
        "CPU write to redirected Rgb9E5 must stay tracked and upload"
    );
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(packed_img));

    s.record_storage_dispatch();
    assert_ne!(s.submit_live(), []);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(words_img));

    s.record_copy_resource(packed, copy_src);
    s.record_uav_heap_dispatch_with(sampling_pso);
    assert_ne!(s.submit_live(), []);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(packed_img));
    s.release(&[copy_src, words, packed]);
}

fn test_img(raw: u64) -> ImageHandle {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("non-zero test handle");
    };
    ImageHandle::new(nz)
}

fn placed_resource_state(
    dev_handle: u64,
    format: u32,
    gpu_va: u64,
    gpu_image: ImageHandle,
) -> ResourceState {
    ResourceState {
        meta: ObjectMeta::default(),
        device_handle: dev_handle,
        desc: placed_tex_desc(64, 32, format, LINEAR, UAV),
        heap_props: D3D12HeapProperties::default(),
        heap_flags: 0,
        byte_size: u64::try_from(TEX_LEN).unwrap_or(0),
        gpu_va,
        is_placed: true,
        is_uma_backed: true,
        gpu_device: None,
        gpu_buffer: None,
        gpu_image: Some(gpu_image),
        gpu_image_usage: ImageUsageFlags::SAMPLED | ImageUsageFlags::STORAGE,
        backing_flags: ResourceBackingFlags::default(),
        cpu_backing: None,
        map_count: 0,
        host_alloc: None,
    }
}

#[test]
fn newest_r32_sibling_writer_wins_over_older_r32_siblings() {
    let dev_h = 1u64;
    let va = 0x2000_0000u64;
    let (packed_h, first_r32_h, second_r32_h) = (10u64, 11u64, 12u64);
    let (packed_img, img_first, img_second) = (test_img(1), test_img(2), test_img(3));
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let mut dev = DeviceState::new(None, None);
    dev.resources_by_gpu_va
        .extend([(va, vec![packed_h, first_r32_h, second_r32_h])]);
    tables.devices.extend([(dev_h, dev)]);
    tables.resources.extend([
        (
            packed_h,
            placed_resource_state(dev_h, R9G9B9E5, va, packed_img),
        ),
        (
            first_r32_h,
            placed_resource_state(dev_h, R32_UINT, va, img_first),
        ),
        (
            second_r32_h,
            placed_resource_state(dev_h, R32_UINT, va, img_second),
        ),
    ]);

    let resolved = |t: &ObjectTables, ov: Option<&ImageWriteOverlay>| {
        resolve_redirected_image_with_overlay(t, packed_h, false, None, ov).map(|(img, _)| img)
    };
    assert_eq!(resolved(&tables, None), None);

    let set_write = |t: &mut ObjectTables, img: ImageHandle, gpu: bool, seq: u64| {
        if let Some(d) = t.devices.get_mut(&dev_h) {
            while d.image_tracking.next_write_seq() < seq {
                assert!(d.image_tracking.alloc_write_seq() > 0);
            }
            d.image_sync.extend([(
                img,
                ImageSyncState {
                    last_write_seq: seq,
                    last_gpu_write_seq: if gpu { seq } else { 0 },
                    gpu_written: gpu,
                    ..ImageSyncState::default()
                },
            )]);
        }
    };
    set_write(&mut tables, img_first, true, 5);
    assert_eq!(resolved(&tables, None), Some(img_first));

    set_write(&mut tables, img_second, true, 8);
    assert_eq!(resolved(&tables, None), Some(img_second));

    set_write(&mut tables, packed_img, false, 9);
    assert_eq!(resolved(&tables, None), None);

    set_write(&mut tables, img_first, true, 12);
    assert_eq!(resolved(&tables, None), Some(img_first));

    let mut overlay = ImageWriteOverlay::from_device(&tables, dev_h);
    overlay.record_gpu_write(img_second);
    assert_eq!(resolved(&tables, Some(&overlay)), Some(img_second));

    overlay.record_cpu_upload(packed_img);
    assert_eq!(resolved(&tables, Some(&overlay)), None);
}

#[test]
fn failed_r32_submit_re_dirties_heap_slot_so_next_sampling_binds_rgb9e5() {
    let mut s = bindless_scene();
    let sampling_pso = s.add_compute_pso(HEAP_SAMPLED_MARKER);
    let mem = new_guest_buf(TEX_LEN);
    let packed_desc = placed_tex_desc(64, 32, R9G9B9E5, LINEAR, 0);
    let words_desc = placed_tex_desc(64, 32, R32_UINT, LINEAR, UAV);
    let packed = create_placed_tex(&s.module, s.dev, mem.addr(), &packed_desc);
    let words = create_placed_tex(&s.module, s.dev, mem.addr(), &words_desc);
    s.create_uav(words, R32_UINT);
    create_typed_srv(&s, packed, R9G9B9E5, s.uav_cpu + 32);

    map_write_unmap(&s, packed, &mem, 0x15);
    s.record_uav_heap_dispatch_with(sampling_pso);
    assert_ne!(s.submit_live(), []);
    let packed_img = s.image_with_format(PixelFormat::Rgb9E5Ufloat);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(packed_img));

    s.record_storage_dispatch();
    s.mock.set_fail_next_submit(true);
    assert_ne!(s.submit_status_with_live(true), HRESULT_S_OK);
    drop(s.mock.take_submitted_ops());

    s.record_uav_heap_dispatch_with(sampling_pso);
    assert_ne!(s.submit_live(), []);
    assert_eq!(
        latest_heap_slot(&s, 1).sampled_image(),
        Some(packed_img),
        "rolled-back R32 submit must not leave resource heap slot stuck on R32"
    );
    s.release(&[words, packed]);
}

#[test]
fn same_submit_bindless_r32_write_then_copy_to_rgb9e5_keeps_rgb9e5_on_next_submit() {
    let mut s = bindless_scene();
    let sampling_pso = s.add_compute_pso(HEAP_SAMPLED_MARKER);
    let mem = new_guest_buf(TEX_LEN);
    let src_mem = new_guest_buf(TEX_LEN);
    assert!(src_mem.write_at(0, &vec![0x66; TEX_LEN]));
    let packed_desc = placed_tex_desc(64, 32, R9G9B9E5, LINEAR, 0);
    let words_desc = placed_tex_desc(64, 32, R32_UINT, LINEAR, UAV);
    let packed = create_placed_tex(&s.module, s.dev, mem.addr(), &packed_desc);
    let words = create_placed_tex(&s.module, s.dev, mem.addr(), &words_desc);
    let copy_src = create_placed_tex(&s.module, s.dev, src_mem.addr(), &packed_desc);
    s.create_uav(words, R32_UINT);
    create_typed_srv(&s, packed, R9G9B9E5, s.uav_cpu + 32);

    s.record_storage_dispatch();
    s.record_copy_resource(packed, copy_src);
    s.record_uav_heap_dispatch_with(sampling_pso);
    let ops = s.submit_live();
    let packed_img = ops
        .iter()
        .find_map(|op| match op {
            RecordedGpuOp::CopyImage(copy) => Some(copy.dst),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected CopyImage into RGB9E5 destination"));
    let words_img = s.image_with_format(PixelFormat::R32Uint);
    assert_ne!(packed_img, words_img);
    assert_eq!(latest_heap_slot(&s, 1).sampled_image(), Some(packed_img));

    s.record_uav_heap_dispatch_with(sampling_pso);
    assert_ne!(s.submit_live(), []);
    assert_eq!(
        latest_heap_slot(&s, 1).sampled_image(),
        Some(packed_img),
        "CopyResource after bindless R32 write must stamp RGB9E5 newer for subsequent submits"
    );
    s.release(&[copy_src, words, packed]);
}

#[test]
fn same_submit_bindless_r32_write_then_table_bound_rgb9e5_srv_binds_r32() {
    let mut s = bindless_scene();
    let table_srv_pso = s.add_compute_pso(TABLE_LOAD_ONLY_MARKER);
    let mem = new_guest_buf(TEX_LEN);
    let packed_desc = placed_tex_desc(64, 32, R9G9B9E5, LINEAR, 0);
    let words_desc = placed_tex_desc(64, 32, R32_UINT, LINEAR, UAV);
    let packed = create_placed_tex(&s.module, s.dev, mem.addr(), &packed_desc);
    let words = create_placed_tex(&s.module, s.dev, mem.addr(), &words_desc);
    s.create_uav(words, R32_UINT);
    create_typed_srv(&s, packed, R9G9B9E5, s.srv_cpu);

    s.record_storage_dispatch();
    s.record_sampling_dispatch_with(table_srv_pso);
    let ops = s.submit_live();
    let words_img = s.image_with_format(PixelFormat::R32Uint);
    let sampled: Vec<(ImageHandle, PixelFormat)> = formats_and_swizzles(&ops)
        .into_iter()
        .filter(|bound| bound.0 == SAMPLED_IMAGE_SET)
        .map(|bound| (bound.1, bound.2))
        .collect();
    assert_eq!(
        sampled,
        [(words_img, PixelFormat::Rgb9E5Ufloat)],
        "table-bound RGB9E5 SRV after same-submit bindless R32 write must bind R32"
    );
    s.release(&[words, packed]);
}
