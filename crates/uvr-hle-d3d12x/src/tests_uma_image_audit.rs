// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use uvr_gfx_core::{ImageHandle, RecordedGpuOp};
use uvr_runtime_core::ComDispatcher;

use super::{RGBA8, TEXTURE_BYTES, candidate, filled, image, pack_or_panic};
use crate::abi::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12Range};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::ok_slot;
use crate::tests_resource_heap_sync::{
    HEAP_SAMPLED_MARKER, HEAP_STORAGE_MARKER, bind_heap_on_cmd, create_comp_pso,
    create_live_resource_heap, create_queue_alloc_cmd, new_guest_buf, setup_module,
    setup_module_with_backend, submit_list_live, write_tex_srv_live, write_tex_uav_live,
};
use crate::tests_uma_image_sync_state::{create_placed_tex, placed_tex_desc};
use crate::uma_image_stream::{BackgroundImageBudget, BackgroundImagePacer};
use crate::uma_image_sync::snapshot_uma_image_candidates;
use crate::uma_upload_pipeline::tests::CapsOverrideBackend;

const LINEAR: u32 = 1;
const SIDE_1MIB: u32 = 512;
const LEN_1MIB: usize = 4 * 512 * 512;

fn map_write_unmap(
    module: &crate::D3D12XModule,
    tex: uvr_runtime_core::CreatedComObject,
    mem: &uvr_guest_mem::GuestBuffer,
    fill: u8,
) {
    ok_slot(module, tex, 8, &[0, 0, 0]);
    assert!(mem.write_at(0, &vec![fill; LEN_1MIB]));
    let written = D3D12Range {
        begin: 0,
        end: u64::try_from(LEN_1MIB).unwrap_or(0),
    };
    ok_slot(module, tex, 9, &[0, ptr_u64(&raw const written)]);
}

#[test]
fn bindless_uav_textures_upload_before_storage_heap_dispatch_without_losing_cpu_contents() {
    let (module, mock, dev) = setup_module();
    let count = 24usize;
    let Ok(slot_count) = u32::try_from(count) else {
        panic!("slot count must fit u32");
    };
    let heap_mem = new_guest_buf(count * 32);
    let (heap, heap_cpu, _) = create_live_resource_heap(&module, dev, slot_count, &heap_mem);
    let mut textures = Vec::with_capacity(count);
    for idx in 0..count {
        let mem = new_guest_buf(LEN_1MIB);
        let desc = placed_tex_desc(
            u64::from(SIDE_1MIB),
            SIDE_1MIB,
            RGBA8,
            LINEAR,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let tex = create_placed_tex(&module, dev, mem.addr(), &desc);
        let slot = u64::try_from(idx).unwrap_or(0);
        write_tex_uav_live(&module, dev, tex, heap_cpu + slot * 32);
        let fill = u8::try_from(idx + 1).unwrap_or(1);
        map_write_unmap(&module, tex, &mem, fill);
        textures.push((mem, tex));
    }
    let pso = create_comp_pso(&module, dev, HEAP_STORAGE_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    let ops = mock.take_submitted_ops();
    let dispatch_idx = ops
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::Dispatch(_)))
        .unwrap_or_else(|| panic!("expected storage dispatch"));
    let uploaded_before_dispatch: HashSet<ImageHandle> = ops[..dispatch_idx]
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyBufferToImage(copy) => Some(copy.image),
            _ => None,
        })
        .collect();
    assert_eq!(
        uploaded_before_dispatch.len(),
        count,
        "all 24 dirty bindless UAV textures must upload before dispatch"
    );

    for (idx, (mem, tex)) in textures.iter().enumerate() {
        let fill = u8::try_from(idx + 101).unwrap_or(101);
        map_write_unmap(&module, *tex, mem, fill);
    }
    submit_list_live(&module, queue, cmd);
    let ops2 = mock.take_submitted_ops();
    let dispatch2 = ops2
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::Dispatch(_)))
        .unwrap_or_else(|| panic!("expected second storage dispatch"));
    let uploaded2: HashSet<ImageHandle> = ops2[..dispatch2]
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyBufferToImage(copy) => Some(copy.image),
            _ => None,
        })
        .collect();
    assert_eq!(uploaded2.len(), count);

    for (_, tex) in &textures {
        module.release_com(tex.iface_id, tex.handle);
    }
    for obj in [cmd, alloc, queue, pso, heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn continuously_updated_heap_textures_rotate_fairly_without_starvation() {
    let cap_4mib = 4 * 1024 * 1024;
    let mut submits = None;
    let (module, mock, dev) = setup_module_with_backend(|backend| {
        let (limited, _, rx) = CapsOverrideBackend::new(backend, cap_4mib);
        submits = Some(rx);
        Arc::new(limited)
    });
    let count = 8usize;
    let heap_mem = new_guest_buf(count * 32);
    let (heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);
    let mut textures = Vec::with_capacity(count);
    for idx in 0..count {
        let mem = new_guest_buf(LEN_1MIB);
        let desc = placed_tex_desc(u64::from(SIDE_1MIB), SIDE_1MIB, RGBA8, LINEAR, 0);
        let tex = create_placed_tex(&module, dev, mem.addr(), &desc);
        let slot = u64::try_from(idx).unwrap_or(0);
        write_tex_srv_live(&module, dev, tex, heap_cpu + slot * 32);
        textures.push((mem, tex));
    }
    let pso = create_comp_pso(&module, dev, HEAP_SAMPLED_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    let mut counts: HashMap<ImageHandle, usize> = HashMap::new();
    for submit_idx in 0..20u8 {
        for (idx, (mem, tex)) in textures.iter().enumerate() {
            let fill = submit_idx
                .wrapping_mul(11)
                .wrapping_add(u8::try_from(idx + 1).unwrap_or(1));
            map_write_unmap(&module, *tex, mem, fill);
        }
        submit_list_live(&module, queue, cmd);
        for op in mock.take_submitted_ops() {
            if let RecordedGpuOp::CopyBufferToImage(copy) = op {
                *counts.entry(copy.image).or_default() += 1;
            }
        }
    }
    assert_eq!(counts.len(), count, "zero textures may starve");
    for (&img, &uploads) in &counts {
        assert!(
            uploads >= 2,
            "image {img:?} was only uploaded {uploads} times across 20 submits"
        );
    }

    for (_, tex) in &textures {
        module.release_com(tex.iface_id, tex.handle);
    }
    for obj in [cmd, alloc, queue, pso, heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    drop(submits);
}

#[test]
fn cpu_backed_deferred_heap_textures_are_not_copied_before_admission() {
    let (_, gpu_dev) = crate::tests_raw_uma_heap_buffers::make_mock_device();
    let mut tables =
        crate::state::ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let dev_h = 1u64;
    let heap_h = 2u64;
    let mut dev_state = crate::state::DeviceState::new(Some(Arc::clone(&gpu_dev)), None);
    let mut heap = crate::tests_raw_uma_heap_buffers::make_resource_heap(dev_h, 16);
    let mut res_handles = Vec::new();
    let desc = placed_tex_desc(u64::from(SIDE_1MIB), SIDE_1MIB, RGBA8, LINEAR, 0);
    for idx in 1..=12u64 {
        let backing = new_guest_buf(LEN_1MIB);
        let fill = u8::try_from(idx).unwrap_or(1);
        assert!(backing.write_at(0, &vec![fill; LEN_1MIB]));
        let res_h = 100 + idx;
        let img = image(idx);
        tables.resources.extend([(
            res_h,
            crate::state::ResourceState {
                meta: crate::state::ObjectMeta::default(),
                device_handle: dev_h,
                desc,
                heap_props: crate::abi::D3D12HeapProperties::default(),
                heap_flags: 0,
                byte_size: u64::try_from(LEN_1MIB).unwrap_or(0),
                gpu_va: backing.addr(),
                is_placed: false,
                is_uma_backed: false,
                gpu_device: Some(Arc::clone(&gpu_dev)),
                gpu_buffer: None,
                gpu_image: Some(img),
                gpu_image_usage: uvr_gfx_core::ImageUsageFlags::SAMPLED,
                backing_flags: crate::state::ResourceBackingFlags::default(),
                cpu_backing: Some(backing),
                map_count: 0,
                host_alloc: None,
            },
        )]);
        dev_state.image_refcounts.extend([(img, 1)]);
        heap.pending_uma_image_resources.extend([res_h]);
        res_handles.push(res_h);
    }
    let digest = uvr_gfx_core::ContentDigest::from_bytes([7u8; 32]);
    let variant = uvr_gfx_core::DrawVariantKey::default();
    dev_state
        .resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_h, dev_state)]);
    tables.descriptor_heaps.extend([(heap_h, heap)]);
    let ops = [crate::tests_raw_uma_heap_buffers::make_dispatch_op(
        digest, variant, heap_h,
    )];
    let mut cache = DescriptorTableCache::new(&tables, dev_h);
    let budget_2mib = BackgroundImageBudget::new(2 * u64::try_from(LEN_1MIB).unwrap_or(0));
    let cands =
        snapshot_uma_image_candidates(&tables, dev_h, &ops, false, None, &mut cache, &budget_2mib)
            .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    assert_eq!(
        cands.len(),
        2,
        "snapshot must admit and copy only 2 textures within 2 MiB budget, not all 12"
    );
    assert!(budget_2mib.usage().has_deferred);
    assert_eq!(res_handles.len(), 12);
}

#[test]
fn streaming_heap_textures_never_upload_less_than_the_floor_while_more_wait() {
    let side = 1024u32;
    let len = 4 * 1024 * 1024usize;
    let desc = placed_tex_desc(u64::from(side), side, RGBA8, LINEAR, 0);
    let (module, mock, dev) = setup_module();
    let Ok(initial_bytes) = usize::try_from(BackgroundImagePacer::default().limit_bytes()) else {
        panic!("initial budget must fit usize");
    };
    let initial_batch = initial_bytes / len;
    let mut floor_pacer = BackgroundImagePacer::default();
    floor_pacer.note_submit(
        crate::uma_image_stream::BackgroundImageReport {
            usage: crate::uma_image_stream::BackgroundImageUsage {
                admitted_bytes: 1,
                has_deferred: true,
            },
            elapsed: std::time::Duration::from_secs(60),
        },
        u64::MAX,
    );
    let Ok(min_bytes) = usize::try_from(floor_pacer.limit_bytes()) else {
        panic!("floor must fit usize");
    };
    let floor_batch = (min_bytes / len).max(1);
    let count = 2 * initial_batch + 1;
    let Ok(slot_count) = u32::try_from(count) else {
        panic!("slot count must fit u32");
    };
    let heap_mem = new_guest_buf(count * 32);
    let (live_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, slot_count, &heap_mem);
    let mut textures = Vec::with_capacity(count);
    for idx in 0..count {
        let mem = new_guest_buf(len);
        let fill = u8::try_from(idx + 1).unwrap_or(1);
        assert!(mem.write_at(0, &vec![fill; len]));
        let tex = create_placed_tex(&module, dev, mem.addr(), &desc);
        write_tex_srv_live(
            &module,
            dev,
            tex,
            heap_cpu + u64::try_from(idx).unwrap_or(0) * 32,
        );
        textures.push((mem, tex));
    }
    let pso = create_comp_pso(&module, dev, HEAP_SAMPLED_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, live_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    let mut per_submit = Vec::new();
    let mut uploaded: HashMap<ImageHandle, usize> = HashMap::new();
    while uploaded.len() < count {
        submit_list_live(&module, queue, cmd);
        let mut batch = 0usize;
        for op in mock.take_submitted_ops() {
            if let RecordedGpuOp::CopyBufferToImage(copy) = op {
                *uploaded.entry(copy.image).or_default() += 1;
                batch += 1;
            }
        }
        assert!(batch > 0);
        per_submit.push(batch);
    }
    assert!(uploaded.values().all(|&c| c == 1));
    let Some((_, waiting)) = per_submit.split_last() else {
        panic!("textures must upload");
    };
    assert_eq!(per_submit[0], initial_batch);
    assert!(
        waiting.iter().all(|&batch| batch >= floor_batch),
        "every submit must spend at least the floor while textures wait: {per_submit:?}"
    );
    for (_, tex) in &textures {
        module.release_com(tex.iface_id, tex.handle);
    }
    for obj in [cmd, alloc, queue, pso, live_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn oversized_oldest_heap_texture_behind_directly_bound_images_is_always_admitted() {
    for run in 0..64u8 {
        let mut cands = Vec::new();
        for id in 1..=8u64 {
            cands.push(candidate(
                id,
                false,
                filled(run.wrapping_add(u8::try_from(id).unwrap_or(0))),
            ));
        }
        let mut oversized = candidate(100, true, filled(0xA5));
        oversized.desc = placed_tex_desc(256, 256, RGBA8, LINEAR, 0);
        oversized.byte_size = 256 * 256 * 4;
        oversized.source =
            crate::uma_image_sync::ImageSourceInput::PreRead(vec![0xA5; 256 * 256 * 4]);
        cands.push(oversized);
        for id in 101..=116u64 {
            cands.push(candidate(id, true, filled(0x33)));
        }
        let (packed, _) = pack_or_panic(TEXTURE_BYTES, &cands, None);
        let committed: HashSet<ImageHandle> =
            packed.digest_commits.iter().map(|c| c.image).collect();
        assert!(
            committed.contains(&image(100)),
            "oversized oldest heap texture was refused on run {run}"
        );
        assert!(
            !committed.contains(&image(101)),
            "subsequent heap texture must defer once oversized oldest spent the budget"
        );
    }
}

#[test]
fn unmapped_heap_textures_ahead_of_readable_ones_do_not_consume_admission_budget() {
    let unmapped_count = 64usize;
    let readable_count = 4usize;
    let total = unmapped_count + readable_count;
    let desc = placed_tex_desc(u64::from(SIDE_1MIB), SIDE_1MIB, RGBA8, LINEAR, 0);
    let unmapped_base = 0x0000_2000_0000_0000u64;

    let mut cands = Vec::with_capacity(total);
    for idx in 0..unmapped_count {
        let id = u64::try_from(idx + 1).unwrap_or(1);
        let mut c = candidate(id, true, crate::uma_image_sync::ImageSourceInput::LiveUma);
        c.desc = desc;
        c.byte_size = u64::try_from(LEN_1MIB).unwrap_or(0);
        c.gpu_va = unmapped_base + id * u64::try_from(LEN_1MIB).unwrap_or(0);
        cands.push(c);
    }
    let mut backing_bufs = Vec::with_capacity(readable_count);
    for idx in 0..readable_count {
        let id = u64::try_from(unmapped_count + idx + 1).unwrap_or(1);
        let buf = new_guest_buf(LEN_1MIB);
        let fill = u8::try_from(0x40 + idx).unwrap_or(0x40);
        assert!(buf.write_at(0, &vec![fill; LEN_1MIB]));
        let mut c = candidate(id, true, crate::uma_image_sync::ImageSourceInput::LiveUma);
        c.desc = desc;
        c.byte_size = u64::try_from(LEN_1MIB).unwrap_or(0);
        c.gpu_va = buf.addr();
        backing_bufs.push(buf);
        cands.push(c);
    }
    let budget_4mib = 4 * u64::try_from(LEN_1MIB).unwrap_or(0);
    let (packed, _) = pack_or_panic(budget_4mib, &cands, None);
    let uploaded: HashSet<ImageHandle> = packed.uploads.iter().map(|u| u.image).collect();
    assert_eq!(
        uploaded.len(),
        readable_count,
        "all 4 readable textures behind 64 unmapped ones must upload on submit 1"
    );
    assert_eq!(packed.unreadable_commits.len(), unmapped_count);
    drop(backing_bufs);

    let (module, mock, dev) = setup_module();
    let Ok(slot_count) = u32::try_from(total) else {
        panic!("slot count must fit u32");
    };
    let heap_mem = new_guest_buf(total * 32);
    let (live_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, slot_count, &heap_mem);
    let mut textures = Vec::with_capacity(total);
    let mut live_bufs = Vec::with_capacity(readable_count);
    for idx in 0..unmapped_count {
        let va = unmapped_base
            + u64::try_from(idx + 1).unwrap_or(1) * u64::try_from(LEN_1MIB).unwrap_or(0);
        let tex = create_placed_tex(&module, dev, va, &desc);
        write_tex_srv_live(
            &module,
            dev,
            tex,
            heap_cpu + u64::try_from(idx).unwrap_or(0) * 32,
        );
        textures.push(tex);
    }
    for idx in 0..readable_count {
        let mem = new_guest_buf(LEN_1MIB);
        let fill = u8::try_from(0x80 + idx).unwrap_or(0x80);
        assert!(mem.write_at(0, &vec![fill; LEN_1MIB]));
        let tex = create_placed_tex(&module, dev, mem.addr(), &desc);
        let slot = u64::try_from(unmapped_count + idx).unwrap_or(0);
        write_tex_srv_live(&module, dev, tex, heap_cpu + slot * 32);
        live_bufs.push(mem);
        textures.push(tex);
    }
    let pso = create_comp_pso(&module, dev, HEAP_SAMPLED_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, live_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    let uploaded_submit1: HashSet<ImageHandle> = mock
        .take_submitted_ops()
        .into_iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyBufferToImage(copy) => Some(copy.image),
            _ => None,
        })
        .collect();
    assert!(
        !uploaded_submit1.is_empty(),
        "readable heap textures behind 64 unmapped 1 MiB ones must start uploading on submit 1"
    );
    drop(live_bufs);
    for tex in textures {
        module.release_com(tex.iface_id, tex.handle);
    }
    for obj in [cmd, alloc, queue, pso, live_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
