// SPDX-License-Identifier: MIT

#[path = "tests_uma_image_audit.rs"]
mod audit;

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use uvr_gfx_core::{ImageHandle, RecordedGpuOp};
use uvr_runtime_core::{ComDispatcher, PhysicalPageStore, SurfaceLayoutCalculator};

use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::error::D3D12XError;
use crate::tests::render_present_tests::ok_slot;
use crate::tests_live_uma_fixture::{UniformPageStore, with_readability};
use crate::tests_resource_heap_sync::{
    HEAP_SAMPLED_MARKER, bind_heap_on_cmd, create_comp_pso, create_live_resource_heap,
    create_queue_alloc_cmd, new_guest_buf, setup_module, submit_list_live, write_tex_srv_live,
};
use crate::tests_uma_image_sync_state::{create_placed_tex, placed_tex_desc};
use crate::uma_image_source_read::ImagePackContext;
use crate::uma_image_stream::{BackgroundImageBudget, BackgroundImagePacer};
use crate::uma_image_sync::{
    ImageSourceInput, PackedUmaImages, UmaImageCandidate, pack_uma_image_candidates,
};

const LINEAR: u32 = 1;
const RGBA8: u32 = 28;
const TEXTURE_BYTES: u64 = 4096;
const STREAMED_SIDE: u32 = 512;

pub(crate) fn pack_all(
    candidates: &[UmaImageCandidate],
    calc: &dyn SurfaceLayoutCalculator,
    page_store: Option<&dyn PhysicalPageStore>,
    staged: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    pack_within(u64::MAX, candidates, Some(calc), page_store, staged)
}

fn pack_within(
    limit_bytes: u64,
    candidates: &[UmaImageCandidate],
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    page_store: Option<&dyn PhysicalPageStore>,
    staged: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    let background = BackgroundImageBudget::new(limit_bytes);
    with_readability(page_store, |readability| {
        pack_uma_image_candidates(
            candidates,
            &ImagePackContext {
                layout_calc,
                readability,
                background: &background,
            },
            staged,
        )
    })
}

fn image(id: u64) -> ImageHandle {
    let Some(id) = NonZeroU64::new(id) else {
        panic!("image id must be non-zero");
    };
    ImageHandle::new(id)
}

fn candidate(
    id: u64,
    from_resource_heap_only: bool,
    source: ImageSourceInput,
) -> UmaImageCandidate {
    UmaImageCandidate {
        resource_handle: id,
        gpu_image: image(id),
        desc: placed_tex_desc(64, 16, RGBA8, LINEAR, 0),
        is_depth_stencil: false,
        gpu_va: 0x4000_0000 + id * BUFFER_SYNC_PAGE_SIZE,
        byte_size: TEXTURE_BYTES,
        cpu_image_dirty: true,
        from_resource_heap_only,
        budget_admitted: None,
        dirty_generation: 0,
        last_digest: None,
        last_subresource_digests: None,
        source,
    }
}

fn filled(value: u8) -> ImageSourceInput {
    ImageSourceInput::PreRead(vec![value; 4096])
}

fn committed_images(packed: &PackedUmaImages) -> HashSet<ImageHandle> {
    packed.digest_commits.iter().map(|c| c.image).collect()
}

fn pack_or_panic(
    limit_bytes: u64,
    candidates: &[UmaImageCandidate],
    store: Option<&dyn PhysicalPageStore>,
) -> (PackedUmaImages, Vec<u8>) {
    let mut staged = Vec::new();
    match pack_within(limit_bytes, candidates, None, store, &mut staged) {
        Ok(packed) => (packed, staged),
        Err(err) => panic!("packing failed: {err:?}"),
    }
}

#[test]
fn directly_bound_images_upload_even_when_the_background_budget_is_spent() {
    let candidates = [
        candidate(1, false, filled(1)),
        candidate(2, false, filled(2)),
        candidate(3, false, filled(3)),
    ];
    let (packed, _) = pack_or_panic(0, &candidates, None);
    assert_eq!(
        committed_images(&packed),
        HashSet::from([image(1), image(2), image(3)])
    );
}

#[test]
fn background_images_over_budget_stay_uncommitted_so_a_later_submit_retries_them() {
    let candidates: Vec<UmaImageCandidate> = (1..=5u8)
        .map(|id| candidate(u64::from(id), true, filled(id)))
        .collect();
    let (packed, _) = pack_or_panic(2 * TEXTURE_BYTES, &candidates, None);
    assert_eq!(packed.digest_commits.len(), 2);
    assert_eq!(packed.uploads.len(), 2);
    assert_eq!(packed.unreadable_commits.len(), 0);
}

#[test]
fn unreadable_background_images_do_not_consume_the_budget() {
    let resident_id = 9;
    let resident = candidate(resident_id, true, ImageSourceInput::LiveUma);
    let store = UniformPageStore::new(
        7,
        &[(resident.gpu_va, resident.gpu_va + BUFFER_SYNC_PAGE_SIZE)],
    );
    for unreadable_id in 1..=4 {
        let candidates = [candidate(unreadable_id, true, ImageSourceInput::LiveUma)];
        let (packed, _) = pack_or_panic(TEXTURE_BYTES, &candidates, Some(&store));
        assert_eq!(packed.unreadable_commits.len(), 1);
        assert_eq!(packed.uploads.len(), 0);
    }
    let (packed, _) = pack_or_panic(TEXTURE_BYTES, &[resident], Some(&store));
    assert_eq!(
        committed_images(&packed),
        HashSet::from([image(resident_id)])
    );
}

#[test]
fn all_zero_images_share_one_staging_region() {
    let candidates = [
        candidate(1, false, filled(0)),
        candidate(2, false, filled(0xAB)),
        candidate(3, false, filled(0)),
    ];
    let (packed, staged) = pack_or_panic(0, &candidates, None);
    let offsets: HashMap<ImageHandle, u64> = packed
        .uploads
        .iter()
        .map(|upload| (upload.image, upload.buffer_offset))
        .collect();
    assert_eq!(
        offsets,
        HashMap::from([
            (image(1), TEXTURE_BYTES),
            (image(2), 0),
            (image(3), TEXTURE_BYTES),
        ])
    );
    let (data, zeros) = staged.split_at(4096);
    assert_eq!(data, [0xAB; 4096]);
    assert_eq!(zeros, [0; 4096]);
}

#[test]
fn newly_bound_heap_textures_stream_in_over_several_submits_exactly_once() {
    let (module, mock, dev) = setup_module();
    let texture_len = 4 * 512 * 512;
    let Ok(first_limit) = usize::try_from(BackgroundImagePacer::default().limit_bytes()) else {
        panic!("first submit limit must fit usize");
    };
    let first_submit_max = (first_limit / texture_len).max(1);
    let texture_count = 2 * first_submit_max + 3;
    let Ok(slot_count) = u32::try_from(texture_count) else {
        panic!("slot count must fit u32");
    };
    let heap_mem = new_guest_buf(texture_count * 32);
    let (heap, heap_cpu, _) = create_live_resource_heap(&module, dev, slot_count, &heap_mem);
    let mut textures = Vec::new();
    for (slot, fill) in (0..u64::from(slot_count)).zip((1..=u8::MAX).cycle()) {
        let mem = new_guest_buf(texture_len);
        assert!(mem.write_at(0, &vec![fill; texture_len]));
        let desc = placed_tex_desc(u64::from(STREAMED_SIDE), STREAMED_SIDE, RGBA8, LINEAR, 0);
        let texture = create_placed_tex(&module, dev, mem.addr(), &desc);
        write_tex_srv_live(&module, dev, texture, heap_cpu + slot * 32);
        textures.push((mem, texture));
    }
    let pso = create_comp_pso(&module, dev, HEAP_SAMPLED_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    let mut uploads: HashMap<ImageHandle, usize> = HashMap::new();
    let mut per_submit = Vec::new();
    while uploads.len() < texture_count {
        submit_list_live(&module, queue, cmd);
        let mut submitted = 0usize;
        for op in mock.take_submitted_ops() {
            if let RecordedGpuOp::CopyBufferToImage(copy) = op {
                *uploads.entry(copy.image).or_default() += 1;
                submitted += 1;
            }
        }
        assert!(submitted > 0, "every submit must make progress");
        per_submit.push(submitted);
    }
    assert!(
        per_submit[0] <= first_submit_max,
        "first submit uploaded {} of {texture_count}",
        per_submit[0]
    );
    assert!(uploads.values().all(|&count| count == 1));

    submit_list_live(&module, queue, cmd);
    assert!(
        !mock
            .take_submitted_ops()
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
    );
    for obj in textures
        .iter()
        .map(|&(_, texture)| texture)
        .chain([cmd, alloc, queue, pso, heap, dev])
    {
        module.release_com(obj.iface_id, obj.handle);
    }
}
