// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::ImageHandle;

use super::*;
use crate::fast_views::FastTableViews;
use crate::state::{DeviceState, ImageSyncState, ObjectTables};
use crate::tests_uma_image_sync_state::SyncStateHarness;
use crate::uma_image_sync::{
    ImageDigestCommit, commit_uma_image_digests, mark_cpu_dirty_image, mark_remapped_image,
};

const TILE: u64 = 0x1_0000;
const MIP_OFFSETS: [usize; 2] = [0, 1024];

struct RemappedTexture {
    hx: SyncStateHarness,
    store: Arc<MockPageStore>,
    region: GuestBuffer,
    va: u64,
    tex: CreatedComObject,
}

impl RemappedTexture {
    fn new() -> Self {
        let hx = setup_sync_harness(true, None);
        let store = MockPageStore::new();
        hx.module
            .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);
        let region = guest_buf(192 * 1024);
        let va = region.addr().next_multiple_of(TILE);
        let mut desc = placed_tex_desc(16, 4, 28, 0x100, 0);
        desc.mip_levels = 2;
        let tex = create_placed_tex(&hx.module, hx.dev, va, &desc);
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
        ok_slot(
            &hx.module,
            hx.dev,
            18,
            &[ptr_u64(&raw const proxy), 0, hx.srv_host],
        );
        Self {
            hx,
            store,
            region,
            va,
            tex,
        }
    }

    fn write_mip(&self, mip: usize, fill: u8) {
        let base = usize::try_from(self.va - self.region.addr())
            .unwrap_or_else(|err| panic!("texture offset overflow: {err}"));
        assert!(self.region.write_at(base + MIP_OFFSETS[mip], &[fill; 32]));
    }

    fn remap(&self) {
        invoke_single_page_remap(&self.hx.module, self.hx.queue, self.va);
    }

    fn uploaded_mips(&self) -> Vec<u32> {
        let hx = &self.hx;
        ok_slot(
            &hx.module,
            hx.cmd,
            50,
            &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
        );
        ok_slot(&hx.module, hx.cmd, 36, &[0, hx.srv_shader]);
        ok_slot(&hx.module, hx.cmd, 20, &[4]);
        ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
        ok_slot(&hx.module, hx.cmd, 9, &[]);
        assert_eq!(execute_cmd(hx, true), HRESULT_S_OK);
        reset_cmd(hx);
        take_ops(&hx.mock)
            .iter()
            .filter_map(|op| match op {
                RecordedGpuOp::CopyBufferToImage(copy) => Some(copy.mip_level),
                _ => None,
            })
            .collect()
    }

    fn uploaded_bytes(&self) -> usize {
        self.hx
            .mock
            .snapshot()
            .uploads
            .iter()
            .map(|(_, _, bytes)| bytes.len())
            .sum()
    }

    fn release(self) {
        release_all(&self.hx.module, [self.tex]);
        release_all(&self.hx.module, self.hx.owned);
        drop(self.store);
        drop(self.region);
    }
}

#[test]
fn remap_with_identical_bytes_uploads_nothing_and_changed_bytes_upload_their_mip_only() {
    let texture = RemappedTexture::new();
    texture.write_mip(0, 0x11);
    texture.write_mip(1, 0x22);
    assert_eq!(texture.uploaded_mips(), vec![0, 1]);
    let after_first = texture.uploaded_bytes();

    texture.remap();
    assert_eq!(texture.uploaded_mips(), Vec::<u32>::new());
    assert_eq!(texture.uploaded_bytes(), after_first);

    texture.write_mip(1, 0x33);
    texture.remap();
    assert_eq!(texture.uploaded_mips(), vec![1]);
    let mip1_bytes = texture.uploaded_bytes() - after_first;
    assert!(mip1_bytes < after_first / 2);

    texture.write_mip(0, 0x44);
    texture.remap();
    assert_eq!(texture.uploaded_mips(), vec![0]);
    assert_eq!(texture.uploaded_mips(), Vec::<u32>::new());
    texture.release();
}

#[test]
fn unmap_then_remap_of_identical_bytes_uploads_nothing() {
    let texture = RemappedTexture::new();
    texture.write_mip(0, 0x11);
    assert_eq!(texture.uploaded_mips(), vec![0, 1]);

    let unmap = [D3D12PageMappingRangeRaw {
        range_type: 2,
        pool_page_start: 0,
        page_count: 1,
    }];
    let batches = [D3D12PageMappingBatchRaw {
        destination: texture.va,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(unmap.as_ptr()),
    }];
    let outcome = texture.hx.module.invoke_com(
        texture.hx.queue.iface_id,
        texture.hx.queue.handle,
        31,
        &[1, ptr_u64(batches.as_ptr()), 0x0000_7000_0000_0000, 4],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    texture.remap();
    assert_eq!(texture.uploaded_mips(), Vec::<u32>::new());
    texture.release();
}

const DEV: u64 = 1;

fn tables_with_uploaded_image(digest: [u8; 32]) -> (ObjectTables, ImageHandle) {
    let image = ImageHandle::new(NonZeroU64::MIN);
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let mut dev = DeviceState::new(None, None);
    dev.image_refcounts.extend([(image, 1)]);
    tables.devices.extend([(DEV, dev)]);
    commit_uma_image_digests(&mut tables, DEV, &[commit_of(image, 0, digest, true)]);
    (tables, image)
}

fn commit_of(
    image: ImageHandle,
    dirty_generation: u64,
    digest: [u8; 32],
    uploaded: bool,
) -> ImageDigestCommit {
    ImageDigestCommit {
        resource_handle: 0,
        image,
        dirty_generation,
        digest,
        subresource_digests: uploaded.then(|| Arc::from([digest])),
        uploaded,
    }
}

fn sync_of(tables: &ObjectTables, image: ImageHandle) -> &ImageSyncState {
    let Some(sync) = tables
        .devices
        .get(&DEV)
        .and_then(|dev| dev.image_sync.get(&image))
    else {
        panic!("image sync state must exist");
    };
    sync
}

#[test]
fn remap_keeps_digests_unless_the_gpu_or_the_cpu_overwrote_the_image() {
    let (mut tables, image) = tables_with_uploaded_image([7; 32]);
    mark_remapped_image(&mut tables, DEV, image);
    let sync = sync_of(&tables, image);
    assert!(sync.cpu_image_dirty);
    assert_eq!(sync.last_uma_image_digest, Some([7; 32]));
    assert!(sync.last_subresource_digests.is_some());

    if let Some(sync) = tables
        .devices
        .get_mut(&DEV)
        .and_then(|dev| dev.image_sync.get_mut(&image))
    {
        sync.gpu_written = true;
    }
    mark_remapped_image(&mut tables, DEV, image);
    let sync = sync_of(&tables, image);
    assert!(!sync.gpu_written);
    assert!(sync.cpu_image_dirty);
    assert_eq!(sync.last_uma_image_digest, None);
    assert!(sync.last_subresource_digests.is_none());

    let (mut tables, image) = tables_with_uploaded_image([7; 32]);
    mark_cpu_dirty_image(&mut tables, DEV, image);
    assert_eq!(sync_of(&tables, image).last_uma_image_digest, None);
}

#[test]
fn upload_finishing_after_a_remap_forgets_the_digest_it_overwrote_on_the_gpu() {
    let (mut tables, image) = tables_with_uploaded_image([7; 32]);
    let in_flight = commit_of(
        image,
        sync_of(&tables, image).dirty_generation,
        [8; 32],
        true,
    );
    mark_remapped_image(&mut tables, DEV, image);
    commit_uma_image_digests(&mut tables, DEV, &[in_flight]);
    let sync = sync_of(&tables, image);
    assert!(sync.cpu_image_dirty);
    assert_eq!(sync.last_uma_image_digest, None);
    assert!(sync.last_subresource_digests.is_none());
}

#[test]
fn cross_queue_stale_upload_vs_unchanged_commit_keeps_image_dirty_in_both_orders() {
    for upload_first in [true, false] {
        let (mut tables, image) = tables_with_uploaded_image([1; 32]);
        let mut heap = crate::tests_raw_uma_heap_buffers::make_resource_heap(DEV, 4);
        heap.decoded_guest_slots.extend([(
            0,
            crate::state::CbvSrvUavDescriptor::Image {
                resource_handle: 42,
                access: crate::state::ImageDescriptorAccess::Srv,
                view: None,
            },
        )]);
        heap.image_to_synced_slots
            .extend([(image, std::collections::HashSet::from([0]))]);
        tables.descriptor_heaps.extend([(9, heap)]);

        mark_remapped_image(&mut tables, DEV, image);
        let gen1 = sync_of(&tables, image).dirty_generation;
        let commit_a = commit_of(image, gen1, [2; 32], true);

        mark_remapped_image(&mut tables, DEV, image);
        let gen2 = sync_of(&tables, image).dirty_generation;
        let commit_b = commit_of(image, gen2, [1; 32], false);
        if let Some(h) = tables.descriptor_heaps.get_mut(&9) {
            h.pending_uma_image_resources.clear();
        }

        if upload_first {
            commit_uma_image_digests(&mut tables, DEV, &[commit_a]);
            commit_uma_image_digests(&mut tables, DEV, &[commit_b]);
        } else {
            commit_uma_image_digests(&mut tables, DEV, &[commit_b]);
            commit_uma_image_digests(&mut tables, DEV, &[commit_a]);
        }

        let sync = sync_of(&tables, image);
        assert!(sync.cpu_image_dirty);
        assert_eq!(sync.last_uma_image_digest, None);
        assert!(sync.last_subresource_digests.is_none());
        assert!(
            tables
                .descriptor_heaps
                .get(&9)
                .is_some_and(|h| h.pending_uma_image_resources.contains(&42))
        );
    }
}
