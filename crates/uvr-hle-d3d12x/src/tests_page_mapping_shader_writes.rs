// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, PhysicalPageStore, PhysicalPageStoreConsumer};

use super::{create_placed_buffer, invoke_single_page_remap};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_LEN;
use crate::tests::mock_gfx::MockGpuHandle;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_raw_uma_bound_fixture::{PageAlignedGuestBuffer, write_placed_buffer_uav_live};
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, bind_heap_on_cmd, create_comp_pso, create_live_resource_heap,
    create_queue_alloc_cmd, setup_module, submit_list_live, write_cbv_live,
};
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};

const TILE: u64 = 0x1_0000;
const FILL: u8 = 0x5A;

#[derive(Clone, Copy, PartialEq)]
enum Backing {
    RawMemory,
    PlacedBuffer,
}

struct GuestTile {
    memory: PageAlignedGuestBuffer,
    va: u64,
}

impl GuestTile {
    fn new() -> Self {
        let memory = PageAlignedGuestBuffer::new(48);
        let va = memory.va().next_multiple_of(TILE);
        let tile = Self { memory, va };
        tile.fill(FILL);
        tile
    }

    fn fill(&self, byte: u8) {
        let offset = usize::try_from(self.va - self.memory.va()).unwrap_or(usize::MAX);
        assert!(self.memory.write_at(offset, &[byte; BUFFER_SYNC_PAGE_LEN]));
    }
}

fn tile_uploads(mock: &MockGpuHandle) -> usize {
    mock.snapshot()
        .uploads
        .iter()
        .filter(|(_, offset, bytes)| {
            *offset == 0
                && bytes.len() >= BUFFER_SYNC_PAGE_LEN
                && bytes[..BUFFER_SYNC_PAGE_LEN].iter().all(|&b| b == FILL)
        })
        .count()
}

fn bindless_uploads_after_identical_remap(backing: Backing, writable: bool) -> usize {
    let (module, mock, dev) = setup_module();
    module.attach_physical_page_store(MockPageStore::new() as Arc<dyn PhysicalPageStore>);
    let tile = GuestTile::new();
    let heap_mem = GuestBuffer::new_zeroed(8 * 32)
        .unwrap_or_else(|err| panic!("heap buffer alloc failed: {err}"));
    let (heap, slot, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);
    let placed = (backing == Backing::PlacedBuffer)
        .then(|| create_placed_buffer(&module, dev, tile.va, 4096));
    if writable {
        write_placed_buffer_uav_live(&module, dev, tile.va, 4096, slot);
    } else {
        write_cbv_live(&module, dev, tile.va, 4096, slot);
    }
    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    let first = tile_uploads(&mock);
    assert_eq!(first, 1);
    invoke_single_page_remap(&module, queue, tile.va);
    mock.set_completed_point(1);
    submit_list_live(&module, queue, cmd);
    let after_remap = tile_uploads(&mock) - first;

    for obj in placed
        .into_iter()
        .chain([cmd, alloc, queue, pso, heap, dev])
    {
        module.release_com(obj.iface_id, obj.handle);
    }
    module.shutdown();
    after_remap
}

#[test]
fn remap_restores_identical_bytes_behind_bindless_writable_views_only() {
    for backing in [Backing::RawMemory, Backing::PlacedBuffer] {
        assert_eq!(bindless_uploads_after_identical_remap(backing, false), 0);
        assert_eq!(bindless_uploads_after_identical_remap(backing, true), 1);
    }
}

#[derive(Clone, Copy)]
enum View {
    RootConstantBuffer,
    RootWritable,
    TableWritable,
}

fn placed_buffer_uploads_after_identical_remap(view: View) -> usize {
    let h = DrawHarness::new(b"placed_buffer_shader_write_vs");
    h.module
        .attach_physical_page_store(MockPageStore::new() as Arc<dyn PhysicalPageStore>);
    let tile = GuestTile::new();
    let buffer = create_placed_buffer(&h.module, h.dev, tile.va, 4096);
    let heap_mem = GuestBuffer::new_zeroed(4 * 32)
        .unwrap_or_else(|err| panic!("descriptor heap alloc failed: {err}"));
    let (heap, slot, table_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    let rtv = [1, ptr_u64(&raw const h.rtv_cpu), 1, 0];
    ok_slot(&h.module, h.cmd, 50, &rtv);
    ok_slot(&h.module, h.cmd, 20, &[4]);
    match view {
        View::RootConstantBuffer => ok_slot(&h.module, h.cmd, 42, &[5, tile.va]),
        View::RootWritable => ok_slot(&h.module, h.cmd, 46, &[5, tile.va]),
        View::TableWritable => {
            write_placed_buffer_uav_live(&h.module, h.dev, tile.va, 4096, slot);
            ok_slot(&h.module, h.cmd, 36, &[0, table_base]);
        }
    }
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    let submit = || ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    submit();
    let first = tile_uploads(&h.mock);
    assert_eq!(first, 1);
    invoke_single_page_remap(&h.module, h.queue, tile.va);
    submit();
    let after_remap = tile_uploads(&h.mock) - first;

    h.module.release_com(buffer.iface_id, buffer.handle);
    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
    after_remap
}

#[test]
fn remap_restores_identical_bytes_behind_root_and_table_writable_views_only() {
    for (view, uploads) in [
        (View::RootConstantBuffer, 0),
        (View::RootWritable, 1),
        (View::TableWritable, 1),
    ] {
        assert_eq!(placed_buffer_uploads_after_identical_remap(view), uploads);
    }
}
