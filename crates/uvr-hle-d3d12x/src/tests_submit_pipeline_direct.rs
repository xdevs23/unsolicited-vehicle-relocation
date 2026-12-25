// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::GuestBuffer;

use super::buf_desc;
use crate::abi::D3D12VertexBufferView;
use crate::buffer_page_sync::commit_uma_buffer_digests;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::queue_flush::{resolve_source_flushes, snapshot_source_flushes};
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_live_uma_fixture::with_readability;

pub(super) fn assert_direct_ring_buffer_page_digest_count(ring_mem: &GuestBuffer) {
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::new(),
    };
    let mut dt = DirectTables::new();
    let dev = dt.create_device(Some(&backend), None);
    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"ring_digest_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let pso = dt.create_com_obj(
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = dt.create_com_obj(dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = dt.create_com_obj(
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let desc = buf_desc(8192, 0);
    let ring_res = dt.create_com_obj(
        dev,
        133,
        &[
            ring_mem.addr(),
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let gbuf = BufferHandle::new(NonZeroU64::MIN);
    if let Some(res) = dt.tables.resources.get_mut(&ring_res.handle) {
        res.gpu_buffer = Some(gbuf);
    }
    if let Some(d) = dt.tables.devices.get_mut(&dev.handle) {
        d.buffer_refcounts.extend([(gbuf, 1)]);
    }
    for step in 0..24u64 {
        let off = (step * 256) % 8192;
        let vbv = D3D12VertexBufferView {
            buffer_location: ring_mem.addr() + off,
            size_in_bytes: 128 + u32::try_from((step % 4) * 32).unwrap_or(0),
            stride_in_bytes: 16,
        };
        if step > 0 {
            dt.ok_slot(
                cmd,
                10,
                &[ptr_u64(&raw const alloc_p), ptr_u64(&raw const pso_p)],
            );
        }
        dt.ok_slot(cmd, 20, &[4]);
        dt.ok_slot(cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
        dt.ok_slot(cmd, 12, &[3, 1, 0, 0]);
        dt.ok_slot(cmd, 9, &[]);
        let ops = dt
            .tables
            .command_lists
            .get(&cmd.handle)
            .map(|c| c.recorded_ops.clone())
            .unwrap_or_default();
        let mut cache = DescriptorTableCache::new(&dt.tables, dev.handle);
        let pooled = PooledRawUmaBindings::default();
        let Ok(snap) = snapshot_source_flushes(
            &dt.tables, dev.handle, &ops, true, &pooled, &mut cache, None,
        ) else {
            panic!("snapshot_source_flushes failed");
        };
        let Ok(resolved) = with_readability(None, |map| resolve_source_flushes(&snap, map)) else {
            panic!("resolve_source_flushes failed");
        };
        commit_uma_buffer_digests(&mut dt.tables, dev.handle, &resolved.digest_commits);
    }
    let page_digest_count = dt
        .tables
        .devices
        .get(&dev.handle)
        .and_then(|d| d.buffer_sync.get(&gbuf))
        .map_or(0, |s| s.page_digests.shared().len());
    assert!(page_digest_count <= 2);
    assert_eq!(page_digest_count, 2);
    for obj in [ring_res, cmd, alloc, pso, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}
