// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::RecordedGpuOp;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, PageMappingBatch, PageMappingRange, PhysicalPageStore,
    PhysicalPageStoreConsumer, RuntimeError,
};

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ResourceDesc, D3D12VertexBufferView,
    DxgiSampleDesc,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_live_uma_fixture::remapped_by;
use crate::tests_uma_image_sync_state::{
    SyncStateHarness, create_placed_tex, execute_cmd, guest_buf, placed_tex_desc, release_all,
    reset_cmd, setup_sync_harness, take_ops,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedCopyCall {
    pool_va: u64,
    pool_page_count: u32,
    batches: Vec<(u64, Vec<PageMappingRange>)>,
}

#[derive(Clone, Default)]
struct MockPageStoreState {
    calls: Vec<RecordedCopyCall>,
    virtual_ranges: HashMap<u64, Vec<u8>>,
    fail_copy: bool,
}

pub(crate) struct MockPageStore {
    state: ConsistentCell<MockPageStoreState>,
}

impl MockPageStore {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: ConsistentCell::new(MockPageStoreState::default()),
        })
    }

    fn calls(&self) -> Vec<RecordedCopyCall> {
        self.state.read().calls.clone()
    }

    pub(crate) fn set_virtual_range(&self, va: u64, bytes: Vec<u8>) {
        self.state.modify(|g| {
            let mut next = g.clone();
            next.virtual_ranges.extend([(va, bytes)]);
            (next, ())
        });
    }

    pub(crate) fn set_fail_copy(&self, fail: bool) {
        self.state.modify(|g| {
            let mut next = g.clone();
            next.fail_copy = fail;
            (next, ())
        });
    }
}

impl PhysicalPageStore for MockPageStore {
    fn write_pages(
        &self,
        _pfns: &[u64],
        _first_page_offset: usize,
        _data: &[u8],
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_pages(
        &self,
        _pfns: &[u64],
        _first_page_offset: usize,
        _out: &mut [u8],
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError> {
        let guard = self.state.read();
        for (&base, bytes) in &guard.virtual_ranges {
            let Some(offset_u64) = va.checked_sub(base) else {
                continue;
            };
            let Ok(offset) = usize::try_from(offset_u64) else {
                continue;
            };
            let Some(end) = offset.checked_add(out.len()) else {
                continue;
            };
            if end <= bytes.len() {
                out.copy_from_slice(&bytes[offset..end]);
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn copy_page_mappings(
        &self,
        pool_va: u64,
        pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError> {
        let recorded_batches: Vec<_> = batches
            .iter()
            .map(|b| (b.destination_va, b.ranges.to_vec()))
            .collect();
        let failed = self.state.modify(|g| {
            let mut next = g.clone();
            if next.fail_copy {
                (next, true)
            } else {
                next.calls.push(RecordedCopyCall {
                    pool_va,
                    pool_page_count,
                    batches: recorded_batches,
                });
                (next, false)
            }
        });
        if failed {
            return Err(RuntimeError::Api {
                module: "mock-page-store",
                status: ApiStatus::InvalidArgument,
            });
        }
        Ok(remapped_by(batches))
    }
}

fn sample_texture_once(hx: &SyncStateHarness, tex_handle: u64) -> bool {
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex_handle);
    ok_slot(
        &hx.module,
        hx.dev,
        18,
        &[ptr_u64(&raw const tex_proxy), 0, hx.srv_host],
    );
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
        .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
}

fn all_four_raw_ranges() -> [D3D12PageMappingRangeRaw; 4] {
    [
        D3D12PageMappingRangeRaw {
            range_type: 0,
            pool_page_start: 1,
            page_count: 2,
        },
        D3D12PageMappingRangeRaw {
            range_type: 1,
            pool_page_start: 3,
            page_count: 1,
        },
        D3D12PageMappingRangeRaw {
            range_type: 2,
            pool_page_start: 0,
            page_count: 1,
        },
        D3D12PageMappingRangeRaw {
            range_type: 3,
            pool_page_start: 0,
            page_count: 1,
        },
    ]
}

fn clear_placed_rt_once(hx: &SyncStateHarness, rt_va: u64) -> uvr_runtime_core::CreatedComObject {
    let rt_tex = create_placed_tex(
        &hx.module,
        hx.dev,
        rt_va,
        &placed_tex_desc(16, 4, 28, 0x100, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt_tex.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        20,
        &[ptr_u64(&raw const rt_proxy), 0, hx.rtv_h],
    );
    let color = [0.2f32, 0.4, 0.6, 1.0];
    ok_slot(
        &hx.module,
        hx.cmd,
        52,
        &[hx.rtv_h, ptr_u64(color.as_ptr()), 0, 0],
    );
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(hx, true), HRESULT_S_OK);
    reset_cmd(hx);
    hx.mock.clear_submitted_ops();
    let orig_rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, hx.rt.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        20,
        &[ptr_u64(&raw const orig_rt_proxy), 0, hx.rtv_h],
    );
    rt_tex
}

#[test]
fn queue_slot31_masks_dirty_u32_args_decodes_all_range_kinds_and_rechecks_images() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let region = guest_buf(640 * 1024);
    let aligned_base = (region.addr() + 0xFFFFu64) & !0xFFFFu64;
    let Ok(tex_offset) = usize::try_from(aligned_base - region.addr()) else {
        panic!("aligned offset must fit in usize");
    };
    let other_offset = tex_offset + 512 * 1024;
    assert!(region.write_at(tex_offset, &[0x55; 64]));
    assert!(region.write_at(other_offset, &[0x77; 64]));

    let tex_desc = placed_tex_desc(16, 4, 61, 0x100, 0);
    let tex_res = create_placed_tex(&hx.module, hx.dev, aligned_base, &tex_desc);
    let other_res = create_placed_tex(&hx.module, hx.dev, aligned_base + 512 * 1024, &tex_desc);
    let rt_va = aligned_base + 64 * 1024;
    let rt_tex = clear_placed_rt_once(&hx, rt_va);

    assert!(sample_texture_once(&hx, tex_res.handle));
    assert!(sample_texture_once(&hx, other_res.handle));
    assert!(!sample_texture_once(&hx, tex_res.handle));
    assert!(!sample_texture_once(&hx, other_res.handle));

    let ranges = all_four_raw_ranges();
    let batch_dst = aligned_base;
    let batches = [D3D12PageMappingBatchRaw {
        destination: batch_dst,
        range_count: 4,
        pad0: 0xDEAD_BEEF,
        ranges_ptr: ptr_u64(ranges.as_ptr()),
    }];

    let pool_va = 0x0000_7000_0000_0000u64;
    let res = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[
            0xFFFF_ABCD_0000_0001u64,
            ptr_u64(batches.as_ptr()),
            pool_va,
            0xBEEF_1234_0000_0008u64,
        ],
    );
    assert_eq!(res.status, ApiStatus::Ok);
    assert_eq!(res.return_value, HRESULT_S_OK);

    assert_eq!(
        store.calls(),
        vec![RecordedCopyCall {
            pool_va,
            pool_page_count: 8,
            batches: vec![(
                batch_dst,
                vec![
                    PageMappingRange::CopyFromPool {
                        pool_page_start: 1,
                        page_count: 2,
                    },
                    PageMappingRange::RepeatPoolPage {
                        pool_page: 3,
                        page_count: 1,
                    },
                    PageMappingRange::Unmap { page_count: 1 },
                    PageMappingRange::LeaveUnchanged { page_count: 1 },
                ],
            )],
        }]
    );
    assert!(!sample_texture_once(&hx, tex_res.handle));
    assert!(region.write_at(tex_offset, &[0x56; 64]));
    assert!(sample_texture_once(&hx, tex_res.handle));
    assert!(!sample_texture_once(&hx, other_res.handle));

    let rt_upgrade = create_placed_tex(
        &hx.module,
        hx.dev,
        rt_va,
        &placed_tex_desc(
            16,
            4,
            28,
            0x100,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
    );
    assert!(ensure_resource_backing_gpu(&hx.module.inner, rt_upgrade.handle).is_ok());
    assert!(
        take_ops(&hx.mock)
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyImage(_)))
    );

    release_all(&hx.module, [rt_upgrade, rt_tex, other_res, tex_res]);
    release_all(&hx.module, hx.owned);
    drop(region);
}

#[test]
fn queue_slot31_handles_zero_batches_and_rejects_invalid_args_or_store_errors() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);
    let pool_va = 0x0000_7000_0000_0000u64;
    let dst_va = 0x0000_7100_0000_0000u64;

    let zero_batches = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[0xDEAD_0000_0000_0000, 0, 0, 0],
    );
    assert_eq!(zero_batches.return_value, HRESULT_S_OK);

    let null_ptr =
        hx.module
            .invoke_com(hx.queue.iface_id, hx.queue.handle, 31, &[1, 0, pool_va, 8]);
    assert_eq!(null_ptr.return_value, HRESULT_E_INVALIDARG);

    let bad_range = [D3D12PageMappingRangeRaw {
        range_type: 99,
        pool_page_start: 0,
        page_count: 1,
    }];
    let bad_batch = [D3D12PageMappingBatchRaw {
        destination: dst_va,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(bad_range.as_ptr()),
    }];
    let invalid_type = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[1, ptr_u64(bad_batch.as_ptr()), pool_va, 8],
    );
    assert_eq!(invalid_type.return_value, HRESULT_E_INVALIDARG);

    let ok_range = [D3D12PageMappingRangeRaw {
        range_type: 2,
        pool_page_start: 0,
        page_count: 1,
    }];
    let ok_batch = [D3D12PageMappingBatchRaw {
        destination: dst_va,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(ok_range.as_ptr()),
    }];
    store.set_fail_copy(true);
    let store_err = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[1, ptr_u64(ok_batch.as_ptr()), pool_va, 8],
    );
    assert_eq!(store_err.return_value, HRESULT_E_INVALIDARG);

    release_all(&hx.module, hx.owned);
}

#[test]
fn physical_page_store_backs_placed_and_raw_uma_buffer_reads() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    let placed_va = 0x0000_6000_0001_0000u64;
    let raw_va = 0x0000_6000_0002_0000u64;
    let placed_bytes: Vec<u8> = (0u8..64).map(|i| i.wrapping_add(0x30)).collect();
    let raw_bytes: Vec<u8> = (0u8..48).map(|i| i.wrapping_add(0x90)).collect();
    store.set_virtual_range(placed_va, placed_bytes.clone());
    store.set_virtual_range(raw_va, raw_bytes.clone());
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let mut out = 0u64;
    let placed = create_com_obj(
        &hx.module,
        hx.dev,
        133,
        &[
            placed_va,
            ptr_u64(&raw const buf_desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );

    let vbvs = [
        D3D12VertexBufferView {
            buffer_location: placed_va,
            size_in_bytes: 64,
            stride_in_bytes: 16,
        },
        D3D12VertexBufferView {
            buffer_location: raw_va,
            size_in_bytes: 48,
            stride_in_bytes: 16,
        },
    ];
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 48, &[0, 2, ptr_u64(vbvs.as_ptr())]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);

    let snap = hx.mock.snapshot();
    assert!(snap.uploads.iter().any(|(_, _, b)| b == &placed_bytes));
    assert!(snap.uploads.iter().any(|(_, _, b)| b == &raw_bytes));
    assert!(
        snap.submitted_ops
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::BindVertexBuffers { .. }))
    );

    release_all(&hx.module, [placed]);
    release_all(&hx.module, hx.owned);
}
