// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{BarrierStage, MemoryBarrierOp, RecordedGpuOp};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    CreatedComObject, PhysicalPageStore, PhysicalPageStoreConsumer, RuntimeError, SurfaceDesc,
    SurfaceLayout, SurfaceLayoutCalculator, SwizzleMode,
};

use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT, D3D12ResourceDesc,
};
use crate::error::HRESULT_S_OK;
use crate::resource_alloc::{
    compute_resource_allocation_info_with_layout, is_linear_texture_layout,
    resolve_surface_desc_for_resource, swizzle_mode_for_layout,
};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_uma_image_sync_state::{
    SyncStateHarness, create_placed_tex, execute_cmd, guest_buf, placed_tex_desc, release_all,
    reset_cmd, setup_sync_harness,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DetileCallRecord {
    pub swizzle: SwizzleMode,
    pub pipe_bank_xor: u32,
    pub subresource: u32,
    pub row_pitch: u64,
    pub slice_pitch: u64,
}

pub(crate) struct RowReverseDetileCalculator {
    detile_calls: Mutex<Vec<DetileCallRecord>>,
    strict_tile_bytes: bool,
}

impl RowReverseDetileCalculator {
    pub(crate) fn new() -> Self {
        Self {
            detile_calls: Mutex::new(Vec::new()),
            strict_tile_bytes: false,
        }
    }

    fn strict_tiles() -> Self {
        Self {
            detile_calls: Mutex::new(Vec::new()),
            strict_tile_bytes: true,
        }
    }

    fn tile_block_bytes(swizzle: SwizzleMode) -> u64 {
        if swizzle == SwizzleMode::Standard4K {
            4_096
        } else {
            swizzle.xor_block_bytes().unwrap_or(65_536)
        }
    }

    pub(crate) fn calls(&self) -> Vec<DetileCallRecord> {
        match self.detile_calls.lock() {
            Ok(g) => g.clone(),
            Err(err) => panic!("detile_calls lock poisoned: {err}"),
        }
    }
}

impl SurfaceLayoutCalculator for RowReverseDetileCalculator {
    fn compute_layout(&self, desc: &SurfaceDesc) -> Result<SurfaceLayout, RuntimeError> {
        let row =
            u64::from(desc.width.div_ceil(desc.block_width)) * u64::from(desc.bytes_per_element);
        let row_pitch = if desc.swizzle == SwizzleMode::Linear {
            row.next_multiple_of(256)
        } else {
            row.max(256)
        };
        let slice_pitch = row_pitch * u64::from(desc.height.div_ceil(desc.block_height));
        let total_bytes = if self.strict_tile_bytes && desc.swizzle != SwizzleMode::Linear {
            let block = Self::tile_block_bytes(desc.swizzle);
            let raw = u64::from(desc.width.div_ceil(desc.block_width))
                * u64::from(desc.height.div_ceil(desc.block_height))
                * u64::from(desc.bytes_per_element);
            raw.next_multiple_of(block).max(block)
        } else {
            slice_pitch.max(4096)
        };
        Ok(SurfaceLayout {
            total_bytes,
            alignment: 256,
            row_pitch,
            slice_pitch,
        })
    }

    fn detile_subresource(
        &self,
        desc: &SurfaceDesc,
        subresource: u32,
        tiled_src: &[u8],
        linear_dst: &mut [u8],
        linear_row_pitch: u64,
        linear_slice_pitch: u64,
    ) -> Result<(), RuntimeError> {
        if let Ok(mut g) = self.detile_calls.lock() {
            g.push(DetileCallRecord {
                swizzle: desc.swizzle,
                pipe_bank_xor: desc.pipe_bank_xor,
                subresource,
                row_pitch: linear_row_pitch,
                slice_pitch: linear_slice_pitch,
            });
        }
        let mips = desc.mip_levels.max(1);
        let layers = desc.array_layers.max(1);
        let invalid = || RuntimeError::InvalidSurface {
            width: desc.width,
            height: desc.height,
            depth: desc.depth,
        };
        if self.strict_tile_bytes {
            let min_bytes =
                usize::try_from(Self::tile_block_bytes(desc.swizzle)).map_err(|_| invalid())?;
            if tiled_src.len() < min_bytes {
                return Err(invalid());
            }
        }
        if subresource >= mips.saturating_mul(layers) {
            return Err(invalid());
        }
        let mip = subresource % mips;
        let mip_w = (desc.width >> mip.min(31)).max(1);
        let mip_h = (desc.height >> mip.min(31)).max(1);
        let mip_d = if desc.is_3d {
            (desc.depth >> mip.min(31)).max(1)
        } else {
            1
        };
        let cols = usize::try_from(mip_w.div_ceil(desc.block_width)).map_err(|_| invalid())?;
        let rows = usize::try_from(mip_h.div_ceil(desc.block_height)).map_err(|_| invalid())?;
        let slices = usize::try_from(mip_d).map_err(|_| invalid())?;
        let bpe = usize::try_from(desc.bytes_per_element).map_err(|_| invalid())?;
        let row_pitch = usize::try_from(linear_row_pitch).map_err(|_| invalid())?;
        let slice_pitch = usize::try_from(linear_slice_pitch).map_err(|_| invalid())?;
        if row_pitch != cols * bpe
            || slice_pitch != row_pitch * rows
            || linear_dst.len() != slice_pitch * slices
        {
            return Err(invalid());
        }
        let sub_base = usize::try_from(subresource).map_err(|_| invalid())? * 512;
        if tiled_src.len() < sub_base + linear_dst.len() {
            return Err(invalid());
        }
        let tag = u8::try_from(0x50u32 + (subresource & 0x0F)).unwrap_or(0x50);
        for z in 0..slices {
            for y in 0..rows {
                for x in 0..cols {
                    let src_off = sub_base + z * slice_pitch + y * row_pitch + x * bpe;
                    let dst_off = z * slice_pitch + y * row_pitch + (cols - 1 - x) * bpe;
                    for b in 0..bpe {
                        linear_dst[dst_off + b] = tiled_src[src_off + b] ^ tag;
                    }
                }
            }
        }
        Ok(())
    }
}

fn placed_uma_tex(
    hx: &SyncStateHarness,
    desc: &D3D12ResourceDesc,
    fill_byte: u8,
    fill_len: usize,
) -> (GuestBuffer, CreatedComObject) {
    let buf = guest_buf(4096);
    assert!(buf.write_at(0, &vec![fill_byte; fill_len]));
    let obj = create_placed_tex(&hx.module, hx.dev, buf.addr(), desc);
    (buf, obj)
}

fn record_sample_draw_and_submit(
    hx: &SyncStateHarness,
    tex_handle: u64,
    live_guest_mem: bool,
) -> (Vec<RecordedGpuOp>, Vec<Vec<u8>>) {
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

    assert_eq!(execute_cmd(hx, live_guest_mem), HRESULT_S_OK);
    reset_cmd(hx);

    let mut guard = match hx.mock.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock lock poisoned: {err}"),
    };
    let ops = std::mem::take(&mut guard.submitted_ops);
    let uploads = std::mem::take(&mut guard.uploads)
        .into_iter()
        .map(|(_, _, bytes)| bytes)
        .collect();
    (ops, uploads)
}

#[test]
fn uma_linear_images_sync_once_skip_unchanged_reupload_on_mutation_and_skip_rt() {
    let hx = setup_sync_harness(true, None);

    let linear_desc = placed_tex_desc(16, 4, 61, 0x100, 0);
    assert!(is_linear_texture_layout(&linear_desc));
    assert_eq!(
        swizzle_mode_for_layout(&linear_desc),
        Some(SwizzleMode::Linear)
    );
    assert_eq!(
        swizzle_mode_for_layout(&placed_tex_desc(16, 4, 61, 0x10F, 0)),
        None
    );
    let (linear_buf, linear_res) = placed_uma_tex(&hx, &linear_desc, 0xAB, 16);

    let (ops1, uploads1) = record_sample_draw_and_submit(&hx, linear_res.handle, true);
    assert!(matches!(
        ops1.first(),
        Some(RecordedGpuOp::CopyBufferToImage(c))
            if c.image_extent == [16, 4, 1] && c.row_length_texels == 256
    ));
    assert_eq!(
        ops1.get(1),
        Some(&RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
            src_stage: BarrierStage::Copy,
            dst_stage: BarrierStage::All,
        }))
    );
    assert!(uploads1.iter().any(|b| b.starts_with(&[0xAB; 16])));

    let (ops2, _) = record_sample_draw_and_submit(&hx, linear_res.handle, true);
    assert!(
        !ops2
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
    );

    assert!(linear_buf.write_at(0, &[0xCD; 16]));
    let (ops3, uploads3) = record_sample_draw_and_submit(&hx, linear_res.handle, true);
    assert!(matches!(
        ops3.first(),
        Some(RecordedGpuOp::CopyBufferToImage(_))
    ));
    assert!(uploads3.iter().any(|b| b.starts_with(&[0xCD; 16])));

    let rt_desc = placed_tex_desc(16, 4, 28, 0x100, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let (rt_buf, rt_res) = placed_uma_tex(&hx, &rt_desc, 0xEF, 64);
    let (rt_ops, _) = record_sample_draw_and_submit(&hx, rt_res.handle, true);
    assert!(
        !rt_ops
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
    );

    release_all(&hx.module, [rt_res, linear_res]);
    release_all(&hx.module, hx.owned);
    drop((rt_buf, linear_buf));
}

#[test]
fn uma_tiled_multi_mip_image_detiles_with_exact_pitches_and_coordinates() {
    let calc = Arc::new(RowReverseDetileCalculator::new());
    let hx = setup_sync_harness(
        true,
        Some(Arc::clone(&calc) as Arc<dyn SurfaceLayoutCalculator>),
    );

    let mut tiled_desc = placed_tex_desc(8, 4, 28, 0x119, 0);
    tiled_desc.mip_levels = 2;
    assert!(!is_linear_texture_layout(&tiled_desc));
    assert_eq!(
        swizzle_mode_for_layout(&tiled_desc),
        Some(SwizzleMode::Standard64KXor)
    );
    let tiled_buf = guest_buf(128 * 1024);
    let base_va = tiled_buf.addr().next_multiple_of(65_536);
    let Ok(base_off) = usize::try_from(base_va - tiled_buf.addr()) else {
        panic!("aligned offset overflow");
    };
    let mip0_src: Vec<u8> = (0..128)
        .map(|i| u8::try_from((i + 1) & 0xFF).unwrap_or(0))
        .collect();
    let mip1_src: Vec<u8> = (0..32)
        .map(|i| u8::try_from((i * 3 + 7) & 0xFF).unwrap_or(0))
        .collect();
    assert!(tiled_buf.write_at(base_off, &mip0_src));
    assert!(tiled_buf.write_at(base_off + 512, &mip1_src));
    let tiled_res = create_placed_tex(&hx.module, hx.dev, base_va, &tiled_desc);
    let (tiled_ops, tiled_uploads) = record_sample_draw_and_submit(&hx, tiled_res.handle, true);
    let copies: Vec<_> = tiled_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyBufferToImage(c) => Some(*c),
            _ => None,
        })
        .collect();
    assert_eq!(copies.len(), 2);
    assert_eq!(copies[0].mip_level, 0);
    assert_eq!(copies[0].image_extent, [8, 4, 1]);
    assert_eq!(copies[1].mip_level, 1);
    assert_eq!(copies[1].image_extent, [4, 2, 1]);
    assert_eq!(
        calc.calls(),
        vec![
            DetileCallRecord {
                swizzle: SwizzleMode::Standard64KXor,
                pipe_bank_xor: 0,
                subresource: 0,
                row_pitch: 32,
                slice_pitch: 128,
            },
            DetileCallRecord {
                swizzle: SwizzleMode::Standard64KXor,
                pipe_bank_xor: 0,
                subresource: 1,
                row_pitch: 16,
                slice_pitch: 32,
            },
        ]
    );
    let Some(tiled_staged) = tiled_uploads.first() else {
        panic!("expected staged tiled upload");
    };
    let Ok(mip0_off) = usize::try_from(copies[0].buffer_offset) else {
        panic!("mip0 offset overflow");
    };
    let Ok(mip1_off) = usize::try_from(copies[1].buffer_offset) else {
        panic!("mip1 offset overflow");
    };
    for row in 0..4usize {
        for col in 0..8usize {
            let src_i = row * 32 + col * 4;
            let dst_i = mip0_off + row * 32 + (7 - col) * 4;
            let expected: Vec<u8> = mip0_src[src_i..src_i + 4]
                .iter()
                .map(|b| b ^ 0x50)
                .collect();
            assert_eq!(&tiled_staged[dst_i..dst_i + 4], expected.as_slice());
        }
    }
    for row in 0..2usize {
        for col in 0..4usize {
            let src_i = row * 16 + col * 4;
            let dst_i = mip1_off + row * 16 + (3 - col) * 4;
            let expected: Vec<u8> = mip1_src[src_i..src_i + 4]
                .iter()
                .map(|b| b ^ 0x51)
                .collect();
            assert_eq!(&tiled_staged[dst_i..dst_i + 4], expected.as_slice());
        }
    }

    release_all(&hx.module, [tiled_res]);
    release_all(&hx.module, hx.owned);
    drop(tiled_buf);
}

#[test]
fn write_to_subresource_marks_image_dirty_and_uploads_full_multi_row_subresource() {
    let hx = setup_sync_harness(true, None);
    let tex = committed_resource(
        &hx.module,
        hx.dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &placed_tex_desc(32, 4, 28, 1, 0),
    );
    let row_bytes = 32 * 4;
    let mut src_pixels = vec![0u8; row_bytes * 4];
    for row in 0..4usize {
        let marker = u8::try_from(0x10 + row).unwrap_or(0);
        src_pixels[row * row_bytes..(row + 1) * row_bytes].fill(marker);
    }
    let pitch = u64::try_from(row_bytes).unwrap_or(0);
    ok_slot(
        &hx.module,
        tex,
        12,
        &[0, 0, ptr_u64(src_pixels.as_ptr()), pitch, 0],
    );

    let (ops, uploads) = record_sample_draw_and_submit(&hx, tex.handle, false);
    assert!(matches!(
        ops.first(),
        Some(RecordedGpuOp::CopyBufferToImage(c))
            if c.image_extent == [32, 4, 1] && c.row_length_texels == 64 && c.image_height_texels == 4
    ));
    let Some(staged) = uploads.first() else {
        panic!("expected staged upload buffer for WriteToSubresource image");
    };
    for row in 0..4usize {
        let marker = u8::try_from(0x10 + row).unwrap_or(0);
        let start = row * 256;
        assert_eq!(
            &staged[start..start + row_bytes],
            &vec![marker; row_bytes][..]
        );
    }
    release_all(&hx.module, [tex]);
    release_all(&hx.module, hx.owned);
}

#[test]
fn small_resource_uses_standard_4k_for_sizing_and_uma_detile_and_masks_xor_va() {
    let calc = Arc::new(RowReverseDetileCalculator::strict_tiles());
    let hx = setup_sync_harness(
        true,
        Some(Arc::clone(&calc) as Arc<dyn SurfaceLayoutCalculator>),
    );
    let store = MockPageStore::new();
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let mut small_desc = placed_tex_desc(32, 32, 28, 0, 0);
    small_desc.alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    let alloc = compute_resource_allocation_info_with_layout(&small_desc, Some(calc.as_ref()));
    assert_eq!(
        alloc.map(|a| (a.alignment, a.size_in_bytes)),
        Some((D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT, 4_096))
    );
    let small_va = 0x0000_6100_0000_1000u64;
    let small_resolved =
        resolve_surface_desc_for_resource(&small_desc, small_va, Some(calc.as_ref()));
    assert_eq!(
        small_resolved.map(|(s, va)| (s.swizzle, s.pipe_bank_xor, va)),
        Some((SwizzleMode::Standard4K, 0, small_va))
    );
    store.set_virtual_range(small_va, vec![0x22; 4_096]);
    let small_res = create_placed_tex(&hx.module, hx.dev, small_va, &small_desc);
    let (small_ops, _) = record_sample_draw_and_submit(&hx, small_res.handle, true);
    assert!(
        matches!(small_ops.first(), Some(RecordedGpuOp::CopyBufferToImage(c)) if c.image_extent == [32, 32, 1])
    );

    let xor_desc = placed_tex_desc(8, 4, 28, 0x119, 0);
    let base_va = 0x0000_6200_0001_0000u64;
    let xor_va = base_va | 0x3500;
    let xor_resolved = resolve_surface_desc_for_resource(&xor_desc, xor_va, Some(calc.as_ref()));
    assert_eq!(
        xor_resolved.map(|(s, va)| (s.swizzle, s.pipe_bank_xor, va)),
        Some((SwizzleMode::Standard64KXor, 0x35, base_va))
    );
    let mut xor_pages = vec![0u8; 65_536];
    for (idx, byte) in xor_pages.iter_mut().take(128).enumerate() {
        *byte = u8::try_from((idx + 5) & 0xFF).unwrap_or(0);
    }
    store.set_virtual_range(base_va, xor_pages);
    let xor_res = create_placed_tex(&hx.module, hx.dev, xor_va, &xor_desc);
    let (xor_ops, xor_uploads) = record_sample_draw_and_submit(&hx, xor_res.handle, true);
    assert!(
        matches!(xor_ops.first(), Some(RecordedGpuOp::CopyBufferToImage(c)) if c.image_extent == [8, 4, 1])
    );
    let expected_px = [0x21u8 ^ 0x50, 0x22 ^ 0x50, 0x23 ^ 0x50, 0x24 ^ 0x50];
    assert!(xor_uploads.iter().any(|b| b.starts_with(&expected_px)));
    let calls: Vec<_> = calc
        .calls()
        .into_iter()
        .map(|c| (c.swizzle, c.pipe_bank_xor, c.row_pitch, c.slice_pitch))
        .collect();
    assert_eq!(
        calls,
        vec![
            (SwizzleMode::Standard4K, 0, 128, 4_096),
            (SwizzleMode::Standard64KXor, 0x35, 32, 128)
        ]
    );

    release_all(&hx.module, [xor_res, small_res]);
    release_all(&hx.module, hx.owned);
}
