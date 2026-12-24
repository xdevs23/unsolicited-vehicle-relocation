// SPDX-License-Identifier: MIT

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_gfx_core::ImageHandle;
use uvr_runtime_core::{
    LinearSubresourcePitch, RuntimeError, SurfaceDesc, SurfaceLayout, SurfaceLayoutCalculator,
};

use crate::abi::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12ResourceDesc, DxgiSampleDesc};
use crate::tests_live_uma_fixture::with_readability;
use crate::tests_page_mappings::MockPageStore;
use crate::uma_image_layout::prepare_image_layouts;
use crate::uma_image_pack::pack_uma_image_candidates_prepared;
use crate::uma_image_source_read::ImagePackContext;
use crate::uma_image_stream::BackgroundImageBudget;
use crate::uma_image_sync::{ImageSourceInput, UmaImageCandidate};

struct CountingXorDetiler {
    compute_layout_calls: AtomicUsize,
}

impl CountingXorDetiler {
    fn new() -> Self {
        Self {
            compute_layout_calls: AtomicUsize::new(0),
        }
    }

    fn subresource_tag(subresource: u32) -> u8 {
        subresource.wrapping_mul(29).wrapping_add(17).to_le_bytes()[0]
    }
}

impl SurfaceLayoutCalculator for CountingXorDetiler {
    fn compute_layout(&self, desc: &SurfaceDesc) -> Result<SurfaceLayout, RuntimeError> {
        let prev = self.compute_layout_calls.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
        let row_pitch =
            u64::from(desc.width.div_ceil(desc.block_width)) * u64::from(desc.bytes_per_element);
        let slice_pitch = row_pitch * u64::from(desc.height.div_ceil(desc.block_height));
        Ok(SurfaceLayout {
            total_bytes: (slice_pitch * u64::from(desc.array_layers.max(1)) * 2).max(65_536),
            alignment: 65_536,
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
        self.detile_subresource_with_workers(
            desc,
            subresource,
            tiled_src,
            linear_dst,
            LinearSubresourcePitch {
                row_pitch: linear_row_pitch,
                slice_pitch: linear_slice_pitch,
            },
            NonZeroUsize::MIN,
        )
    }

    fn detile_subresource_with_workers(
        &self,
        _desc: &SurfaceDesc,
        subresource: u32,
        tiled_src: &[u8],
        linear_dst: &mut [u8],
        _linear_pitch: LinearSubresourcePitch,
        _max_workers: NonZeroUsize,
    ) -> Result<(), RuntimeError> {
        let tag = Self::subresource_tag(subresource);
        let base = usize::try_from(subresource).unwrap_or(0) * linear_dst.len().min(4096);
        for (idx, dst) in linear_dst.iter_mut().enumerate() {
            *dst = tiled_src[(base + idx) % tiled_src.len()] ^ tag;
        }
        Ok(())
    }
}

fn tex2d_desc(width: u32, height: u32, mips: u16, format: u32, layout: u32) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        pad0: 0,
        alignment: 65_536,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: mips,
        format,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout,
        flags: 0,
        pad1: 0,
    }
}

fn pattern_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let chunk = (state ^ (state >> 29)).to_le_bytes();
        let take = (len - out.len()).min(chunk.len());
        out.extend_from_slice(&chunk[..take]);
    }
    out
}

fn must_u64(v: usize) -> u64 {
    match u64::try_from(v) {
        Ok(x) => x,
        Err(err) => panic!("usize overflow: {err}"),
    }
}

fn must_usize(v: u64) -> usize {
    match usize::try_from(v) {
        Ok(x) => x,
        Err(err) => panic!("u64 overflow: {err}"),
    }
}

fn mk_img(raw: u64) -> ImageHandle {
    match NonZeroU64::new(raw) {
        Some(nz) => ImageHandle::new(nz),
        None => panic!("non-zero image handle"),
    }
}

fn build_mixed_candidates(
    linear_src: &[u8],
    tight_linear_src: &[u8],
    unchanged_src: &[u8],
    tiled_va: u64,
    tiled_len: usize,
) -> Vec<UmaImageCandidate> {
    let unchanged_digest = *blake3::hash(unchanged_src).as_bytes();
    vec![
        UmaImageCandidate {
            resource_handle: 10,
            gpu_image: mk_img(10),
            desc: tex2d_desc(16, 4, 1, 28, 1),
            is_depth_stencil: false,
            gpu_va: 0x1000_0000,
            byte_size: must_u64(linear_src.len()),
            cpu_image_dirty: false,
            from_resource_heap_only: false,
            budget_admitted: None,
            dirty_generation: 1,
            last_digest: None,
            last_subresource_digests: None,
            source: ImageSourceInput::PreRead(linear_src.to_vec()),
        },
        UmaImageCandidate {
            resource_handle: 11,
            gpu_image: mk_img(11),
            desc: tex2d_desc(16, 4, 1, 28, 1),
            is_depth_stencil: false,
            gpu_va: 0x1001_0000,
            byte_size: must_u64(unchanged_src.len()),
            cpu_image_dirty: false,
            from_resource_heap_only: true,
            budget_admitted: None,
            dirty_generation: 2,
            last_digest: Some(unchanged_digest),
            last_subresource_digests: None,
            source: ImageSourceInput::PreRead(unchanged_src.to_vec()),
        },
        UmaImageCandidate {
            resource_handle: 12,
            gpu_image: mk_img(12),
            desc: tex2d_desc(4, 2, 1, 6, 1),
            is_depth_stencil: false,
            gpu_va: 0x1002_0000,
            byte_size: must_u64(tight_linear_src.len()),
            cpu_image_dirty: true,
            from_resource_heap_only: false,
            budget_admitted: None,
            dirty_generation: 3,
            last_digest: None,
            last_subresource_digests: None,
            source: ImageSourceInput::PreRead(tight_linear_src.to_vec()),
        },
        UmaImageCandidate {
            resource_handle: 13,
            gpu_image: mk_img(13),
            desc: tex2d_desc(16, 8, 2, 28, 0x119),
            is_depth_stencil: false,
            gpu_va: tiled_va,
            byte_size: must_u64(tiled_len),
            cpu_image_dirty: true,
            from_resource_heap_only: false,
            budget_admitted: None,
            dirty_generation: 4,
            last_digest: None,
            last_subresource_digests: None,
            source: ImageSourceInput::LiveUma,
        },
        UmaImageCandidate {
            resource_handle: 14,
            gpu_image: mk_img(14),
            desc: tex2d_desc(16, 4, 1, 28, 1),
            is_depth_stencil: false,
            gpu_va: 0,
            byte_size: 1024,
            cpu_image_dirty: false,
            from_resource_heap_only: true,
            budget_admitted: None,
            dirty_generation: 5,
            last_digest: None,
            last_subresource_digests: None,
            source: ImageSourceInput::LiveUma,
        },
    ]
}

#[test]
fn prepare_layouts_computes_once_and_inplace_pack_matches_linear_tight_tiled_and_skips() {
    let calc = CountingXorDetiler::new();
    let store = MockPageStore::new();
    let linear_src = pattern_bytes(256 * 4, 0x11);
    let tight_linear_src = pattern_bytes(256 * 2, 0x22);
    let tiled_live_src = pattern_bytes(65_536, 0x33);
    let unchanged_src = pattern_bytes(256 * 4, 0x44);
    let tiled_va = 0x0000_5000_0001_0000u64;
    store.set_virtual_range(tiled_va, tiled_live_src.clone());
    let candidates = build_mixed_candidates(
        &linear_src,
        &tight_linear_src,
        &unchanged_src,
        tiled_va,
        tiled_live_src.len(),
    );

    let Ok(layouts) = prepare_image_layouts(&candidates, Some(&calc)) else {
        panic!("prepare_image_layouts failed");
    };
    assert_eq!(calc.compute_layout_calls.load(Ordering::Acquire), 1);

    let mut staged = vec![0xEEu8; 13];
    let budget = BackgroundImageBudget::new(u64::MAX);
    let Ok(packed) = with_readability(Some(store.as_ref()), |readability| {
        pack_uma_image_candidates_prepared(
            &candidates,
            &layouts,
            &ImagePackContext {
                layout_calc: Some(&calc),
                readability,
                background: &budget,
            },
            &mut staged,
        )
    }) else {
        panic!("pack_uma_image_candidates_prepared failed");
    };
    assert_eq!(calc.compute_layout_calls.load(Ordering::Acquire), 1);
    assert_eq!(&staged[..13], &[0xEEu8; 13]);
    assert_eq!(packed.digest_commits.len(), 3);
    assert_eq!(packed.hashed_unchanged, 1);
    assert_eq!(packed.unreadable_commits.len(), 1);
    assert_eq!(packed.unreadable_commits[0].image, mk_img(14));
    assert_eq!(packed.uploads.len(), 4);

    let u0 = packed.uploads[0];
    assert_eq!(u0.image, mk_img(10));
    assert_eq!(u0.buffer_offset, 16);
    assert_eq!(u0.row_length_texels, 64);
    assert_eq!(u0.image_height_texels, 4);
    assert_eq!(&staged[16..16 + linear_src.len()], linear_src.as_slice());

    let u1 = packed.uploads[1];
    assert_eq!(u1.image, mk_img(12));
    assert_eq!(u1.row_length_texels, 0);
    assert_eq!(u1.image_height_texels, 0);
    let u1_off = must_usize(u1.buffer_offset);
    assert_eq!(u1_off % 12, 0);
    assert_eq!(&staged[u1_off..u1_off + 48], &tight_linear_src[0..48]);
    assert_eq!(
        &staged[u1_off + 48..u1_off + 96],
        &tight_linear_src[256..304]
    );

    let u2 = packed.uploads[2];
    let u3 = packed.uploads[3];
    assert_eq!(u2.image, mk_img(13));
    assert_eq!(u3.image, mk_img(13));
    assert_eq!(u2.image_extent, [16, 8, 1]);
    assert_eq!(u3.image_extent, [8, 4, 1]);
    let u2_off = must_usize(u2.buffer_offset);
    let expected_mip0: Vec<u8> = (0..16 * 8 * 4)
        .map(|i| tiled_live_src[i] ^ CountingXorDetiler::subresource_tag(0))
        .collect();
    assert_eq!(&staged[u2_off..u2_off + 512], expected_mip0.as_slice());
}
