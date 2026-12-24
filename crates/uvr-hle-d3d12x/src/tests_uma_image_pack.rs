// SPDX-License-Identifier: MIT

use std::num::{NonZeroU64, NonZeroUsize};

use uvr_actor::{ConsistentCell, default_parallelism};
use uvr_gfx_core::ImageHandle;
use uvr_runtime_core::{
    LinearSubresourcePitch, RuntimeError, SurfaceDesc, SurfaceLayout, SurfaceLayoutCalculator,
};

use crate::abi::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12ResourceDesc, DxgiSampleDesc};
use crate::tests_uma_image_background::pack_all;
use crate::uma_image_sync::{ImageSourceInput, UmaImageCandidate};

struct DeterministicXorDetiler {
    recorded_workers: ConsistentCell<Vec<(u32, usize)>>,
    fail_on_width: Option<u32>,
    fail_on_subresource: Option<u32>,
}

impl DeterministicXorDetiler {
    fn new() -> Self {
        Self {
            recorded_workers: ConsistentCell::new(Vec::new()),
            fail_on_width: None,
            fail_on_subresource: None,
        }
    }

    fn failing(width: u32, subresource: u32) -> Self {
        Self {
            recorded_workers: ConsistentCell::new(Vec::new()),
            fail_on_width: Some(width),
            fail_on_subresource: Some(subresource),
        }
    }

    fn recorded_calls(&self) -> Vec<(u32, usize)> {
        (*self.recorded_workers.read()).clone()
    }

    fn subresource_tag(subresource: u32) -> u8 {
        subresource.wrapping_mul(29).wrapping_add(17).to_le_bytes()[0]
    }

    fn subresource_src_offset(subresource: u32, len: usize) -> usize {
        must_usize(u64::from(subresource)) * len.min(4096)
    }
}

fn must_usize(value: u64) -> usize {
    match usize::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("u64 {value} does not fit in usize: {err}"),
    }
}

fn must_u64(value: usize) -> u64 {
    match u64::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("usize {value} does not fit in u64: {err}"),
    }
}

impl SurfaceLayoutCalculator for DeterministicXorDetiler {
    fn compute_layout(&self, desc: &SurfaceDesc) -> Result<SurfaceLayout, RuntimeError> {
        let row_pitch =
            u64::from(desc.width.div_ceil(desc.block_width)) * u64::from(desc.bytes_per_element);
        let slice_pitch = row_pitch * u64::from(desc.height.div_ceil(desc.block_height));
        let total_bytes = slice_pitch * u64::from(desc.array_layers.max(1)) * 2;
        Ok(SurfaceLayout {
            total_bytes: total_bytes.max(65_536),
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
        desc: &SurfaceDesc,
        subresource: u32,
        tiled_src: &[u8],
        linear_dst: &mut [u8],
        _linear_pitch: LinearSubresourcePitch,
        max_workers: NonZeroUsize,
    ) -> Result<(), RuntimeError> {
        self.recorded_workers.modify(|current| {
            let mut next = current.clone();
            next.push((subresource, max_workers.get()));
            (next, ())
        });
        if self.fail_on_width == Some(desc.width) && self.fail_on_subresource == Some(subresource) {
            return Err(RuntimeError::InvalidSurface {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            });
        }
        let tag = Self::subresource_tag(subresource);
        let base = Self::subresource_src_offset(subresource, linear_dst.len());
        for (idx, dst) in linear_dst.iter_mut().enumerate() {
            let src = tiled_src[(base + idx) % tiled_src.len()];
            *dst = src ^ tag;
        }
        Ok(())
    }
}

fn tiled_2d_desc(width: u32, height: u32, mips: u16, layers: u16) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        pad0: 0,
        alignment: 65_536,
        width: u64::from(width),
        height,
        depth_or_array_size: layers,
        mip_levels: mips,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0x119,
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

fn assert_uploads_match(
    packed: &crate::uma_image_sync::PackedUmaImages,
    staged: &[u8],
    src: &[u8],
    width: u32,
    height: u32,
    mips: u16,
    layers: u16,
) {
    assert_eq!(
        packed.uploads.len(),
        usize::from(layers) * usize::from(mips)
    );
    let mut upload_iter = packed.uploads.iter();
    for layer in 0..u32::from(layers) {
        for mip in 0..u32::from(mips) {
            let Some(upload) = upload_iter.next() else {
                panic!("missing upload for layer={layer} mip={mip}");
            };
            assert_eq!(upload.array_layer, layer);
            assert_eq!(upload.mip_level, mip);
            let mip_w = (width >> mip).max(1);
            let mip_h = (height >> mip).max(1);
            assert_eq!(upload.image_extent, [mip_w, mip_h, 1]);
            let subresource = layer * u32::from(mips) + mip;
            let len = match usize::try_from(mip_w * mip_h * 4) {
                Ok(v) => v,
                Err(err) => panic!("len overflow: {err}"),
            };
            let off = match usize::try_from(upload.buffer_offset) {
                Ok(v) => v,
                Err(err) => panic!("offset overflow: {err}"),
            };
            let tag = DeterministicXorDetiler::subresource_tag(subresource);
            let base = DeterministicXorDetiler::subresource_src_offset(subresource, len);
            let expected: Vec<u8> = (0..len)
                .map(|i| src[(base + i) % src.len()] ^ tag)
                .collect();
            assert_eq!(
                &staged[off..off + len],
                expected.as_slice(),
                "mismatch at layer={layer} mip={mip}"
            );
        }
    }
}

#[test]
fn pack_tiled_balanced_array_parallelizes_across_subresources() {
    let calc = DeterministicXorDetiler::new();
    let (width, height, mips, layers) = (128u32, 128u32, 3u16, 6u16);
    let src = pattern_bytes(512 * 1024, 0x3A);
    let candidate = UmaImageCandidate {
        resource_handle: 1,
        gpu_image: ImageHandle::new(NonZeroU64::MIN),
        desc: tiled_2d_desc(width, height, mips, layers),
        is_depth_stencil: false,
        gpu_va: 0x1000_0000,
        byte_size: must_u64(src.len()),
        cpu_image_dirty: true,
        from_resource_heap_only: false,
        budget_admitted: None,
        dirty_generation: 7,
        last_digest: None,
        last_subresource_digests: None,
        source: ImageSourceInput::PreRead(src.clone()),
    };

    let mut staged = Vec::new();
    let packed = match pack_all(&[candidate], &calc, None, &mut staged) {
        Ok(p) => p,
        Err(err) => panic!("pack_uma_image_candidates failed: {err:?}"),
    };
    assert_eq!(packed.digest_commits.len(), 1);
    assert_eq!(packed.digest_commits[0].dirty_generation, 7);
    assert_eq!(
        packed.digest_commits[0].digest,
        *blake3::hash(&src).as_bytes()
    );
    assert_uploads_match(&packed, &staged, &src, width, height, mips, layers);
    let calls = calc.recorded_calls();
    assert_eq!(calls.len(), usize::from(layers) * usize::from(mips));
    for &(_, workers) in &calls {
        assert_eq!(workers, 1);
    }
}

#[test]
fn pack_tiled_large_mip0_passes_inner_workers_to_band_detiler() {
    let calc = DeterministicXorDetiler::new();
    let (width, height, mips, layers) = (256u32, 256u32, 5u16, 1u16);
    let src = pattern_bytes(512 * 1024, 0x91);
    let candidate = UmaImageCandidate {
        resource_handle: 2,
        gpu_image: ImageHandle::new(NonZeroU64::MIN),
        desc: tiled_2d_desc(width, height, mips, layers),
        is_depth_stencil: false,
        gpu_va: 0x2000_0000,
        byte_size: must_u64(src.len()),
        cpu_image_dirty: true,
        from_resource_heap_only: false,
        budget_admitted: None,
        dirty_generation: 11,
        last_digest: None,
        last_subresource_digests: None,
        source: ImageSourceInput::PreRead(src.clone()),
    };

    let mut staged = Vec::new();
    let packed = match pack_all(&[candidate], &calc, None, &mut staged) {
        Ok(p) => p,
        Err(err) => panic!("pack_uma_image_candidates failed: {err:?}"),
    };
    assert_eq!(packed.digest_commits.len(), 1);
    assert_eq!(
        packed.digest_commits[0].digest,
        *blake3::hash(&src).as_bytes()
    );
    assert_uploads_match(&packed, &staged, &src, width, height, mips, layers);
    let expected_workers = default_parallelism().get();
    let calls = calc.recorded_calls();
    assert_eq!(calls.len(), usize::from(mips));
    for &(_, workers) in &calls {
        assert_eq!(workers, expected_workers);
    }
}

#[test]
fn pack_tiled_skips_failing_subresource_without_corrupting_other_candidates() {
    for (failing_width, failing_mips, failing_layers, fail_sub) in
        [(128u32, 3u16, 6u16, 7u32), (192u32, 4u16, 1u16, 2u32)]
    {
        let calc = DeterministicXorDetiler::failing(failing_width, fail_sub);
        let good_src = pattern_bytes(256 * 1024, 0x55);
        let bad_src = pattern_bytes(512 * 1024, 0xAA);
        let good_handle = ImageHandle::new(NonZeroU64::MIN);
        let Some(bad_id) = NonZeroU64::new(2) else {
            panic!("expected non-zero handle id");
        };
        let bad_handle = ImageHandle::new(bad_id);
        let candidates = [
            UmaImageCandidate {
                resource_handle: 3,
                gpu_image: bad_handle,
                desc: tiled_2d_desc(failing_width, failing_width, failing_mips, failing_layers),
                is_depth_stencil: false,
                gpu_va: 0x3000_0000,
                byte_size: must_u64(bad_src.len()),
                cpu_image_dirty: true,
                from_resource_heap_only: false,
                budget_admitted: None,
                dirty_generation: 3,
                last_digest: None,
                last_subresource_digests: None,
                source: ImageSourceInput::PreRead(bad_src),
            },
            UmaImageCandidate {
                resource_handle: 4,
                gpu_image: good_handle,
                desc: tiled_2d_desc(64, 64, 2, 2),
                is_depth_stencil: false,
                gpu_va: 0x4000_0000,
                byte_size: must_u64(good_src.len()),
                cpu_image_dirty: true,
                from_resource_heap_only: false,
                budget_admitted: None,
                dirty_generation: 9,
                last_digest: None,
                last_subresource_digests: None,
                source: ImageSourceInput::PreRead(good_src.clone()),
            },
        ];

        let mut staged = vec![0xCCu8; 32];
        let packed = match pack_all(&candidates, &calc, None, &mut staged) {
            Ok(p) => p,
            Err(err) => panic!("pack_uma_image_candidates failed: {err:?}"),
        };
        assert_eq!(&staged[..32], &[0xCCu8; 32]);
        assert_eq!(packed.digest_commits.len(), 1);
        assert_eq!(packed.digest_commits[0].image, good_handle);
        assert_eq!(packed.digest_commits[0].dirty_generation, 9);
        assert_uploads_match(&packed, &staged, &good_src, 64, 64, 2, 2);
    }
}
