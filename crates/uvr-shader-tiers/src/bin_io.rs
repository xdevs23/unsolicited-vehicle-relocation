// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_gfx_core::{ContentDigest, DrawVariantKey, GfxError, PixelFormat, PrimitiveTopology};
use uvr_shader_core::LoweringTarget;

use crate::disk_cache::{CacheDecodeFailure, DIGEST_LEN, cache_serialization_err};

pub(crate) struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[must_use]
    pub(crate) fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    pub(crate) fn write_u8(&mut self, value: u8) {
        self.buf.push(value);
    }

    pub(crate) fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    pub(crate) fn write_u16(&mut self, value: u16) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_i32(&mut self, value: i32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_u64(&mut self, value: u64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_len(&mut self, len: usize) -> Result<(), GfxError> {
        let len_u32 = u32::try_from(len).map_err(|_| cache_serialization_err())?;
        self.write_u32(len_u32);
        Ok(())
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), GfxError> {
        self.write_len(bytes.len())?;
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    pub(crate) fn write_str(&mut self, text: &str) -> Result<(), GfxError> {
        self.write_bytes(text.as_bytes())
    }

    pub(crate) fn write_digest(&mut self, digest: ContentDigest) {
        self.buf.extend_from_slice(digest.as_bytes());
    }

    pub(crate) fn write_opt_u32(&mut self, value: Option<u32>) {
        match value {
            Some(v) => {
                self.write_u8(1);
                self.write_u32(v);
            }
            None => self.write_u8(0),
        }
    }
}

pub(crate) struct BinReader<'a> {
    slice: &'a [u8],
}

impl<'a> BinReader<'a> {
    #[must_use]
    pub(crate) const fn new(slice: &'a [u8]) -> Self {
        Self { slice }
    }

    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.slice.is_empty()
    }

    pub(crate) fn read_exact(&mut self, len: usize) -> Result<&'a [u8], CacheDecodeFailure> {
        let Some((head, tail)) = self.slice.split_at_checked(len) else {
            return Err(CacheDecodeFailure::PayloadMalformed);
        };
        self.slice = tail;
        Ok(head)
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8, CacheDecodeFailure> {
        Ok(self.read_exact(1)?[0])
    }

    pub(crate) fn read_bool(&mut self) -> Result<bool, CacheDecodeFailure> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CacheDecodeFailure::PayloadMalformed),
        }
    }

    pub(crate) fn read_u16(&mut self) -> Result<u16, CacheDecodeFailure> {
        let bytes: [u8; size_of::<u16>()] = self
            .read_exact(size_of::<u16>())?
            .try_into()
            .map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
        Ok(u16::from_le_bytes(bytes))
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32, CacheDecodeFailure> {
        let bytes: [u8; size_of::<u32>()] = self
            .read_exact(size_of::<u32>())?
            .try_into()
            .map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub(crate) fn read_i32(&mut self) -> Result<i32, CacheDecodeFailure> {
        let bytes: [u8; size_of::<i32>()] = self
            .read_exact(size_of::<i32>())?
            .try_into()
            .map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
        Ok(i32::from_le_bytes(bytes))
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64, CacheDecodeFailure> {
        let bytes: [u8; size_of::<u64>()] = self
            .read_exact(size_of::<u64>())?
            .try_into()
            .map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
        Ok(u64::from_le_bytes(bytes))
    }

    pub(crate) fn read_len(&mut self) -> Result<usize, CacheDecodeFailure> {
        let count =
            usize::try_from(self.read_u32()?).map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
        if count > self.slice.len() {
            return Err(CacheDecodeFailure::PayloadMalformed);
        }
        Ok(count)
    }

    pub(crate) fn read_bytes(&mut self) -> Result<Vec<u8>, CacheDecodeFailure> {
        let len = self.read_len()?;
        Ok(self.read_exact(len)?.to_vec())
    }

    pub(crate) fn read_str(&mut self) -> Result<String, CacheDecodeFailure> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes).map_err(|_| CacheDecodeFailure::PayloadMalformed)
    }

    pub(crate) fn read_digest(&mut self) -> Result<ContentDigest, CacheDecodeFailure> {
        let bytes: [u8; DIGEST_LEN] = self
            .read_exact(DIGEST_LEN)?
            .try_into()
            .map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
        Ok(ContentDigest::from_bytes(bytes))
    }

    pub(crate) fn read_opt_u32(&mut self) -> Result<Option<u32>, CacheDecodeFailure> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_u32()?)),
            _ => Err(CacheDecodeFailure::PayloadMalformed),
        }
    }
}

pub(crate) fn encode_draw_variant(
    w: &mut BinWriter,
    variant: &DrawVariantKey,
) -> Result<(), GfxError> {
    let (topo_kind, topo_count) = variant.primitive_topology.tag();
    w.write_u8(topo_kind);
    w.write_u8(topo_count);
    w.write_len(variant.vertex_strides.len())?;
    for &stride in &variant.vertex_strides {
        w.write_u32(stride);
    }
    w.write_u16(variant.index_format.tag());
    w.write_len(variant.bound_rtv_formats.len())?;
    for &fmt in &variant.bound_rtv_formats {
        w.write_u16(fmt.tag());
    }
    w.write_u16(variant.bound_dsv_format.tag());
    Ok(())
}

pub(crate) fn decode_draw_variant(
    r: &mut BinReader<'_>,
) -> Result<DrawVariantKey, CacheDecodeFailure> {
    let topo_kind = r.read_u8()?;
    let topo_count = r.read_u8()?;
    let primitive_topology = PrimitiveTopology::from_tag(topo_kind, topo_count)
        .ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let stride_count = r.read_len()?;
    let mut vertex_strides = Vec::new();
    for _ in 0..stride_count {
        vertex_strides.push(r.read_u32()?);
    }
    let index_format =
        PixelFormat::from_tag(r.read_u16()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let rtv_count = r.read_len()?;
    let mut bound_rtv_formats = Vec::new();
    for _ in 0..rtv_count {
        bound_rtv_formats.push(
            PixelFormat::from_tag(r.read_u16()?).ok_or(CacheDecodeFailure::PayloadMalformed)?,
        );
    }
    let bound_dsv_format =
        PixelFormat::from_tag(r.read_u16()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    Ok(DrawVariantKey {
        primitive_topology,
        vertex_strides,
        index_format,
        bound_rtv_formats,
        bound_dsv_format,
    })
}

#[must_use]
pub fn lowering_target_fingerprint(target: &LoweringTarget) -> ContentDigest {
    let LoweringTarget {
        subgroup_size,
        subgroup_min_size,
        subgroup_max_size,
        max_compute_workgroup_subgroups,
        max_compute_shared_memory_bytes,
        max_uniform_buffer_bytes,
        subgroup_supported_stages,
        subgroup_required_size_stages,
        subgroup_quad_operations_in_all_stages,
        subgroup_operations,
        subgroup_controls,
        features,
    } = *target;
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-lowering-target-v1");
    h = h.update(&subgroup_size.to_le_bytes());
    for opt in [
        subgroup_min_size,
        subgroup_max_size,
        max_compute_workgroup_subgroups,
    ] {
        match opt {
            Some(v) => {
                h = h.update(&[1]).update(&v.to_le_bytes());
            }
            None => {
                h = h.update(&[0]);
            }
        }
    }
    h = h
        .update(&max_compute_shared_memory_bytes.to_le_bytes())
        .update(&max_uniform_buffer_bytes.to_le_bytes())
        .update(&subgroup_supported_stages.bits().to_le_bytes())
        .update(&subgroup_required_size_stages.bits().to_le_bytes())
        .update(&[u8::from(subgroup_quad_operations_in_all_stages)])
        .update(&subgroup_operations.bits().to_le_bytes())
        .update(&subgroup_controls.bits().to_le_bytes())
        .update(&features.bits().to_le_bytes());
    ContentDigest::from_bytes(*h.finalize().as_bytes())
}
