// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, GpuFeatureFlags, InputElementSummary, PipelineStateDescriptor, PixelFormat,
    PrimitiveTopology, RecordedGpuOp,
};
use uvr_runtime_core::PhysicalPageStore;

use crate::error::D3D12XError;
use crate::state::{BufferSource, ObjectTables, RecordedCmdOp};
use crate::uma_mirror::UmaStagingView;
use crate::uma_read::{append_aligned_uma_slice, read_live_uma_bytes};

pub(crate) fn resolve_rectlist_draw(
    tables: &ObjectTables,
    dev_handle: u64,
    uma_staging: Option<UmaStagingView<'_>>,
    op_index: usize,
    mut draw_cmd: RecordedGpuOp,
) -> (Option<(BufferHandle, u64)>, RecordedGpuOp) {
    let has_gs = tables
        .devices
        .get(&dev_handle)
        .and_then(|d| d.gpu_device.as_ref())
        .is_some_and(|g| {
            g.capabilities()
                .features
                .contains(GpuFeatureFlags::GEOMETRY_SHADER)
        });
    let slot0_override = if !has_gs
        && let RecordedGpuOp::Draw(draw) = &mut draw_cmd
        && let Some(staging) = uma_staging.and_then(|s| s.resolve_rectlist(op_index))
        && let Some(count) = draw.vertex_count.checked_mul(2)
    {
        draw.vertex_count = count;
        draw.first_vertex = 0;
        Some(staging)
    } else {
        None
    };
    (slot0_override, draw_cmd)
}

const fn float32_lane_count(format: PixelFormat) -> usize {
    match format {
        PixelFormat::R32Float => 1,
        PixelFormat::Rg32Float => 2,
        PixelFormat::Rgb32Float => 3,
        PixelFormat::Rgba32Float => 4,
        _ => 0,
    }
}

fn collect_slot0_float32_offsets(
    input_elements: &[InputElementSummary],
    stride: usize,
) -> Vec<usize> {
    let mut cursor = 0u32;
    let mut offsets = Vec::new();
    for elem in input_elements {
        if elem.input_slot != 0 || elem.per_instance {
            continue;
        }
        let elem_size = elem.format.byte_size().unwrap_or(0);
        let base_off = elem.aligned_byte_offset.unwrap_or(cursor);
        cursor = cursor.max(base_off.saturating_add(elem_size));
        let lanes = float32_lane_count(elem.format);
        let Ok(base_usize) = usize::try_from(base_off) else {
            continue;
        };
        for lane in 0..lanes {
            let Some(lane_off) = lane.checked_mul(4).and_then(|o| base_usize.checked_add(o)) else {
                break;
            };
            let Some(lane_end) = lane_off.checked_add(4) else {
                break;
            };
            if lane_end <= stride {
                offsets.push(lane_off);
            }
        }
    }
    offsets
}

#[must_use]
pub(crate) fn expand_rectlist_vertices(
    src: &[u8],
    stride: usize,
    input_elements: &[InputElementSummary],
) -> Option<Vec<u8>> {
    if stride == 0 || input_elements.is_empty() {
        return None;
    }
    let rect_bytes = stride.checked_mul(3)?;
    if src.len() < rect_bytes || !src.len().is_multiple_of(rect_bytes) {
        return None;
    }
    let out_len = src.len().checked_mul(2)?;
    let float_offsets = collect_slot0_float32_offsets(input_elements, stride);
    let mut out = Vec::with_capacity(out_len);
    let mut v3 = vec![0u8; stride];

    for rect in src.chunks_exact(rect_bytes) {
        let v0 = rect.get(..stride)?;
        let v1 = rect.get(stride..stride * 2)?;
        let v2 = rect.get(stride * 2..rect_bytes)?;
        v3.copy_from_slice(v0);
        for &off in &float_offsets {
            let b0 = <[u8; 4]>::try_from(v0.get(off..off + 4)?).ok()?;
            let b1 = <[u8; 4]>::try_from(v1.get(off..off + 4)?).ok()?;
            let b2 = <[u8; 4]>::try_from(v2.get(off..off + 4)?).ok()?;
            let val = f32::from_le_bytes(b0) + f32::from_le_bytes(b2) - f32::from_le_bytes(b1);
            v3.get_mut(off..off + 4)?
                .copy_from_slice(&val.to_le_bytes());
        }
        out.extend_from_slice(v0);
        out.extend_from_slice(v1);
        out.extend_from_slice(v2);
        out.extend_from_slice(v0);
        out.extend_from_slice(v2);
        out.extend_from_slice(&v3);
    }

    Some(out)
}

enum RectlistSource {
    PreRead(Vec<u8>),
    LiveUma { addr: u64, len: usize },
}

pub(crate) struct RectlistCandidate {
    op_index: usize,
    stride: usize,
    pso_descriptor: Arc<PipelineStateDescriptor>,
    source: RectlistSource,
}

fn snapshot_rectlist_source(
    tables: &ObjectTables,
    source: BufferSource,
    byte_offset: u64,
    byte_len: u64,
    live_guest_mem: bool,
) -> Option<RectlistSource> {
    let len = usize::try_from(byte_len).ok()?;
    if len == 0 {
        return None;
    }
    match source {
        BufferSource::RawUma { gpu_va, size } => {
            if gpu_va == 0
                || byte_offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > size)
            {
                return None;
            }
            let addr = gpu_va.checked_add(byte_offset)?;
            Some(RectlistSource::LiveUma { addr, len })
        }
        BufferSource::Resource { handle, offset } => {
            let res = tables.resources.get(&handle)?;
            let total_offset = offset.checked_add(byte_offset)?;
            if let Some(backing) = res.cpu_backing.as_ref() {
                let off_usize = usize::try_from(total_offset).ok()?;
                return backing.read_at(off_usize, len).map(RectlistSource::PreRead);
            }
            if live_guest_mem && res.is_uma_backed && res.gpu_va != 0 {
                if total_offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > res.byte_size)
                {
                    return None;
                }
                let addr = res.gpu_va.checked_add(total_offset)?;
                return Some(RectlistSource::LiveUma { addr, len });
            }
            None
        }
    }
}

pub(crate) fn snapshot_rectlist_draws(
    tables: &ObjectTables,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> Vec<RectlistCandidate> {
    let mut candidates = Vec::new();
    for (op_index, op) in recorded_ops.iter().enumerate() {
        let RecordedCmdOp::Draw {
            state,
            vertex_count,
            first_vertex,
            ..
        } = op
        else {
            continue;
        };
        if state.variant.primitive_topology != PrimitiveTopology::RectList
            || *vertex_count < 3
            || !vertex_count.is_multiple_of(3)
        {
            continue;
        }
        let Some(Some(vb)) = state.vertex_buffers.first() else {
            continue;
        };
        if vb.stride == 0 || state.pso_descriptor.input_elements.is_empty() {
            continue;
        }
        let (Some(byte_offset), Some(byte_len), Ok(stride)) = (
            u64::from(*first_vertex).checked_mul(u64::from(vb.stride)),
            u64::from(*vertex_count).checked_mul(u64::from(vb.stride)),
            usize::try_from(vb.stride),
        ) else {
            continue;
        };
        if let Some(source) =
            snapshot_rectlist_source(tables, vb.source, byte_offset, byte_len, live_guest_mem)
        {
            candidates.push(RectlistCandidate {
                op_index,
                stride,
                pso_descriptor: Arc::clone(&state.pso_descriptor),
                source,
            });
        }
    }
    candidates
}

pub(crate) fn pack_rectlist_candidates(
    candidates: Vec<RectlistCandidate>,
    entry_align: usize,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<HashMap<usize, u64>, D3D12XError> {
    let mut rectlist_draws = HashMap::new();
    for cand in candidates {
        let src_bytes = match cand.source {
            RectlistSource::PreRead(pre) => pre,
            RectlistSource::LiveUma { addr, len } => {
                let Some(live) = read_live_uma_bytes(addr, len, page_store)? else {
                    continue;
                };
                live
            }
        };
        let Some(expanded) = expand_rectlist_vertices(
            &src_bytes,
            cand.stride,
            cand.pso_descriptor.input_elements.as_slice(),
        ) else {
            continue;
        };
        let Ok(offset_u64) = append_aligned_uma_slice(bytes, entry_align, &expanded) else {
            break;
        };
        rectlist_draws.extend([(cand.op_index, offset_u64)]);
    }
    Ok(rectlist_draws)
}

#[cfg(test)]
mod tests {
    use uvr_gfx_core::{InputElementSummary, PixelFormat};

    use crate::rectlist::expand_rectlist_vertices;

    fn pack_vertex(pos: [f32; 2], color: [u8; 4], uv: [f32; 2]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(20);
        bytes.extend_from_slice(&pos[0].to_le_bytes());
        bytes.extend_from_slice(&pos[1].to_le_bytes());
        bytes.extend_from_slice(&color);
        bytes.extend_from_slice(&uv[0].to_le_bytes());
        bytes.extend_from_slice(&uv[1].to_le_bytes());
        bytes
    }

    fn read_f32(slice: &[u8]) -> f32 {
        match <[u8; 4]>::try_from(slice) {
            Ok(bytes) => f32::from_le_bytes(bytes),
            Err(err) => panic!("expected 4-byte f32 slice: {err}"),
        }
    }

    fn elem(semantic: &str, format: PixelFormat) -> InputElementSummary {
        InputElementSummary {
            semantic_name: String::from(semantic),
            semantic_index: 0,
            format,
            input_slot: 0,
            aligned_byte_offset: None,
            per_instance: false,
            instance_step_rate: 0,
            shader_location: None,
        }
    }

    #[test]
    fn expands_three_vertex_rect_into_six_vertex_quad() {
        let elems = [
            elem("POSITION", PixelFormat::Rg32Float),
            elem("COLOR", PixelFormat::Rgba8Unorm),
            elem("TEXCOORD", PixelFormat::Rg32Float),
        ];

        let color0 = [0x11, 0x22, 0x33, 0xFF];
        let v0 = pack_vertex([0.0, 0.0], color0, [0.0, 0.0]);
        let v1 = pack_vertex([0.0, 2160.0], [0x44, 0x55, 0x66, 0xFF], [0.0, 1.0]);
        let v2 = pack_vertex([3840.0, 2160.0], [0x77, 0x88, 0x99, 0xFF], [1.0, 1.0]);
        let src = [v0.as_slice(), v1.as_slice(), v2.as_slice()].concat();

        let Some(out) = expand_rectlist_vertices(&src, 20, &elems) else {
            panic!("expected rectlist expansion");
        };
        assert_eq!(out.len(), 120);
        assert_eq!(&out[0..20], v0.as_slice());
        assert_eq!(&out[20..40], v1.as_slice());
        assert_eq!(&out[40..60], v2.as_slice());
        assert_eq!(&out[60..80], v0.as_slice());
        assert_eq!(&out[80..100], v2.as_slice());

        let v3 = &out[100..120];
        assert_eq!(read_f32(&v3[0..4]).to_bits(), 3840.0f32.to_bits());
        assert_eq!(read_f32(&v3[4..8]).to_bits(), 0.0f32.to_bits());
        assert_eq!(&v3[8..12], &color0);
        assert_eq!(read_f32(&v3[12..16]).to_bits(), 1.0f32.to_bits());
        assert_eq!(read_f32(&v3[16..20]).to_bits(), 0.0f32.to_bits());

        assert_eq!(expand_rectlist_vertices(&src, 0, &elems), None);
        assert_eq!(expand_rectlist_vertices(&src[..40], 20, &elems), None);
        assert_eq!(expand_rectlist_vertices(&src, 20, &[]), None);
    }
}
