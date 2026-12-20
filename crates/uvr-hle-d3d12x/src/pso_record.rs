// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, IndexStripCut, PipelineKind, PipelineStageMask, PipelineStateDescriptor,
    PipelineTopologyClass, RootArgumentLayout, ShaderContainerSummary, ShaderStage,
};

use crate::error::D3D12XError;
use crate::pso_abi::ParsedPipelineDesc;

const DXBC_MAGIC: &[u8; 4] = b"DXBC";
const PSO_HASH_DOMAIN: &[u8] = b"uvr-pso-v1";

#[derive(Debug, Clone)]
pub struct StoredShaderBytecode {
    pub summary: ShaderContainerSummary,
    pub bytes: Arc<[u8]>,
}

#[derive(Default)]
pub(crate) struct ShaderBytecodeStore {
    pub(crate) entries: HashMap<ContentDigest, StoredShaderBytecode>,
}

impl ShaderBytecodeStore {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    pub(crate) fn insert(&mut self, bytes: Vec<u8>) -> Result<ShaderContainerSummary, D3D12XError> {
        let digest = blake3_digest(&bytes);
        match self.entries.entry(digest) {
            Entry::Occupied(occupied) => {
                let existing = occupied.get();
                if existing.bytes.as_ref() != bytes.as_slice() {
                    eprintln!("uvr-hle-d3d12x: shader bytecode mismatch for digest {digest}");
                }
                Ok(existing.summary.clone())
            }
            Entry::Vacant(vacant) => {
                let byte_len =
                    u64::try_from(bytes.len()).map_err(|_| D3D12XError::InvalidArgument)?;
                let part_fourccs = scan_shader_container_fourccs(&bytes).unwrap_or_default();
                let summary = ShaderContainerSummary {
                    digest,
                    byte_len,
                    part_fourccs,
                };
                let stored = vacant.insert(StoredShaderBytecode {
                    summary,
                    bytes: Arc::from(bytes),
                });
                Ok(stored.summary.clone())
            }
        }
    }
}

#[must_use]
pub(crate) fn blake3_digest(bytes: &[u8]) -> ContentDigest {
    ContentDigest::from_bytes(*blake3::hash(bytes).as_bytes())
}

#[must_use]
pub(crate) fn scan_shader_container_fourccs(bytes: &[u8]) -> Option<Vec<[u8; 4]>> {
    if bytes.len() < 32 || &bytes[0..4] != DXBC_MAGIC {
        return None;
    }
    let total_size = usize::try_from(u32::from_le_bytes([
        bytes[24], bytes[25], bytes[26], bytes[27],
    ]))
    .ok()?;
    if total_size < 32 || total_size > bytes.len() {
        return None;
    }
    let chunk_count = usize::try_from(u32::from_le_bytes([
        bytes[28], bytes[29], bytes[30], bytes[31],
    ]))
    .ok()?;
    let table_bytes = chunk_count.checked_mul(4)?;
    let table_end = 32usize.checked_add(table_bytes)?;
    if table_end > total_size {
        return None;
    }
    let mut fourccs = Vec::new();
    for idx in 0..chunk_count {
        let entry_off = 32usize.checked_add(idx.checked_mul(4)?)?;
        let chunk_off = usize::try_from(u32::from_le_bytes([
            bytes[entry_off],
            bytes[entry_off + 1],
            bytes[entry_off + 2],
            bytes[entry_off + 3],
        ]))
        .ok()?;
        let header_end = chunk_off.checked_add(8)?;
        if chunk_off < table_end || header_end > total_size {
            return None;
        }
        let chunk_size = usize::try_from(u32::from_le_bytes([
            bytes[chunk_off + 4],
            bytes[chunk_off + 5],
            bytes[chunk_off + 6],
            bytes[chunk_off + 7],
        ]))
        .ok()?;
        let chunk_end = header_end.checked_add(chunk_size)?;
        if chunk_end > total_size {
            return None;
        }
        fourccs.try_reserve(1).ok()?;
        fourccs.push([
            bytes[chunk_off],
            bytes[chunk_off + 1],
            bytes[chunk_off + 2],
            bytes[chunk_off + 3],
        ]);
    }
    Some(fourccs)
}

const fn kind_tag(kind: PipelineKind) -> u8 {
    match kind {
        PipelineKind::Graphics => 0,
        PipelineKind::Mesh => 1,
        PipelineKind::Compute => 2,
    }
}

const fn topology_tag(topo: PipelineTopologyClass) -> u8 {
    match topo {
        PipelineTopologyClass::Undefined => 0,
        PipelineTopologyClass::Point => 1,
        PipelineTopologyClass::Line => 2,
        PipelineTopologyClass::Triangle => 3,
        PipelineTopologyClass::Patch => 4,
    }
}

const fn strip_cut_tag(cut: IndexStripCut) -> u8 {
    match cut {
        IndexStripCut::Disabled => 0,
        IndexStripCut::Cut16 => 1,
        IndexStripCut::Cut32 => 2,
    }
}

fn feed_u64(hasher: &mut blake3::Hasher, value: u64) -> &mut blake3::Hasher {
    hasher.update(&value.to_le_bytes())
}

fn feed_len(hasher: &mut blake3::Hasher, len: usize) -> Result<&mut blake3::Hasher, D3D12XError> {
    let len_u64 = u64::try_from(len).map_err(|_| D3D12XError::InvalidArgument)?;
    Ok(feed_u64(hasher, len_u64))
}

fn feed_u16(hasher: &mut blake3::Hasher, value: u16) -> &mut blake3::Hasher {
    hasher.update(&value.to_le_bytes())
}

fn feed_u32(hasher: &mut blake3::Hasher, value: u32) -> &mut blake3::Hasher {
    hasher.update(&value.to_le_bytes())
}

fn feed_i32(hasher: &mut blake3::Hasher, value: i32) -> &mut blake3::Hasher {
    hasher.update(&value.to_le_bytes())
}

fn feed_u8(hasher: &mut blake3::Hasher, value: u8) -> &mut blake3::Hasher {
    hasher.update(&[value])
}

fn feed_bool(hasher: &mut blake3::Hasher, value: bool) -> &mut blake3::Hasher {
    feed_u8(hasher, u8::from(value))
}

fn feed_ascii_upper_str<'a>(
    hasher: &'a mut blake3::Hasher,
    text: &str,
) -> Result<&'a mut blake3::Hasher, D3D12XError> {
    let mut h = feed_len(hasher, text.len())?;
    for byte in text.bytes() {
        h = feed_u8(h, byte.to_ascii_uppercase());
    }
    Ok(h)
}

fn feed_fixed_function_state<'a>(
    mut h: &'a mut blake3::Hasher,
    parsed: &ParsedPipelineDesc,
) -> &'a mut blake3::Hasher {
    h = feed_bool(h, parsed.blend.alpha_to_coverage_enable);
    h = feed_bool(h, parsed.blend.independent_blend_enable);
    for rt in &parsed.blend.render_targets {
        h = feed_bool(h, rt.blend_enable);
        h = feed_bool(h, rt.logic_op_enable);
        h = feed_u8(h, rt.src_blend.tag());
        h = feed_u8(h, rt.dst_blend.tag());
        h = feed_u8(h, rt.blend_op.tag());
        h = feed_u8(h, rt.src_blend_alpha.tag());
        h = feed_u8(h, rt.dst_blend_alpha.tag());
        h = feed_u8(h, rt.blend_op_alpha.tag());
        h = feed_u8(h, rt.logic_op.tag());
        h = feed_u8(h, rt.write_mask);
    }

    h = feed_u8(h, parsed.rasterizer.fill_mode.tag());
    h = feed_u8(h, parsed.rasterizer.cull_mode.tag());
    h = feed_i32(h, parsed.rasterizer.depth_bias);
    h = feed_u32(h, parsed.rasterizer.depth_bias_clamp_bits);
    h = feed_u32(h, parsed.rasterizer.slope_scaled_depth_bias_bits);
    h = feed_u32(h, parsed.rasterizer.forced_sample_count);
    h = feed_u32(h, parsed.rasterizer.conservative_raster);
    h = feed_u8(h, parsed.rasterizer.flags.bits());

    h = feed_u8(h, parsed.depth_stencil.depth_func.tag());
    h = feed_u8(h, parsed.depth_stencil.stencil_read_mask);
    h = feed_u8(h, parsed.depth_stencil.stencil_write_mask);
    for face in [
        parsed.depth_stencil.front_face,
        parsed.depth_stencil.back_face,
    ] {
        h = feed_u8(h, face.fail_op.tag());
        h = feed_u8(h, face.depth_fail_op.tag());
        h = feed_u8(h, face.pass_op.tag());
        h = feed_u8(h, face.func.tag());
    }
    feed_u8(h, parsed.depth_stencil.flags.bits())
}

fn compute_pipeline_digest(
    parsed: &ParsedPipelineDesc,
    stage_digests: &[(ShaderStage, ContentDigest)],
    root_signature_digest: Option<ContentDigest>,
) -> Result<ContentDigest, D3D12XError> {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(PSO_HASH_DOMAIN);
    h = feed_u8(h, kind_tag(parsed.kind));
    h = feed_len(h, stage_digests.len())?;
    for &(stage_id, digest) in stage_digests {
        h = feed_u8(h, stage_id.rank());
        h = h.update(digest.as_bytes());
    }
    match root_signature_digest {
        Some(rs_digest) => {
            h = feed_u8(h, 1);
            h = h.update(rs_digest.as_bytes());
        }
        None => {
            h = feed_u8(h, 0);
        }
    }
    h = feed_len(h, parsed.color_formats.len())?;
    for &fmt in &parsed.color_formats {
        h = feed_u16(h, fmt.tag());
    }
    h = feed_u16(h, parsed.depth_format.tag());
    h = feed_u32(h, parsed.sample_count);
    h = feed_u32(h, parsed.sample_quality);
    h = feed_u8(h, topology_tag(parsed.topology_class));
    h = feed_u8(h, strip_cut_tag(parsed.strip_cut));

    h = feed_fixed_function_state(h, parsed);

    h = feed_len(h, parsed.input_elements.len())?;
    for elem in &parsed.input_elements {
        h = feed_ascii_upper_str(h, &elem.semantic_name)?;
        h = feed_u32(h, elem.semantic_index);
        h = feed_u16(h, elem.format.tag());
        h = feed_u32(h, elem.input_slot);
        match elem.aligned_byte_offset {
            Some(off) => {
                h = feed_u8(h, 1);
                h = feed_u32(h, off);
            }
            None => {
                h = feed_u8(h, 0);
            }
        }
        h = feed_bool(h, elem.per_instance);
        h = feed_u32(h, elem.instance_step_rate);
    }

    h = feed_len(h, parsed.stream_output.entries.len())?;
    for entry in &parsed.stream_output.entries {
        h = feed_u32(h, entry.stream);
        h = feed_ascii_upper_str(h, &entry.semantic_name)?;
        h = feed_u32(h, entry.semantic_index);
        h = feed_u8(h, entry.start_component);
        h = feed_u8(h, entry.component_count);
        h = feed_u8(h, entry.output_slot);
    }
    h = feed_len(h, parsed.stream_output.buffer_strides.len())?;
    for &stride in &parsed.stream_output.buffer_strides {
        h = feed_u32(h, stride);
    }
    h = feed_u32(h, parsed.stream_output.rasterized_stream);

    h = feed_len(h, parsed.view_instancing.locations.len())?;
    for loc in &parsed.view_instancing.locations {
        h = feed_u32(h, loc.viewport_array_index);
        h = feed_u32(h, loc.render_target_array_index);
    }
    h = feed_u32(h, parsed.view_instancing.flags);

    h = feed_u32(h, parsed.sample_mask);
    h = feed_u32(h, parsed.flags);

    Ok(ContentDigest::from_bytes(*h.finalize().as_bytes()))
}

pub(crate) fn build_pipeline_descriptor(
    mut parsed: ParsedPipelineDesc,
    root_signature_digest: Option<ContentDigest>,
    root_argument_layout: Option<RootArgumentLayout>,
    shader_store: &mut ShaderBytecodeStore,
) -> Result<PipelineStateDescriptor, D3D12XError> {
    let raw_stages = std::mem::take(&mut parsed.stage_bytecodes);
    let mut stages = PipelineStageMask::empty();
    let mut stage_digests = Vec::with_capacity(raw_stages.len());
    for (stage_id, bytes) in raw_stages {
        let summary = shader_store.insert(bytes)?;
        stages |= stage_id.to_stage_mask();
        stage_digests.push((stage_id, summary.digest));
    }
    stage_digests.sort_by_key(|(stage_id, _)| stage_id.rank());

    let pipeline_digest = compute_pipeline_digest(&parsed, &stage_digests, root_signature_digest)?;

    Ok(PipelineStateDescriptor {
        pipeline_digest,
        kind: parsed.kind,
        stages,
        stage_digests,
        root_signature_digest,
        root_argument_layout,
        color_formats: parsed.color_formats,
        depth_format: parsed.depth_format,
        sample_count: parsed.sample_count,
        sample_quality: parsed.sample_quality,
        topology_class: parsed.topology_class,
        strip_cut: parsed.strip_cut,
        blend: parsed.blend,
        rasterizer: parsed.rasterizer,
        depth_stencil: parsed.depth_stencil,
        input_elements: parsed.input_elements,
        stream_output: parsed.stream_output,
        view_instancing: parsed.view_instancing,
        sample_mask: parsed.sample_mask,
        flags: parsed.flags,
    })
}
