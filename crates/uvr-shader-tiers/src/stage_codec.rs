// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{
    CompareOp, CompiledShaderStage, ContentDigest, GfxError, ImageComponentType, ImageViewKind,
    SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter, ShaderStage,
};
use uvr_shader_core::{
    BindingCount, RectListVaryingDesc, ResourceBinding, ResourceKind, ScalarType,
    VertexInputSemantic,
};

use crate::bin_io::{BinReader, BinWriter};
use crate::compile::CompiledStageEntry;
use crate::disk_cache::CacheDecodeFailure;

const fn sampler_filter_tag(filter: SamplerFilter) -> u8 {
    match filter {
        SamplerFilter::Nearest => 0,
        SamplerFilter::Linear => 1,
    }
}

const fn sampler_filter_from_tag(tag: u8) -> Option<SamplerFilter> {
    match tag {
        0 => Some(SamplerFilter::Nearest),
        1 => Some(SamplerFilter::Linear),
        _ => None,
    }
}

const fn sampler_address_tag(mode: SamplerAddressMode) -> u8 {
    match mode {
        SamplerAddressMode::Repeat => 0,
        SamplerAddressMode::MirroredRepeat => 1,
        SamplerAddressMode::ClampToEdge => 2,
        SamplerAddressMode::ClampToBorder => 3,
        SamplerAddressMode::MirrorClampToEdge => 4,
    }
}

const fn sampler_address_from_tag(tag: u8) -> Option<SamplerAddressMode> {
    match tag {
        0 => Some(SamplerAddressMode::Repeat),
        1 => Some(SamplerAddressMode::MirroredRepeat),
        2 => Some(SamplerAddressMode::ClampToEdge),
        3 => Some(SamplerAddressMode::ClampToBorder),
        4 => Some(SamplerAddressMode::MirrorClampToEdge),
        _ => None,
    }
}

const fn sampler_border_tag(color: SamplerBorderColor) -> u8 {
    match color {
        SamplerBorderColor::TransparentBlack => 0,
        SamplerBorderColor::OpaqueBlack => 1,
        SamplerBorderColor::OpaqueWhite => 2,
    }
}

const fn sampler_border_from_tag(tag: u8) -> Option<SamplerBorderColor> {
    match tag {
        0 => Some(SamplerBorderColor::TransparentBlack),
        1 => Some(SamplerBorderColor::OpaqueBlack),
        2 => Some(SamplerBorderColor::OpaqueWhite),
        _ => None,
    }
}

const fn image_component_tag(component: ImageComponentType) -> u8 {
    match component {
        ImageComponentType::Float => 1,
        ImageComponentType::Uint => 2,
        ImageComponentType::Sint => 3,
        ImageComponentType::DepthCompare => 4,
        ImageComponentType::AtomicUint => 5,
        ImageComponentType::AtomicUint64 => 6,
    }
}

const fn image_component_from_tag(tag: u8) -> Option<ImageComponentType> {
    match tag {
        1 => Some(ImageComponentType::Float),
        2 => Some(ImageComponentType::Uint),
        3 => Some(ImageComponentType::Sint),
        4 => Some(ImageComponentType::DepthCompare),
        5 => Some(ImageComponentType::AtomicUint),
        6 => Some(ImageComponentType::AtomicUint64),
        _ => None,
    }
}

const fn image_view_tag(kind: ImageViewKind) -> u8 {
    match kind {
        ImageViewKind::Dim1D => 1,
        ImageViewKind::Dim1DArray => 2,
        ImageViewKind::Dim2D => 3,
        ImageViewKind::Dim2DArray => 4,
        ImageViewKind::Dim2DMs => 5,
        ImageViewKind::Dim2DArrayMs => 6,
        ImageViewKind::Dim3D => 7,
        ImageViewKind::Cube => 8,
    }
}

const fn image_view_from_tag(tag: u8) -> Option<ImageViewKind> {
    match tag {
        1 => Some(ImageViewKind::Dim1D),
        2 => Some(ImageViewKind::Dim1DArray),
        3 => Some(ImageViewKind::Dim2D),
        4 => Some(ImageViewKind::Dim2DArray),
        5 => Some(ImageViewKind::Dim2DMs),
        6 => Some(ImageViewKind::Dim2DArrayMs),
        7 => Some(ImageViewKind::Dim3D),
        8 => Some(ImageViewKind::Cube),
        _ => None,
    }
}

fn write_sampler_desc(w: &mut BinWriter, desc: SamplerDesc) {
    w.write_u8(sampler_filter_tag(desc.mag_filter));
    w.write_u8(sampler_filter_tag(desc.min_filter));
    w.write_u8(sampler_filter_tag(desc.mipmap_mode));
    w.write_u8(sampler_address_tag(desc.address_u));
    w.write_u8(sampler_address_tag(desc.address_v));
    w.write_u8(sampler_address_tag(desc.address_w));
    w.write_u32(desc.mip_lod_bias_bits);
    w.write_bool(desc.anisotropy_enable);
    w.write_u8(desc.max_anisotropy);
    match desc.compare_op {
        Some(op) => {
            w.write_u8(1);
            w.write_u8(op.tag());
        }
        None => w.write_u8(0),
    }
    w.write_u32(desc.min_lod_bits);
    w.write_u32(desc.max_lod_bits);
    w.write_u8(sampler_border_tag(desc.border_color));
}

fn read_sampler_desc(r: &mut BinReader<'_>) -> Result<SamplerDesc, CacheDecodeFailure> {
    let mag_filter =
        sampler_filter_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let min_filter =
        sampler_filter_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let mipmap_mode =
        sampler_filter_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let address_u =
        sampler_address_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let address_v =
        sampler_address_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let address_w =
        sampler_address_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let mip_lod_bias_bits = r.read_u32()?;
    let anisotropy_enable = r.read_bool()?;
    let max_anisotropy = r.read_u8()?;
    let compare_op = match r.read_u8()? {
        0 => None,
        1 => Some(CompareOp::from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?),
        _ => return Err(CacheDecodeFailure::PayloadMalformed),
    };
    let min_lod_bits = r.read_u32()?;
    let max_lod_bits = r.read_u32()?;
    let border_color =
        sampler_border_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    Ok(SamplerDesc {
        mag_filter,
        min_filter,
        mipmap_mode,
        address_u,
        address_v,
        address_w,
        mip_lod_bias_bits,
        anisotropy_enable,
        max_anisotropy,
        compare_op,
        min_lod_bits,
        max_lod_bits,
        border_color,
    })
}

fn write_resource_binding(w: &mut BinWriter, binding: &ResourceBinding) {
    w.write_u32(binding.set);
    w.write_u32(binding.binding);
    match binding.kind {
        ResourceKind::UniformBuffer => w.write_u8(0),
        ResourceKind::RootConstants { num_32bit_values } => {
            w.write_u8(1);
            w.write_u32(num_32bit_values);
        }
        ResourceKind::SampledTexture => w.write_u8(2),
        ResourceKind::StorageTexture => w.write_u8(3),
        ResourceKind::StorageBuffer => w.write_u8(4),
        ResourceKind::Sampler => w.write_u8(5),
        ResourceKind::InlineSampler(desc) => {
            w.write_u8(6);
            write_sampler_desc(w, desc);
        }
        ResourceKind::SamplerHeap => w.write_u8(7),
        ResourceKind::GlobalVaTable => w.write_u8(8),
        ResourceKind::BufferStrideTable => w.write_u8(9),
        ResourceKind::ResourceHeapBuffers => w.write_u8(10),
        ResourceKind::ResourceHeapSampledImages => w.write_u8(11),
        ResourceKind::ResourceHeapStorageImages => w.write_u8(12),
        ResourceKind::ResourceHeapStrideTable => w.write_u8(13),
    }
    match binding.count {
        BindingCount::Fixed(n) => {
            w.write_u8(0);
            w.write_u32(n);
        }
        BindingCount::Unbounded => w.write_u8(1),
    }
}

fn read_resource_binding(r: &mut BinReader<'_>) -> Result<ResourceBinding, CacheDecodeFailure> {
    let set = r.read_u32()?;
    let binding = r.read_u32()?;
    let kind = match r.read_u8()? {
        0 => ResourceKind::UniformBuffer,
        1 => ResourceKind::RootConstants {
            num_32bit_values: r.read_u32()?,
        },
        2 => ResourceKind::SampledTexture,
        3 => ResourceKind::StorageTexture,
        4 => ResourceKind::StorageBuffer,
        5 => ResourceKind::Sampler,
        6 => ResourceKind::InlineSampler(read_sampler_desc(r)?),
        7 => ResourceKind::SamplerHeap,
        8 => ResourceKind::GlobalVaTable,
        9 => ResourceKind::BufferStrideTable,
        10 => ResourceKind::ResourceHeapBuffers,
        11 => ResourceKind::ResourceHeapSampledImages,
        12 => ResourceKind::ResourceHeapStorageImages,
        13 => ResourceKind::ResourceHeapStrideTable,
        _ => return Err(CacheDecodeFailure::PayloadMalformed),
    };
    let count = match r.read_u8()? {
        0 => BindingCount::Fixed(r.read_u32()?),
        1 => BindingCount::Unbounded,
        _ => return Err(CacheDecodeFailure::PayloadMalformed),
    };
    Ok(ResourceBinding {
        set,
        binding,
        kind,
        count,
    })
}

pub(crate) fn encode_pre_remap_bindings(
    w: &mut BinWriter,
    entries: &[(ContentDigest, Vec<ResourceBinding>)],
) -> Result<(), GfxError> {
    w.write_len(entries.len())?;
    for (stage_key, bindings) in entries {
        w.write_digest(*stage_key);
        w.write_len(bindings.len())?;
        for binding in bindings {
            write_resource_binding(w, binding);
        }
    }
    Ok(())
}

pub(crate) fn decode_pre_remap_bindings(
    r: &mut BinReader<'_>,
) -> Result<Vec<(ContentDigest, Vec<ResourceBinding>)>, CacheDecodeFailure> {
    let entry_count = r.read_len()?;
    let mut entries = Vec::new();
    for _ in 0..entry_count {
        let stage_key = r.read_digest()?;
        let binding_count = r.read_len()?;
        let mut bindings = Vec::new();
        for _ in 0..binding_count {
            bindings.push(read_resource_binding(r)?);
        }
        entries.push((stage_key, bindings));
    }
    Ok(entries)
}

const fn varying_scalar_tag(scalar: ScalarType) -> u8 {
    match scalar {
        ScalarType::U16 | ScalarType::U32 => 1,
        ScalarType::I16 | ScalarType::I32 => 2,
        _ => 0,
    }
}

const fn varying_scalar_from_tag(tag: u8) -> Option<ScalarType> {
    match tag {
        0 => Some(ScalarType::F32),
        1 => Some(ScalarType::U32),
        2 => Some(ScalarType::I32),
        _ => None,
    }
}

pub(crate) fn encode_compiled_stage(
    w: &mut BinWriter,
    entry: &CompiledStageEntry,
) -> Result<(), GfxError> {
    w.write_u8(entry.stage.stage.rank());
    w.write_len(entry.stage.spirv_words.len())?;
    for &word in &entry.stage.spirv_words {
        w.write_u32(word);
    }
    w.write_str(&entry.stage.entry_point)?;
    w.write_opt_u32(entry.stage.required_subgroup_size);
    w.write_bool(entry.stage.require_full_subgroups);
    w.write_len(entry.bindings.len())?;
    for binding in &entry.bindings {
        write_resource_binding(w, binding);
    }
    w.write_u32(entry.root_push_constant_bytes);
    w.write_len(entry.image_component_types.len())?;
    for (&(set, binding), &component) in &entry.image_component_types {
        w.write_u32(set);
        w.write_u32(binding);
        w.write_u8(image_component_tag(component));
    }
    w.write_len(entry.image_view_kinds.len())?;
    for (&(set, binding), &view_kind) in &entry.image_view_kinds {
        w.write_u32(set);
        w.write_u32(binding);
        w.write_u8(image_view_tag(view_kind));
    }
    w.write_len(entry.vertex_inputs.len())?;
    for vi in &entry.vertex_inputs {
        w.write_str(&vi.semantic_name)?;
        w.write_u32(vi.semantic_index);
        w.write_u32(vi.register);
    }
    w.write_len(entry.vs_outputs.len())?;
    for out in &entry.vs_outputs {
        w.write_u32(out.location);
        w.write_u8(varying_scalar_tag(out.scalar));
        w.write_bool(out.flat);
    }
    w.write_len(entry.ps_flat_inputs.len())?;
    for &loc in &entry.ps_flat_inputs {
        w.write_u32(loc);
    }
    for dim in entry.workgroup_size {
        w.write_u32(dim);
    }
    w.write_bool(entry.uses_heap_guest_address);
    Ok(())
}

pub(crate) fn decode_compiled_stage(
    r: &mut BinReader<'_>,
) -> Result<CompiledStageEntry, CacheDecodeFailure> {
    let stage = ShaderStage::from_rank(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let word_count = r.read_len()?;
    let mut spirv_words = Vec::new();
    for _ in 0..word_count {
        spirv_words.push(r.read_u32()?);
    }
    let entry_point = r.read_str()?;
    let required_subgroup_size = r.read_opt_u32()?;
    let require_full_subgroups = r.read_bool()?;
    let binding_count = r.read_len()?;
    let mut bindings = Vec::new();
    for _ in 0..binding_count {
        bindings.push(read_resource_binding(r)?);
    }
    let root_push_constant_bytes = r.read_u32()?;
    let comp_count = r.read_len()?;
    let mut image_component_types = BTreeMap::new();
    for _ in 0..comp_count {
        let set = r.read_u32()?;
        let binding = r.read_u32()?;
        let component =
            image_component_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
        image_component_types.extend([((set, binding), component)]);
    }
    let view_count = r.read_len()?;
    let mut image_view_kinds = BTreeMap::new();
    for _ in 0..view_count {
        let set = r.read_u32()?;
        let binding = r.read_u32()?;
        let view_kind =
            image_view_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
        image_view_kinds.extend([((set, binding), view_kind)]);
    }
    let vi_count = r.read_len()?;
    let mut vertex_inputs = Vec::new();
    for _ in 0..vi_count {
        vertex_inputs.push(VertexInputSemantic {
            semantic_name: r.read_str()?,
            semantic_index: r.read_u32()?,
            register: r.read_u32()?,
        });
    }
    let vs_out_count = r.read_len()?;
    let mut vs_outputs = Vec::new();
    for _ in 0..vs_out_count {
        let location = r.read_u32()?;
        let scalar =
            varying_scalar_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
        let flat = r.read_bool()?;
        vs_outputs.push(RectListVaryingDesc {
            location,
            scalar,
            flat,
        });
    }
    let ps_flat_count = r.read_len()?;
    let mut ps_flat_inputs = Vec::new();
    for _ in 0..ps_flat_count {
        ps_flat_inputs.push(r.read_u32()?);
    }
    let workgroup_size = [r.read_u32()?, r.read_u32()?, r.read_u32()?];
    let uses_heap_guest_address = r.read_bool()?;
    Ok(CompiledStageEntry {
        stage: CompiledShaderStage {
            stage,
            spirv_words,
            entry_point,
            required_subgroup_size,
            require_full_subgroups,
        },
        bindings,
        root_push_constant_bytes,
        image_component_types,
        image_view_kinds,
        vertex_inputs,
        vs_outputs,
        ps_flat_inputs,
        workgroup_size,
        uses_heap_guest_address,
    })
}
