// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::{
    CompiledShaderStage, DrawVariantKey, GfxError, PipelineErrorKind, PipelineKind,
    PipelineStateDescriptor, PrimitiveTopology, ShaderStage,
};
use uvr_shader_core::{
    InterpolationMode, IrModule, IrOp, IrType, RectListVaryingDesc, ScalarType, ShaderStageTools,
    ValueId,
};

const fn normalize_varying_scalar(ty: IrType) -> ScalarType {
    match ty {
        IrType::Scalar(ScalarType::U16 | ScalarType::U32)
        | IrType::Vector {
            scalar: ScalarType::U16 | ScalarType::U32,
            ..
        } => ScalarType::U32,
        IrType::Scalar(ScalarType::I16 | ScalarType::I32)
        | IrType::Vector {
            scalar: ScalarType::I16 | ScalarType::I32,
            ..
        } => ScalarType::I32,
        _ => ScalarType::F32,
    }
}

#[must_use]
pub(crate) fn extract_vs_outputs(module: &IrModule) -> Vec<RectListVaryingDesc> {
    if module.stage != ShaderStage::Vertex {
        return Vec::new();
    }
    let mut val_types: BTreeMap<ValueId, IrType> = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result {
                val_types.extend([(id, inst.result_type)]);
            }
        }
    }
    let mut by_loc: BTreeMap<u32, ScalarType> = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let IrOp::StoreOutput {
                location, value, ..
            } = inst.op
                && !by_loc.contains_key(&location)
            {
                let scalar = val_types
                    .get(&value)
                    .copied()
                    .map_or(ScalarType::F32, normalize_varying_scalar);
                by_loc.extend([(location, scalar)]);
            }
        }
    }
    by_loc
        .into_iter()
        .map(|(location, scalar)| RectListVaryingDesc {
            location,
            scalar,
            flat: false,
        })
        .collect()
}

#[must_use]
pub(crate) fn extract_ps_flat_inputs(module: &IrModule) -> Vec<u32> {
    if module.stage != ShaderStage::Fragment {
        return Vec::new();
    }
    let mut flat = BTreeSet::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let IrOp::LoadInput {
                location,
                interpolation: InterpolationMode::Flat,
            } = inst.op
            {
                flat.extend([location]);
            }
        }
    }
    flat.into_iter().collect()
}

#[must_use]
pub(crate) fn merge_rectlist_varyings(
    vs_outputs: &[RectListVaryingDesc],
    ps_flat_inputs: &[u32],
) -> Vec<RectListVaryingDesc> {
    let mut merged: Vec<RectListVaryingDesc> = vs_outputs
        .iter()
        .copied()
        .map(|mut desc| {
            if ps_flat_inputs.binary_search(&desc.location).is_ok() {
                desc.flat = true;
            }
            desc
        })
        .collect();
    merged.sort_unstable();
    merged.dedup_by_key(|v| v.location);
    merged
}

#[must_use]
pub(crate) fn rectlist_geometry_digest(varyings: &[RectListVaryingDesc]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-rectlist-gs-v1");
    let count = u32::try_from(varyings.len()).unwrap_or(u32::MAX);
    h = h.update(&count.to_le_bytes());
    for desc in varyings {
        let scalar_tag: u8 = match desc.scalar {
            ScalarType::U16 | ScalarType::U32 => 1,
            ScalarType::I16 | ScalarType::I32 => 2,
            _ => 0,
        };
        h = h.update(&desc.location.to_le_bytes());
        h = h.update(&[scalar_tag, u8::from(desc.flat)]);
    }
    *h.finalize().as_bytes()
}

#[must_use]
pub(crate) const fn needs_rectlist_geometry_stage(
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    has_explicit_gs: bool,
    geometry_shader_supported: bool,
) -> bool {
    matches!(desc.kind, PipelineKind::Graphics)
        && matches!(variant.primitive_topology, PrimitiveTopology::RectList)
        && !has_explicit_gs
        && geometry_shader_supported
}

pub(crate) fn build_rectlist_geometry_stage(
    tools: &ShaderStageTools,
    vs_outputs: &[RectListVaryingDesc],
    ps_flat_inputs: &[u32],
) -> Result<([u8; 32], CompiledShaderStage), GfxError> {
    let varyings = merge_rectlist_varyings(vs_outputs, ps_flat_inputs);
    let digest = rectlist_geometry_digest(&varyings);
    let spv = tools
        .emitter
        .emit_rectlist_geometry(&varyings)
        .map_err(|err| {
            eprintln!("uvr-shader-tiers: rectlist GS emission failed: {err}");
            GfxError::PipelineFailed {
                reason: PipelineErrorKind::ShaderCompilationFailed {
                    stage: ShaderStage::Geometry,
                },
            }
        })?;
    if spv.stage != ShaderStage::Geometry {
        return Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::StageMismatch {
                expected: ShaderStage::Geometry,
                actual: spv.stage,
            },
        });
    }
    Ok((
        digest,
        CompiledShaderStage {
            stage: ShaderStage::Geometry,
            spirv_words: spv.words,
            entry_point: spv.entry_point,
            required_subgroup_size: spv.required_subgroup_size,
            require_full_subgroups: spv.require_full_subgroups,
        },
    ))
}
