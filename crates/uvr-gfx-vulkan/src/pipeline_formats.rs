// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    BlendFactor, BlendOp, CompareOp, CullMode, DescriptorBindingKind, FillMode, GfxError, LogicOp,
    PipelineErrorKind, PipelineStageMask, PipelineTopologyClass, PrimitiveTopology, ShaderStage,
    StencilOp,
};

use crate::error::VulkanError;
pub use crate::pixel_format::{
    map_pixel_format, resolve_color_formats, resolve_depth_stencil_formats,
};

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

pub fn map_sample_count(sample_count: u32) -> Result<vk::SampleCountFlags, VulkanError> {
    match sample_count {
        1 => Ok(vk::SampleCountFlags::TYPE_1),
        2 => Ok(vk::SampleCountFlags::TYPE_2),
        4 => Ok(vk::SampleCountFlags::TYPE_4),
        8 => Ok(vk::SampleCountFlags::TYPE_8),
        16 => Ok(vk::SampleCountFlags::TYPE_16),
        32 => Ok(vk::SampleCountFlags::TYPE_32),
        64 => Ok(vk::SampleCountFlags::TYPE_64),
        _ => Err(pipe_err(PipelineErrorKind::InvalidSampleCount {
            sample_count,
        })),
    }
}

pub fn map_topology(
    topology_class: PipelineTopologyClass,
    primitive_topology: PrimitiveTopology,
) -> Result<vk::PrimitiveTopology, VulkanError> {
    match primitive_topology {
        PrimitiveTopology::PointList => Ok(vk::PrimitiveTopology::POINT_LIST),
        PrimitiveTopology::LineList => Ok(vk::PrimitiveTopology::LINE_LIST),
        PrimitiveTopology::LineStrip => Ok(vk::PrimitiveTopology::LINE_STRIP),
        PrimitiveTopology::TriangleList | PrimitiveTopology::RectList => {
            Ok(vk::PrimitiveTopology::TRIANGLE_LIST)
        }
        PrimitiveTopology::TriangleStrip => Ok(vk::PrimitiveTopology::TRIANGLE_STRIP),
        PrimitiveTopology::LineListAdj => Ok(vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY),
        PrimitiveTopology::LineStripAdj => Ok(vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY),
        PrimitiveTopology::TriangleListAdj => {
            Ok(vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY)
        }
        PrimitiveTopology::TriangleStripAdj => {
            Ok(vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY)
        }
        PrimitiveTopology::PatchList(_) => Err(pipe_err(PipelineErrorKind::UnsupportedTopology {
            topology: primitive_topology,
        })),
        PrimitiveTopology::Undefined => match topology_class {
            PipelineTopologyClass::Point => Ok(vk::PrimitiveTopology::POINT_LIST),
            PipelineTopologyClass::Line => Ok(vk::PrimitiveTopology::LINE_LIST),
            PipelineTopologyClass::Triangle => Ok(vk::PrimitiveTopology::TRIANGLE_LIST),
            PipelineTopologyClass::Undefined | PipelineTopologyClass::Patch => {
                Err(pipe_err(PipelineErrorKind::UnsupportedTopology {
                    topology: PrimitiveTopology::Undefined,
                }))
            }
        },
    }
}

#[must_use]
pub fn is_strip_topology(topology: vk::PrimitiveTopology) -> bool {
    matches!(
        topology,
        vk::PrimitiveTopology::LINE_STRIP
            | vk::PrimitiveTopology::TRIANGLE_STRIP
            | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY
            | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
    )
}

#[must_use]
pub const fn map_fill_mode(fill_mode: FillMode) -> vk::PolygonMode {
    match fill_mode {
        FillMode::Wireframe => vk::PolygonMode::LINE,
        FillMode::Solid => vk::PolygonMode::FILL,
    }
}

#[must_use]
pub const fn map_cull_mode(cull_mode: CullMode) -> vk::CullModeFlags {
    match cull_mode {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

#[must_use]
pub const fn map_compare_op(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

#[must_use]
pub const fn map_stencil_op(op: StencilOp) -> vk::StencilOp {
    match op {
        StencilOp::Keep => vk::StencilOp::KEEP,
        StencilOp::Zero => vk::StencilOp::ZERO,
        StencilOp::Replace => vk::StencilOp::REPLACE,
        StencilOp::IncrSat => vk::StencilOp::INCREMENT_AND_CLAMP,
        StencilOp::DecrSat => vk::StencilOp::DECREMENT_AND_CLAMP,
        StencilOp::Invert => vk::StencilOp::INVERT,
        StencilOp::IncrWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        StencilOp::DecrWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

#[must_use]
pub const fn map_blend_factor(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::InvSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::InvSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::InvDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::InvDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlphaSat => vk::BlendFactor::SRC_ALPHA_SATURATE,
        BlendFactor::BlendFactor => vk::BlendFactor::CONSTANT_COLOR,
        BlendFactor::InvBlendFactor => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        BlendFactor::Src1Color => vk::BlendFactor::SRC1_COLOR,
        BlendFactor::InvSrc1Color => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        BlendFactor::Src1Alpha => vk::BlendFactor::SRC1_ALPHA,
        BlendFactor::InvSrc1Alpha => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        BlendFactor::AlphaFactor => vk::BlendFactor::CONSTANT_ALPHA,
        BlendFactor::InvAlphaFactor => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
    }
}

#[must_use]
pub const fn map_blend_op(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::RevSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

#[must_use]
pub const fn map_logic_op(op: LogicOp) -> vk::LogicOp {
    match op {
        LogicOp::Clear => vk::LogicOp::CLEAR,
        LogicOp::Set => vk::LogicOp::SET,
        LogicOp::Copy => vk::LogicOp::COPY,
        LogicOp::CopyInverted => vk::LogicOp::COPY_INVERTED,
        LogicOp::Noop => vk::LogicOp::NO_OP,
        LogicOp::Invert => vk::LogicOp::INVERT,
        LogicOp::And => vk::LogicOp::AND,
        LogicOp::Nand => vk::LogicOp::NAND,
        LogicOp::Or => vk::LogicOp::OR,
        LogicOp::Nor => vk::LogicOp::NOR,
        LogicOp::Xor => vk::LogicOp::XOR,
        LogicOp::Equiv => vk::LogicOp::EQUIVALENT,
        LogicOp::AndReverse => vk::LogicOp::AND_REVERSE,
        LogicOp::AndInverted => vk::LogicOp::AND_INVERTED,
        LogicOp::OrReverse => vk::LogicOp::OR_REVERSE,
        LogicOp::OrInverted => vk::LogicOp::OR_INVERTED,
    }
}

#[must_use]
pub fn map_color_write_mask(mask: u8) -> vk::ColorComponentFlags {
    let mut out = vk::ColorComponentFlags::empty();
    if mask & 0x01 != 0 {
        out |= vk::ColorComponentFlags::R;
    }
    if mask & 0x02 != 0 {
        out |= vk::ColorComponentFlags::G;
    }
    if mask & 0x04 != 0 {
        out |= vk::ColorComponentFlags::B;
    }
    if mask & 0x08 != 0 {
        out |= vk::ColorComponentFlags::A;
    }
    out
}

pub fn map_shader_stage(stage: ShaderStage) -> Result<vk::ShaderStageFlags, VulkanError> {
    match stage {
        ShaderStage::Vertex => Ok(vk::ShaderStageFlags::VERTEX),
        ShaderStage::Geometry => Ok(vk::ShaderStageFlags::GEOMETRY),
        ShaderStage::Task => Ok(vk::ShaderStageFlags::TASK_EXT),
        ShaderStage::Mesh => Ok(vk::ShaderStageFlags::MESH_EXT),
        ShaderStage::Fragment => Ok(vk::ShaderStageFlags::FRAGMENT),
        ShaderStage::Compute => Ok(vk::ShaderStageFlags::COMPUTE),
        ShaderStage::TessellationControl | ShaderStage::TessellationEvaluation => {
            Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage,
            }))
        }
    }
}

#[must_use]
pub fn map_stage_mask(stages: PipelineStageMask) -> vk::ShaderStageFlags {
    let mut out = vk::ShaderStageFlags::empty();
    let pairs = [
        (PipelineStageMask::VERTEX, vk::ShaderStageFlags::VERTEX),
        (
            PipelineStageMask::TESSELLATION_CONTROL,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ),
        (
            PipelineStageMask::TESSELLATION_EVALUATION,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ),
        (PipelineStageMask::GEOMETRY, vk::ShaderStageFlags::GEOMETRY),
        (PipelineStageMask::TASK, vk::ShaderStageFlags::TASK_EXT),
        (PipelineStageMask::MESH, vk::ShaderStageFlags::MESH_EXT),
        (PipelineStageMask::FRAGMENT, vk::ShaderStageFlags::FRAGMENT),
        (PipelineStageMask::COMPUTE, vk::ShaderStageFlags::COMPUTE),
    ];
    for (core_flag, vk_flag) in pairs {
        if stages.contains(core_flag) {
            out |= vk_flag;
        }
    }
    out
}

#[must_use]
pub const fn map_descriptor_type(kind: DescriptorBindingKind) -> vk::DescriptorType {
    match kind {
        DescriptorBindingKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        DescriptorBindingKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        DescriptorBindingKind::SampledTexture => vk::DescriptorType::SAMPLED_IMAGE,
        DescriptorBindingKind::StorageTexture => vk::DescriptorType::STORAGE_IMAGE,
        DescriptorBindingKind::Sampler => vk::DescriptorType::SAMPLER,
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use uvr_gfx_core::{
        BlendFactor, BlendOp, CompareOp, CullMode, FillMode, GfxError, PipelineErrorKind,
        PipelineTopologyClass, PrimitiveTopology, ShaderStage, StencilOp,
    };

    use crate::pipeline_formats::{
        map_blend_factor, map_blend_op, map_compare_op, map_cull_mode, map_fill_mode,
        map_sample_count, map_shader_stage, map_stencil_op, map_topology,
    };

    #[test]
    fn rejects_invalid_sample_counts_topologies_and_stages() {
        assert_eq!(
            map_sample_count(0).map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::InvalidSampleCount { sample_count: 0 },
            })
        );
        assert_eq!(map_sample_count(1).ok(), Some(vk::SampleCountFlags::TYPE_1));
        assert_eq!(
            map_topology(PipelineTopologyClass::Triangle, PrimitiveTopology::RectList).ok(),
            Some(vk::PrimitiveTopology::TRIANGLE_LIST)
        );
        assert_eq!(
            map_topology(
                PipelineTopologyClass::Triangle,
                PrimitiveTopology::PatchList(3)
            )
            .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedTopology {
                    topology: PrimitiveTopology::PatchList(3),
                },
            })
        );
        assert_eq!(
            map_topology(
                PipelineTopologyClass::Undefined,
                PrimitiveTopology::Undefined
            )
            .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedTopology {
                    topology: PrimitiveTopology::Undefined,
                },
            })
        );
        assert_eq!(
            map_shader_stage(ShaderStage::Task).ok(),
            Some(vk::ShaderStageFlags::TASK_EXT)
        );
        assert_eq!(
            map_shader_stage(ShaderStage::Mesh).ok(),
            Some(vk::ShaderStageFlags::MESH_EXT)
        );
        assert_eq!(
            map_shader_stage(ShaderStage::Geometry).ok(),
            Some(vk::ShaderStageFlags::GEOMETRY)
        );
        assert_eq!(
            map_shader_stage(ShaderStage::TessellationControl).map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedShaderStage {
                    stage: ShaderStage::TessellationControl,
                },
            })
        );
        assert_eq!(
            map_shader_stage(ShaderStage::TessellationEvaluation).map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedShaderStage {
                    stage: ShaderStage::TessellationEvaluation,
                },
            })
        );
        assert_eq!(map_fill_mode(FillMode::Solid), vk::PolygonMode::FILL);
        assert_eq!(map_cull_mode(CullMode::Back), vk::CullModeFlags::BACK);
        assert_eq!(map_compare_op(CompareOp::Less), vk::CompareOp::LESS);
        assert_eq!(map_stencil_op(StencilOp::Keep), vk::StencilOp::KEEP);
        assert_eq!(
            map_blend_factor(BlendFactor::SrcAlpha),
            vk::BlendFactor::SRC_ALPHA
        );
        assert_eq!(map_blend_op(BlendOp::Add), vk::BlendOp::ADD);
    }
}
