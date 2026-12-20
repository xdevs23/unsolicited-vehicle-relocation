// SPDX-License-Identifier: MIT

use std::fmt;
use std::sync::Arc;

use bitflags::bitflags;
use uvr_registry_core::Capability;

use crate::pipeline_enums::{
    BlendFactor, BlendOp, CompareOp, CullMode, FillMode, LogicOp, PixelFormat, PrimitiveTopology,
    StencilOp,
};
use crate::root_layout::RootArgumentLayout;

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct PipelineStageMask: u32 {
        const VERTEX = 1 << 0;
        const TESSELLATION_CONTROL = 1 << 1;
        const TESSELLATION_EVALUATION = 1 << 2;
        const GEOMETRY = 1 << 3;
        const TASK = 1 << 4;
        const MESH = 1 << 5;
        const FRAGMENT = 1 << 6;
        const COMPUTE = 1 << 7;
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct RasterizerFlags: u8 {
        const FRONT_COUNTER_CLOCKWISE = 1 << 0;
        const DEPTH_CLIP_ENABLE = 1 << 1;
        const MULTISAMPLE_ENABLE = 1 << 2;
        const ANTIALIASED_LINE_ENABLE = 1 << 3;
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct DepthStencilFlags: u8 {
        const DEPTH_ENABLE = 1 << 0;
        const DEPTH_WRITE_ALL = 1 << 1;
        const STENCIL_ENABLE = 1 << 2;
        const DEPTH_BOUNDS_TEST_ENABLE = 1 << 3;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct ContentDigest([u8; 32]);

impl ContentDigest {
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for ContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PipelineKind {
    Graphics,
    Mesh,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    TessellationControl,
    TessellationEvaluation,
    Geometry,
    Task,
    Mesh,
    Fragment,
    Compute,
}

impl ShaderStage {
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Vertex => 0,
            Self::TessellationControl => 1,
            Self::TessellationEvaluation => 2,
            Self::Geometry => 3,
            Self::Task => 4,
            Self::Mesh => 5,
            Self::Fragment => 6,
            Self::Compute => 7,
        }
    }

    #[must_use]
    pub const fn to_stage_mask(self) -> PipelineStageMask {
        match self {
            Self::Vertex => PipelineStageMask::VERTEX,
            Self::TessellationControl => PipelineStageMask::TESSELLATION_CONTROL,
            Self::TessellationEvaluation => PipelineStageMask::TESSELLATION_EVALUATION,
            Self::Geometry => PipelineStageMask::GEOMETRY,
            Self::Task => PipelineStageMask::TASK,
            Self::Mesh => PipelineStageMask::MESH,
            Self::Fragment => PipelineStageMask::FRAGMENT,
            Self::Compute => PipelineStageMask::COMPUTE,
        }
    }

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Vertex => "vs",
            Self::TessellationControl => "tcs",
            Self::TessellationEvaluation => "tes",
            Self::Geometry => "gs",
            Self::Task => "ts",
            Self::Mesh => "ms",
            Self::Fragment => "fs",
            Self::Compute => "cs",
        }
    }
}

impl fmt::Display for ShaderStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Vertex => "vertex",
            Self::TessellationControl => "tessellation control",
            Self::TessellationEvaluation => "tessellation evaluation",
            Self::Geometry => "geometry",
            Self::Task => "task",
            Self::Mesh => "mesh",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderContainerSummary {
    pub digest: ContentDigest,
    pub byte_len: u64,
    pub part_fourccs: Vec<[u8; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum PipelineTopologyClass {
    #[default]
    Undefined,
    Point,
    Line,
    Triangle,
    Patch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum IndexStripCut {
    #[default]
    Disabled,
    Cut16,
    Cut32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputElementSummary {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub format: PixelFormat,
    pub input_slot: u32,
    pub aligned_byte_offset: Option<u32>,
    pub per_instance: bool,
    pub instance_step_rate: u32,
    pub shader_location: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamOutputEntrySummary {
    pub stream: u32,
    pub semantic_name: String,
    pub semantic_index: u32,
    pub start_component: u8,
    pub component_count: u8,
    pub output_slot: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PipelineStreamOutputSummary {
    pub entries: Vec<StreamOutputEntrySummary>,
    pub buffer_strides: Vec<u32>,
    pub rasterized_stream: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ViewInstanceLocationSummary {
    pub viewport_array_index: u32,
    pub render_target_array_index: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PipelineViewInstancingSummary {
    pub locations: Vec<ViewInstanceLocationSummary>,
    pub flags: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderTargetBlendSummary {
    pub blend_enable: bool,
    pub logic_op_enable: bool,
    pub src_blend: BlendFactor,
    pub dst_blend: BlendFactor,
    pub blend_op: BlendOp,
    pub src_blend_alpha: BlendFactor,
    pub dst_blend_alpha: BlendFactor,
    pub blend_op_alpha: BlendOp,
    pub logic_op: LogicOp,
    pub write_mask: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineBlendSummary {
    pub alpha_to_coverage_enable: bool,
    pub independent_blend_enable: bool,
    pub render_targets: [RenderTargetBlendSummary; 8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineRasterizerSummary {
    pub fill_mode: FillMode,
    pub cull_mode: CullMode,
    pub depth_bias: i32,
    pub depth_bias_clamp_bits: u32,
    pub slope_scaled_depth_bias_bits: u32,
    pub forced_sample_count: u32,
    pub conservative_raster: u32,
    pub flags: RasterizerFlags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilOpSummary {
    pub fail_op: StencilOp,
    pub depth_fail_op: StencilOp,
    pub pass_op: StencilOp,
    pub func: CompareOp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineDepthStencilSummary {
    pub depth_func: CompareOp,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_face: StencilOpSummary,
    pub back_face: StencilOpSummary,
    pub flags: DepthStencilFlags,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineStateDescriptor {
    pub pipeline_digest: ContentDigest,
    pub kind: PipelineKind,
    pub stages: PipelineStageMask,
    pub stage_digests: Vec<(ShaderStage, ContentDigest)>,
    pub root_signature_digest: Option<ContentDigest>,
    pub root_argument_layout: Option<RootArgumentLayout>,
    pub color_formats: Vec<PixelFormat>,
    pub depth_format: PixelFormat,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub topology_class: PipelineTopologyClass,
    pub strip_cut: IndexStripCut,
    pub blend: PipelineBlendSummary,
    pub rasterizer: PipelineRasterizerSummary,
    pub depth_stencil: PipelineDepthStencilSummary,
    pub input_elements: Vec<InputElementSummary>,
    pub stream_output: PipelineStreamOutputSummary,
    pub view_instancing: PipelineViewInstancingSummary,
    pub sample_mask: u32,
    pub flags: u32,
}

impl PipelineStateDescriptor {
    #[must_use]
    pub fn effective_render_target_formats(
        &self,
        variant: &DrawVariantKey,
    ) -> (Vec<PixelFormat>, PixelFormat) {
        let colors = self
            .color_formats
            .iter()
            .enumerate()
            .map(|(idx, &fmt)| {
                if fmt == PixelFormat::Unknown {
                    variant
                        .bound_rtv_formats
                        .get(idx)
                        .copied()
                        .unwrap_or(PixelFormat::Unknown)
                } else {
                    fmt
                }
            })
            .collect();
        let depth = if self.depth_format == PixelFormat::Unknown {
            variant.bound_dsv_format
        } else {
            self.depth_format
        };
        (colors, depth)
    }

    #[must_use]
    pub const fn effective_rasterizer(
        &self,
        variant: &DrawVariantKey,
    ) -> PipelineRasterizerSummary {
        if matches!(variant.primitive_topology, PrimitiveTopology::RectList) {
            PipelineRasterizerSummary {
                cull_mode: CullMode::None,
                ..self.rasterizer
            }
        } else {
            self.rasterizer
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct DrawVariantKey {
    pub primitive_topology: PrimitiveTopology,
    pub vertex_strides: Vec<u32>,
    pub index_format: PixelFormat,
    pub bound_rtv_formats: Vec<PixelFormat>,
    pub bound_dsv_format: PixelFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct DrawSequence {
    pub submit_ordinal: u64,
    pub list_index: u32,
    pub draw_ordinal: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderTouchEvent {
    pub pipeline_digest: ContentDigest,
    pub variant_key: DrawVariantKey,
    pub stages: PipelineStageMask,
    pub stage_digests: Vec<(ShaderStage, ContentDigest)>,
    pub draw_sequence: DrawSequence,
}

pub trait ShaderTelemetryConsumer: Send + Sync {
    fn record_shader_touch(&self, event: &ShaderTouchEvent);
}

pub struct ShaderTelemetryConsumerSlot;

impl Capability for ShaderTelemetryConsumerSlot {
    type Object = Arc<dyn ShaderTelemetryConsumer>;
}

pub trait ShaderTelemetrySource: Send + Sync {
    fn attach_telemetry_consumer(&self, consumer: Arc<dyn ShaderTelemetryConsumer>);
}

pub struct ShaderTelemetrySourceSlot;

impl Capability for ShaderTelemetrySourceSlot {
    type Object = Box<dyn ShaderTelemetrySource>;
}

#[cfg(test)]
mod tests {
    use super::{
        ContentDigest, DepthStencilFlags, DrawVariantKey, IndexStripCut, PipelineBlendSummary,
        PipelineDepthStencilSummary, PipelineKind, PipelineRasterizerSummary, PipelineStageMask,
        PipelineStateDescriptor, PipelineStreamOutputSummary, PipelineTopologyClass,
        PipelineViewInstancingSummary, RasterizerFlags, RenderTargetBlendSummary, StencilOpSummary,
    };
    use crate::pipeline_enums::{
        BlendFactor, BlendOp, CompareOp, CullMode, FillMode, LogicOp, PixelFormat,
        PrimitiveTopology, StencilOp,
    };

    fn sample_descriptor(cull_mode: CullMode) -> PipelineStateDescriptor {
        let rt_blend = RenderTargetBlendSummary {
            blend_enable: false,
            logic_op_enable: false,
            src_blend: BlendFactor::One,
            dst_blend: BlendFactor::Zero,
            blend_op: BlendOp::Add,
            src_blend_alpha: BlendFactor::One,
            dst_blend_alpha: BlendFactor::Zero,
            blend_op_alpha: BlendOp::Add,
            logic_op: LogicOp::Noop,
            write_mask: 0x0F,
        };
        let stencil = StencilOpSummary {
            fail_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            pass_op: StencilOp::Keep,
            func: CompareOp::Always,
        };
        PipelineStateDescriptor {
            pipeline_digest: ContentDigest::from_bytes([0x11; 32]),
            kind: PipelineKind::Graphics,
            stages: PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT,
            stage_digests: Vec::new(),
            root_signature_digest: None,
            root_argument_layout: None,
            color_formats: vec![PixelFormat::Rgba8Unorm],
            depth_format: PixelFormat::Unknown,
            sample_count: 1,
            sample_quality: 0,
            topology_class: PipelineTopologyClass::Triangle,
            strip_cut: IndexStripCut::Disabled,
            blend: PipelineBlendSummary {
                alpha_to_coverage_enable: false,
                independent_blend_enable: false,
                render_targets: [rt_blend; 8],
            },
            rasterizer: PipelineRasterizerSummary {
                fill_mode: FillMode::Solid,
                cull_mode,
                depth_bias: -2,
                depth_bias_clamp_bits: 0x3F80_0000,
                slope_scaled_depth_bias_bits: 0x3F00_0000,
                forced_sample_count: 0,
                conservative_raster: 0,
                flags: RasterizerFlags::FRONT_COUNTER_CLOCKWISE
                    | RasterizerFlags::DEPTH_CLIP_ENABLE,
            },
            depth_stencil: PipelineDepthStencilSummary {
                depth_func: CompareOp::Less,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
                front_face: stencil,
                back_face: stencil,
                flags: DepthStencilFlags::empty(),
            },
            input_elements: Vec::new(),
            stream_output: PipelineStreamOutputSummary::default(),
            view_instancing: PipelineViewInstancingSummary::default(),
            sample_mask: u32::MAX,
            flags: 0,
        }
    }

    #[test]
    fn effective_rasterizer_disables_culling_only_for_rect_list() {
        let back_desc = sample_descriptor(CullMode::Back);
        let front_desc = sample_descriptor(CullMode::Front);
        let rect_variant = DrawVariantKey {
            primitive_topology: PrimitiveTopology::RectList,
            ..DrawVariantKey::default()
        };
        let tri_variant = DrawVariantKey {
            primitive_topology: PrimitiveTopology::TriangleList,
            ..DrawVariantKey::default()
        };

        let rect_back = back_desc.effective_rasterizer(&rect_variant);
        assert_eq!(rect_back.cull_mode, CullMode::None);
        assert_eq!(
            rect_back,
            PipelineRasterizerSummary {
                cull_mode: CullMode::None,
                ..back_desc.rasterizer
            }
        );

        let rect_front = front_desc.effective_rasterizer(&rect_variant);
        assert_eq!(rect_front.cull_mode, CullMode::None);

        assert_eq!(
            back_desc.effective_rasterizer(&tri_variant),
            back_desc.rasterizer
        );
        assert_eq!(
            front_desc.effective_rasterizer(&tri_variant),
            front_desc.rasterizer
        );
    }
}
