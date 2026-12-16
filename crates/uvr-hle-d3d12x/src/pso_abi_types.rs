// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use uvr_gfx_core::{
    BlendFactor, BlendOp, CompareOp, CullMode, DepthStencilFlags, FillMode, IndexStripCut,
    InputElementSummary, LogicOp, PipelineBlendSummary, PipelineDepthStencilSummary, PipelineKind,
    PipelineRasterizerSummary, PipelineStreamOutputSummary, PipelineTopologyClass,
    PipelineViewInstancingSummary, PixelFormat, RasterizerFlags, RenderTargetBlendSummary,
    ShaderStage, StencilOp, StencilOpSummary,
};

use crate::abi::DxgiSampleDesc;
use crate::error::D3D12XError;
use crate::pso_enums::{
    decode_blend_factor, decode_blend_op, decode_compare_op, decode_cull_mode, decode_dxgi_format,
    decode_fill_mode, decode_logic_op, decode_stencil_op,
};

pub const D3D12_MAX_RENDER_TARGETS: usize = 8;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0x0F;
const D3D12_DEFAULT_STENCIL_MASK: u8 = 0xFF;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12ShaderBytecodeRaw {
    pub bytecode_ptr: u64,
    pub bytecode_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12SoDeclarationEntryRaw {
    pub stream: u32,
    pub pad0: u32,
    pub semantic_name_ptr: u64,
    pub semantic_index: u32,
    pub start_component: u8,
    pub component_count: u8,
    pub output_slot: u8,
    pub pad1: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12StreamOutputDescRaw {
    pub so_declaration_ptr: u64,
    pub num_entries: u32,
    pub pad0: u32,
    pub buffer_strides_ptr: u64,
    pub num_strides: u32,
    pub rasterized_stream: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12RenderTargetBlendDescRaw {
    pub blend_enable: i32,
    pub logic_op_enable: i32,
    pub src_blend: u32,
    pub dst_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dst_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub logic_op: u32,
    pub render_target_write_mask: u8,
    pub pad: [u8; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12BlendDescRaw {
    pub alpha_to_coverage_enable: i32,
    pub independent_blend_enable: i32,
    pub render_target: [D3D12RenderTargetBlendDescRaw; D3D12_MAX_RENDER_TARGETS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12RasterizerDescRaw {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: i32,
    pub depth_bias: i32,
    pub depth_bias_clamp_bits: u32,
    pub slope_scaled_depth_bias_bits: u32,
    pub depth_clip_enable: i32,
    pub multisample_enable: i32,
    pub antialiased_line_enable: i32,
    pub forced_sample_count: u32,
    pub conservative_raster: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12DepthStencilOpDescRaw {
    pub fail_op: u32,
    pub depth_fail_op: u32,
    pub pass_op: u32,
    pub func: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12DepthStencilDescRaw {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub pad: [u8; 2],
    pub front_face: D3D12DepthStencilOpDescRaw,
    pub back_face: D3D12DepthStencilOpDescRaw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12DepthStencilDesc1Raw {
    pub base: D3D12DepthStencilDescRaw,
    pub depth_bounds_test_enable: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12InputElementDescRaw {
    pub semantic_name_ptr: u64,
    pub semantic_index: u32,
    pub format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12InputLayoutDescRaw {
    pub input_element_descs_ptr: u64,
    pub num_elements: u32,
    pub pad0: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12CachedPipelineStateRaw {
    pub cached_blob_ptr: u64,
    pub cached_blob_size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12GraphicsPipelineStateDescRaw {
    pub root_signature_ptr: u64,
    pub vs: D3D12ShaderBytecodeRaw,
    pub ps: D3D12ShaderBytecodeRaw,
    pub ds: D3D12ShaderBytecodeRaw,
    pub hs: D3D12ShaderBytecodeRaw,
    pub gs: D3D12ShaderBytecodeRaw,
    pub stream_output: D3D12StreamOutputDescRaw,
    pub blend_state: D3D12BlendDescRaw,
    pub sample_mask: u32,
    pub rasterizer_state: D3D12RasterizerDescRaw,
    pub depth_stencil_state: D3D12DepthStencilDescRaw,
    pub pad_before_input_layout: u32,
    pub input_layout: D3D12InputLayoutDescRaw,
    pub ib_strip_cut_value: u32,
    pub primitive_topology_type: u32,
    pub num_render_targets: u32,
    pub rtv_formats: [u32; D3D12_MAX_RENDER_TARGETS],
    pub dsv_format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub node_mask: u32,
    pub pad_before_cached_pso: u32,
    pub cached_pso: D3D12CachedPipelineStateRaw,
    pub flags: u32,
    pub pad_tail: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12ComputePipelineStateDescRaw {
    pub root_signature_ptr: u64,
    pub cs: D3D12ShaderBytecodeRaw,
    pub node_mask: u32,
    pub pad0: u32,
    pub cached_pso: D3D12CachedPipelineStateRaw,
    pub flags: u32,
    pub pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12PipelineStateStreamDescRaw {
    pub size_in_bytes: u64,
    pub stream_ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12RtFormatArrayRaw {
    pub rt_formats: [u32; D3D12_MAX_RENDER_TARGETS],
    pub num_render_targets: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12ViewInstanceLocationRaw {
    pub viewport_array_index: u32,
    pub render_target_array_index: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12ViewInstancingDescRaw {
    pub view_instance_count: u32,
    pub pad0: u32,
    pub view_instance_locations_ptr: u64,
    pub flags: u32,
    pub pad1: u32,
}

const _: () = {
    assert!(size_of::<D3D12ShaderBytecodeRaw>() == 16);
    assert!(size_of::<D3D12SoDeclarationEntryRaw>() == 24);
    assert!(offset_of!(D3D12SoDeclarationEntryRaw, semantic_name_ptr) == 8);
    assert!(offset_of!(D3D12SoDeclarationEntryRaw, semantic_index) == 16);
    assert!(offset_of!(D3D12SoDeclarationEntryRaw, output_slot) == 22);
    assert!(size_of::<D3D12StreamOutputDescRaw>() == 32);
    assert!(size_of::<D3D12RenderTargetBlendDescRaw>() == 40);
    assert!(size_of::<D3D12BlendDescRaw>() == 328);
    assert!(size_of::<D3D12RasterizerDescRaw>() == 44);
    assert!(size_of::<D3D12DepthStencilDescRaw>() == 52);
    assert!(size_of::<D3D12DepthStencilDesc1Raw>() == 56);
    assert!(size_of::<D3D12InputElementDescRaw>() == 32);
    assert!(size_of::<D3D12InputLayoutDescRaw>() == 16);
    assert!(size_of::<D3D12CachedPipelineStateRaw>() == 16);
    assert!(size_of::<D3D12RtFormatArrayRaw>() == 36);
    assert!(size_of::<D3D12ViewInstanceLocationRaw>() == 8);
    assert!(size_of::<D3D12ViewInstancingDescRaw>() == 24);
    assert!(size_of::<D3D12GraphicsPipelineStateDescRaw>() == 656);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, root_signature_ptr) == 0);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, vs) == 8);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, ps) == 24);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, ds) == 40);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, hs) == 56);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, gs) == 72);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, stream_output) == 88);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, blend_state) == 120);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, sample_mask) == 448);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, rasterizer_state) == 452);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, depth_stencil_state) == 496);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, input_layout) == 552);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, ib_strip_cut_value) == 568);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, primitive_topology_type) == 572);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, num_render_targets) == 576);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, rtv_formats) == 580);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, dsv_format) == 612);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, sample_desc) == 616);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, node_mask) == 624);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, cached_pso) == 632);
    assert!(offset_of!(D3D12GraphicsPipelineStateDescRaw, flags) == 648);
    assert!(size_of::<D3D12ComputePipelineStateDescRaw>() == 56);
    assert!(offset_of!(D3D12ComputePipelineStateDescRaw, root_signature_ptr) == 0);
    assert!(offset_of!(D3D12ComputePipelineStateDescRaw, cs) == 8);
    assert!(offset_of!(D3D12ComputePipelineStateDescRaw, node_mask) == 24);
    assert!(offset_of!(D3D12ComputePipelineStateDescRaw, cached_pso) == 32);
    assert!(offset_of!(D3D12ComputePipelineStateDescRaw, flags) == 48);
};

#[derive(Debug, Clone)]
pub struct ParsedPipelineDesc {
    pub kind: PipelineKind,
    pub root_signature_handle: Option<u64>,
    pub stage_bytecodes: Vec<(ShaderStage, Vec<u8>)>,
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

const DEFAULT_RT_BLEND: RenderTargetBlendSummary = RenderTargetBlendSummary {
    blend_enable: false,
    logic_op_enable: false,
    src_blend: BlendFactor::One,
    dst_blend: BlendFactor::Zero,
    blend_op: BlendOp::Add,
    src_blend_alpha: BlendFactor::One,
    dst_blend_alpha: BlendFactor::Zero,
    blend_op_alpha: BlendOp::Add,
    logic_op: LogicOp::Noop,
    write_mask: D3D12_COLOR_WRITE_ENABLE_ALL,
};

const DEFAULT_STENCIL_OP: StencilOpSummary = StencilOpSummary {
    fail_op: StencilOp::Keep,
    depth_fail_op: StencilOp::Keep,
    pass_op: StencilOp::Keep,
    func: CompareOp::Always,
};

impl ParsedPipelineDesc {
    #[must_use]
    pub(crate) fn default_d3d12(kind: PipelineKind) -> Self {
        Self {
            kind,
            root_signature_handle: None,
            stage_bytecodes: Vec::new(),
            color_formats: Vec::new(),
            depth_format: PixelFormat::Unknown,
            sample_count: 1,
            sample_quality: 0,
            topology_class: PipelineTopologyClass::Undefined,
            strip_cut: IndexStripCut::Disabled,
            blend: PipelineBlendSummary {
                alpha_to_coverage_enable: false,
                independent_blend_enable: false,
                render_targets: [DEFAULT_RT_BLEND; D3D12_MAX_RENDER_TARGETS],
            },
            rasterizer: PipelineRasterizerSummary {
                fill_mode: FillMode::Solid,
                cull_mode: CullMode::Back,
                depth_bias: 0,
                depth_bias_clamp_bits: 0,
                slope_scaled_depth_bias_bits: 0,
                forced_sample_count: 0,
                conservative_raster: 0,
                flags: RasterizerFlags::DEPTH_CLIP_ENABLE,
            },
            depth_stencil: PipelineDepthStencilSummary {
                depth_func: CompareOp::Less,
                stencil_read_mask: D3D12_DEFAULT_STENCIL_MASK,
                stencil_write_mask: D3D12_DEFAULT_STENCIL_MASK,
                front_face: DEFAULT_STENCIL_OP,
                back_face: DEFAULT_STENCIL_OP,
                flags: DepthStencilFlags::DEPTH_ENABLE.union(DepthStencilFlags::DEPTH_WRITE_ALL),
            },
            input_elements: Vec::new(),
            stream_output: PipelineStreamOutputSummary::default(),
            view_instancing: PipelineViewInstancingSummary::default(),
            sample_mask: u32::MAX,
            flags: 0,
        }
    }
}

pub(crate) fn convert_blend(raw: &D3D12BlendDescRaw) -> Result<PipelineBlendSummary, D3D12XError> {
    let mut render_targets = [DEFAULT_RT_BLEND; D3D12_MAX_RENDER_TARGETS];
    for (idx, dst) in render_targets.iter_mut().enumerate() {
        let src = raw.render_target[idx];
        *dst = RenderTargetBlendSummary {
            blend_enable: src.blend_enable != 0,
            logic_op_enable: src.logic_op_enable != 0,
            src_blend: decode_blend_factor(src.src_blend)?,
            dst_blend: decode_blend_factor(src.dst_blend)?,
            blend_op: decode_blend_op(src.blend_op)?,
            src_blend_alpha: decode_blend_factor(src.src_blend_alpha)?,
            dst_blend_alpha: decode_blend_factor(src.dst_blend_alpha)?,
            blend_op_alpha: decode_blend_op(src.blend_op_alpha)?,
            logic_op: decode_logic_op(src.logic_op)?,
            write_mask: src.render_target_write_mask,
        };
    }
    Ok(PipelineBlendSummary {
        alpha_to_coverage_enable: raw.alpha_to_coverage_enable != 0,
        independent_blend_enable: raw.independent_blend_enable != 0,
        render_targets,
    })
}

pub(crate) fn convert_rasterizer(
    raw: &D3D12RasterizerDescRaw,
) -> Result<PipelineRasterizerSummary, D3D12XError> {
    let mut flags = RasterizerFlags::empty();
    if raw.front_counter_clockwise != 0 {
        flags |= RasterizerFlags::FRONT_COUNTER_CLOCKWISE;
    }
    if raw.depth_clip_enable != 0 {
        flags |= RasterizerFlags::DEPTH_CLIP_ENABLE;
    }
    if raw.multisample_enable != 0 {
        flags |= RasterizerFlags::MULTISAMPLE_ENABLE;
    }
    if raw.antialiased_line_enable != 0 {
        flags |= RasterizerFlags::ANTIALIASED_LINE_ENABLE;
    }
    Ok(PipelineRasterizerSummary {
        fill_mode: decode_fill_mode(raw.fill_mode)?,
        cull_mode: decode_cull_mode(raw.cull_mode)?,
        depth_bias: raw.depth_bias,
        depth_bias_clamp_bits: raw.depth_bias_clamp_bits,
        slope_scaled_depth_bias_bits: raw.slope_scaled_depth_bias_bits,
        forced_sample_count: raw.forced_sample_count,
        conservative_raster: raw.conservative_raster,
        flags,
    })
}

fn convert_stencil_op(raw: D3D12DepthStencilOpDescRaw) -> Result<StencilOpSummary, D3D12XError> {
    Ok(StencilOpSummary {
        fail_op: decode_stencil_op(raw.fail_op)?,
        depth_fail_op: decode_stencil_op(raw.depth_fail_op)?,
        pass_op: decode_stencil_op(raw.pass_op)?,
        func: decode_compare_op(raw.func)?,
    })
}

pub(crate) fn convert_depth_stencil(
    raw: &D3D12DepthStencilDescRaw,
    depth_bounds_test_enable: bool,
) -> Result<PipelineDepthStencilSummary, D3D12XError> {
    let mut flags = DepthStencilFlags::empty();
    if raw.depth_enable != 0 {
        flags |= DepthStencilFlags::DEPTH_ENABLE;
    }
    match raw.depth_write_mask {
        0 => {}
        1 => flags |= DepthStencilFlags::DEPTH_WRITE_ALL,
        _ => return Err(D3D12XError::InvalidArgument),
    }
    if raw.stencil_enable != 0 {
        flags |= DepthStencilFlags::STENCIL_ENABLE;
    }
    if depth_bounds_test_enable {
        flags |= DepthStencilFlags::DEPTH_BOUNDS_TEST_ENABLE;
    }
    Ok(PipelineDepthStencilSummary {
        depth_func: decode_compare_op(raw.depth_func)?,
        stencil_read_mask: raw.stencil_read_mask,
        stencil_write_mask: raw.stencil_write_mask,
        front_face: convert_stencil_op(raw.front_face)?,
        back_face: convert_stencil_op(raw.back_face)?,
        flags,
    })
}

const D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED: u32 = 0;
const D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT: u32 = 1;
const D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE: u32 = 2;
const D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE: u32 = 3;
const D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH: u32 = 4;
const D3D12_PRIMITIVE_TOPOLOGY_TYPE_QUAD: u32 = 19;

pub(crate) fn parse_topology_class(raw: u32) -> Result<PipelineTopologyClass, D3D12XError> {
    match raw {
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED => Ok(PipelineTopologyClass::Undefined),
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT => Ok(PipelineTopologyClass::Point),
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE => Ok(PipelineTopologyClass::Line),
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE | D3D12_PRIMITIVE_TOPOLOGY_TYPE_QUAD => {
            Ok(PipelineTopologyClass::Triangle)
        }
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH => Ok(PipelineTopologyClass::Patch),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub(crate) fn parse_strip_cut(raw: u32) -> Result<IndexStripCut, D3D12XError> {
    match raw {
        0 => Ok(IndexStripCut::Disabled),
        1 => Ok(IndexStripCut::Cut16),
        2 => Ok(IndexStripCut::Cut32),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub(crate) fn parse_rtv_formats(
    num_render_targets: u32,
    raw_formats: &[u32; D3D12_MAX_RENDER_TARGETS],
) -> Result<Vec<PixelFormat>, D3D12XError> {
    let count = usize::try_from(num_render_targets).map_err(|_| D3D12XError::InvalidArgument)?;
    if count > D3D12_MAX_RENDER_TARGETS {
        return Err(D3D12XError::InvalidArgument);
    }
    Ok(raw_formats[..count]
        .iter()
        .copied()
        .map(decode_dxgi_format)
        .collect())
}
