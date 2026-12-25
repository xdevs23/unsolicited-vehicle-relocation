// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use uvr_gfx_core::{
    BlendFactor, BlendOp, ClearColorOp, CompareOp, CompiledShaderStage, ContentDigest, CullMode,
    DepthStencilFlags, DescriptorBindingSpec, DrawVariantKey, FillMode, ImageHandle, IndexStripCut,
    LogicOp, PipelineBlendSummary, PipelineDepthStencilSummary, PipelineHandle, PipelineKind,
    PipelineLayoutDesc, PipelineRasterizerSummary, PipelineStageMask, PipelineStateDescriptor,
    PipelineStreamOutputSummary, PipelineTopologyClass, PipelineViewInstancingSummary, PixelFormat,
    PrimitiveTopology, RESOURCE_HEAP_BINDING, RESOURCE_HEAP_STORAGE_IMAGE_SET, RasterizerFlags,
    RecordedGpuOp, RenderTargetBlendSummary, ResourceHeapSetHandle, ResourceHeapUpdate,
    ShaderStage, StencilOp, StencilOpSummary,
};

use super::super::{GatedDevice, must};
use super::rig::create_layout;
use super::shaders::{constant_depth_vertex, shader_builder, stage};
use crate::resource_heap_set::ResourceHeapUpdateContext;

pub(super) const SIDE: u32 = 8;
pub(super) const TEXELS: u32 = SIDE * SIDE;

pub(super) fn create_heap(rig: &mut GatedDevice, count: u32) -> ResourceHeapSetHandle {
    let ctx = rig.ctx.allocator_context();
    let null_desc = rig.memory.commands.null_descriptor();
    must(
        rig.memory
            .resource_heaps
            .create(&ctx, &mut rig.memory.allocator, null_desc, count),
        "create resource heap",
    )
}

pub(super) fn update_heap(
    rig: &mut GatedDevice,
    heap: ResourceHeapSetHandle,
    updates: &[ResourceHeapUpdate],
) {
    let buffer_limits = rig.memory.commands.buffer_descriptor_limits();
    let null_descriptor = rig.memory.commands.null_descriptor();
    let mut ctx = ResourceHeapUpdateContext {
        device: &rig.ctx.device,
        completion: &rig.ctx.completion,
        buffers: &mut rig.memory.buffers,
        images: &mut rig.memory.images,
        buffer_limits,
        null_descriptor,
        atom_size: rig.atom_size,
    };
    must(
        rig.memory.resource_heaps.update(&mut ctx, heap, updates),
        "update resource heap",
    );
}

pub(super) fn storage_fill_shader(use_heap: bool, fill_value: f32) -> CompiledShaderStage {
    let mut b = shader_builder();
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    if use_heap {
        b.extension("SPV_EXT_descriptor_indexing");
        b.capability(spirv::Capability::RuntimeDescriptorArray);
    }
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let u32_ty = b.type_int(32, 0);
    let f32_ty = b.type_float(32, None);
    let uvec2_ty = b.type_vector(u32_ty, 2);
    let uvec3_ty = b.type_vector(u32_ty, 3);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let img_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        2,
        spirv::ImageFormat::Unknown,
        None,
    );
    let img_ptr_ty = b.type_pointer(None, spirv::StorageClass::UniformConstant, img_ty);
    let var = if use_heap {
        let arr_ty = b.type_runtime_array(img_ty);
        let arr_ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, arr_ty);
        let var = b.variable(arr_ptr, None, spirv::StorageClass::UniformConstant, None);
        b.decorate(
            var,
            spirv::Decoration::DescriptorSet,
            [Operand::LiteralBit32(RESOURCE_HEAP_STORAGE_IMAGE_SET)],
        );
        b.decorate(
            var,
            spirv::Decoration::Binding,
            [Operand::LiteralBit32(RESOURCE_HEAP_BINDING)],
        );
        var
    } else {
        let var = b.variable(img_ptr_ty, None, spirv::StorageClass::UniformConstant, None);
        b.decorate(
            var,
            spirv::Decoration::DescriptorSet,
            [Operand::LiteralBit32(0)],
        );
        b.decorate(var, spirv::Decoration::Binding, [Operand::LiteralBit32(0)]);
        var
    };
    b.decorate(var, spirv::Decoration::NonReadable, []);
    let in_ptr = b.type_pointer(None, spirv::StorageClass::Input, uvec3_ty);
    let gid_var = b.variable(in_ptr, None, spirv::StorageClass::Input, None);
    b.decorate(
        gid_var,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    let c0 = b.constant_bit32(u32_ty, 0);
    let val = b.constant_bit32(f32_ty, fill_value.to_bits());
    let texel = b.constant_composite(vec4_ty, [val; 4]);
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "entry",
    );
    must(b.begin_block(None).map(drop), "block");
    let gid = must(b.load(uvec3_ty, None, gid_var, None, []), "gid");
    let pos = must(b.vector_shuffle(uvec2_ty, None, gid, gid, [0, 1]), "pos");
    let target_ptr = if use_heap {
        must(b.access_chain(img_ptr_ty, None, var, [c0]), "slot0")
    } else {
        var
    };
    let img = must(b.load(img_ty, None, target_ptr, None, []), "img");
    must(b.image_write(img, pos, texel, None, []), "write");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        entry,
        "main",
        [var, gid_var],
    );
    b.execution_mode(entry, spirv::ExecutionMode::LocalSize, [SIDE, SIDE, 1]);
    stage(ShaderStage::Compute, b)
}

pub(super) fn graphics_storage_write_fragment(fill_value: f32) -> CompiledShaderStage {
    let mut b = shader_builder();
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let u32_ty = b.type_int(32, 0);
    let f32_ty = b.type_float(32, None);
    let coord_u_ty = b.type_vector(u32_ty, 2);
    let frag_xy_ty = b.type_vector(f32_ty, 2);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let dst_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        2,
        spirv::ImageFormat::Unknown,
        None,
    );
    let dst_ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, dst_ty);
    let dst_var = b.variable(dst_ptr, None, spirv::StorageClass::UniformConstant, None);
    b.decorate(
        dst_var,
        spirv::Decoration::DescriptorSet,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(
        dst_var,
        spirv::Decoration::Binding,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(dst_var, spirv::Decoration::NonReadable, []);
    let in_ptr = b.type_pointer(None, spirv::StorageClass::Input, vec4_ty);
    let coord_var = b.variable(in_ptr, None, spirv::StorageClass::Input, None);
    b.decorate(
        coord_var,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::FragCoord)],
    );
    let out_ptr = b.type_pointer(None, spirv::StorageClass::Output, vec4_ty);
    let out_var = b.variable(out_ptr, None, spirv::StorageClass::Output, None);
    b.decorate(
        out_var,
        spirv::Decoration::Location,
        [Operand::LiteralBit32(0)],
    );
    let val = b.constant_bit32(f32_ty, fill_value.to_bits());
    let zero_f = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let one_f = b.constant_bit32(f32_ty, 1.0f32.to_bits());
    let texel = b.constant_composite(vec4_ty, [val; 4]);
    let color = b.constant_composite(vec4_ty, [zero_f, zero_f, zero_f, one_f]);
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "entry",
    );
    must(b.begin_block(None).map(drop), "block");
    let frag = must(b.load(vec4_ty, None, coord_var, None, []), "frag");
    let xy = must(b.vector_shuffle(frag_xy_ty, None, frag, frag, [0, 1]), "xy");
    let pos = must(b.convert_f_to_u(coord_u_ty, None, xy), "pos");
    let img = must(b.load(dst_ty, None, dst_var, None, []), "img");
    must(b.image_write(img, pos, texel, None, []), "write");
    must(b.store(out_var, color, None, []), "store");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::Fragment,
        entry,
        "main",
        [dst_var, coord_var, out_var],
    );
    b.execution_mode(entry, spirv::ExecutionMode::OriginUpperLeft, []);
    stage(ShaderStage::Fragment, b)
}

pub(super) fn graphics_compare_fragment() -> CompiledShaderStage {
    let mut b = shader_builder();
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let f32_ty = b.type_float(32, None);
    let vec2_ty = b.type_vector(f32_ty, 2);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let src_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        2,
        0,
        0,
        1,
        spirv::ImageFormat::Unknown,
        None,
    );
    let smp_ty = b.type_sampler();
    let combined_ty = b.type_sampled_image(src_ty);
    let src_ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, src_ty);
    let smp_ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, smp_ty);
    let src_var = b.variable(src_ptr, None, spirv::StorageClass::UniformConstant, None);
    let smp_var = b.variable(smp_ptr, None, spirv::StorageClass::UniformConstant, None);
    for (var, binding) in [(src_var, 0u32), (smp_var, 1)] {
        b.decorate(
            var,
            spirv::Decoration::DescriptorSet,
            [Operand::LiteralBit32(0)],
        );
        b.decorate(
            var,
            spirv::Decoration::Binding,
            [Operand::LiteralBit32(binding)],
        );
    }
    let out_ptr = b.type_pointer(None, spirv::StorageClass::Output, vec4_ty);
    let out_var = b.variable(out_ptr, None, spirv::StorageClass::Output, None);
    b.decorate(
        out_var,
        spirv::Decoration::Location,
        [Operand::LiteralBit32(0)],
    );
    let zero_f = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let half_f = b.constant_bit32(f32_ty, 0.5f32.to_bits());
    let uv = b.constant_composite(vec2_ty, [half_f, half_f]);
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "entry",
    );
    must(b.begin_block(None).map(drop), "block");
    let img = must(b.load(src_ty, None, src_var, None, []), "img");
    let smp = must(b.load(smp_ty, None, smp_var, None, []), "smp");
    let combined = must(b.sampled_image(combined_ty, None, img, smp), "comb");
    let cmp = must(
        b.image_sample_dref_explicit_lod(
            f32_ty,
            None,
            combined,
            uv,
            half_f,
            spirv::ImageOperands::LOD,
            [Operand::IdRef(zero_f)],
        ),
        "dref",
    );
    let color = must(b.composite_construct(vec4_ty, None, [cmp; 4]), "color");
    must(b.store(out_var, color, None, []), "store");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::Fragment,
        entry,
        "main",
        [src_var, smp_var, out_var],
    );
    b.execution_mode(entry, spirv::ExecutionMode::OriginUpperLeft, []);
    stage(ShaderStage::Fragment, b)
}

pub(super) fn color_draw_pipeline(
    rig: &GatedDevice,
    bindings: Vec<DescriptorBindingSpec>,
    fragment: CompiledShaderStage,
) -> PipelineHandle {
    let layout = create_layout(
        rig,
        &PipelineLayoutDesc {
            bindings,
            push_constant_bytes: 4,
        },
    );
    let target = RenderTargetBlendSummary {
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
    let face = StencilOpSummary {
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        func: CompareOp::Always,
    };
    let desc = PipelineStateDescriptor {
        pipeline_digest: ContentDigest::default(),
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
            render_targets: [target; 8],
        },
        rasterizer: PipelineRasterizerSummary {
            fill_mode: FillMode::Solid,
            cull_mode: CullMode::None,
            depth_bias: 0,
            depth_bias_clamp_bits: 0,
            slope_scaled_depth_bias_bits: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
            flags: RasterizerFlags::DEPTH_CLIP_ENABLE,
        },
        depth_stencil: PipelineDepthStencilSummary {
            depth_func: CompareOp::Always,
            stencil_read_mask: 0,
            stencil_write_mask: 0,
            front_face: face,
            back_face: face,
            flags: DepthStencilFlags::empty(),
        },
        input_elements: Vec::new(),
        stream_output: PipelineStreamOutputSummary::default(),
        view_instancing: PipelineViewInstancingSummary::default(),
        sample_mask: u32::MAX,
        flags: 0,
    };
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        vertex_strides: Vec::new(),
        index_format: PixelFormat::Unknown,
        bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
        bound_dsv_format: PixelFormat::Unknown,
    };
    must(
        rig.pipelines.create_monolithic_graphics_pipeline(
            &rig.ctx.device,
            &rig.ctx.capabilities,
            &desc,
            &variant,
            &[constant_depth_vertex(), fragment],
            layout,
        ),
        "create color draw pipeline",
    )
    .handle
}

pub(super) fn fill_clear(image: ImageHandle, format: PixelFormat, red: f32) -> RecordedGpuOp {
    RecordedGpuOp::ClearColorImage(ClearColorOp {
        image,
        view_format: format,
        color: [red, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    })
}
