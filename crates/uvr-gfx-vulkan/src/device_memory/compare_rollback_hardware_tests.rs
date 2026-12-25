// SPDX-License-Identifier: MIT

use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use uvr_gfx_core::{
    BindDescriptorsOp, BufferCopyOp, BufferDesc, BufferHandle, BufferImageCopyOp, BufferUsageFlags,
    ClearColorOp, CompareOp, CompiledShaderStage, DescriptorBindingKind, DescriptorBindingShape,
    DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef, DeviceOpenRequest,
    DispatchOp, GfxError, GraphicsDevice, ImageComponentType, ImageDesc, ImageDimension,
    ImageHandle, ImageUsageFlags, ImageViewKind, MemoryRole, PipelineHandle, PipelineLayoutDesc,
    PipelineStageMask, PixelFormat, QueueRole, RecordedGpuOp, SamplerAddressMode,
    SamplerBorderColor, SamplerDesc, SamplerFilter, ShaderStage,
};

use crate::device::VulkanDevice;
use crate::instance::VulkanInstance;
use crate::probe::probe_and_select_device;

const SIDE: u32 = 4;
const TEXELS: usize = (SIDE * SIDE) as usize;

fn must<T, E: std::fmt::Debug>(result: Result<T, E>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{what}: {err:?}"),
    }
}

fn nz(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).unwrap_or(NonZeroU32::MIN)
}

fn declare_uniform_binding(b: &mut Builder, binding: u32, ty: u32) -> u32 {
    let ptr = b.type_pointer(None, spirv::StorageClass::UniformConstant, ty);
    let var = b.variable(ptr, None, spirv::StorageClass::UniformConstant, None);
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
    var
}

fn compare_compute_shader() -> CompiledShaderStage {
    let mut b = Builder::new();
    b.set_version(1, 5);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::StorageImageWriteWithoutFormat);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, []);
    let u32_ty = b.type_int(32, 0);
    let f32_ty = b.type_float(32, None);
    let coord_u_ty = b.type_vector(u32_ty, 2);
    let gid_u_ty = b.type_vector(u32_ty, 3);
    let uv_f_ty = b.type_vector(f32_ty, 2);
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
    let smp_ty = b.type_sampler();
    let comb_ty = b.type_sampled_image(src_ty);
    let [src_var, smp_var, dst_var] = [
        declare_uniform_binding(&mut b, 0, src_ty),
        declare_uniform_binding(&mut b, 1, smp_ty),
        declare_uniform_binding(&mut b, 2, dst_ty),
    ];
    b.decorate(dst_var, spirv::Decoration::NonReadable, []);
    let gid_ptr = b.type_pointer(None, spirv::StorageClass::Input, gid_u_ty);
    let gid_var = b.variable(gid_ptr, None, spirv::StorageClass::Input, None);
    b.decorate(
        gid_var,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    let zero_f = b.constant_bit32(f32_ty, 0.0_f32.to_bits());
    let half_f = b.constant_bit32(f32_ty, 0.5_f32.to_bits());
    let uv = b.constant_composite(uv_f_ty, [half_f, half_f]);
    let entry = must(
        b.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty),
        "entry",
    );
    must(b.begin_block(None).map(drop), "block");
    let gid = must(b.load(gid_u_ty, None, gid_var, None, []), "gid");
    let pos = must(b.vector_shuffle(coord_u_ty, None, gid, gid, [0, 1]), "pos");
    let img = must(b.load(src_ty, None, src_var, None, []), "img");
    let smp = must(b.load(smp_ty, None, smp_var, None, []), "smp");
    let comb = must(b.sampled_image(comb_ty, None, img, smp), "comb");
    let cmp = must(
        b.image_sample_dref_explicit_lod(
            f32_ty,
            None,
            comb,
            uv,
            half_f,
            spirv::ImageOperands::LOD,
            [Operand::IdRef(zero_f)],
        ),
        "dref",
    );
    let out = must(b.composite_construct(vec4_ty, None, [cmp; 4]), "out");
    let dst = must(b.load(dst_ty, None, dst_var, None, []), "dst");
    must(b.image_write(dst, pos, out, None, []), "write");
    must(b.ret(), "ret");
    must(b.end_function(), "end");
    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        entry,
        "main",
        [src_var, smp_var, dst_var, gid_var],
    );
    b.execution_mode(entry, spirv::ExecutionMode::LocalSize, [SIDE, SIDE, 1]);
    CompiledShaderStage {
        stage: ShaderStage::Compute,
        entry_point: String::from("main"),
        spirv_words: b.module().assemble(),
        required_subgroup_size: None,
        require_full_subgroups: false,
    }
}

fn nearest_compare_sampler() -> SamplerDesc {
    SamplerDesc {
        min_filter: SamplerFilter::Nearest,
        mag_filter: SamplerFilter::Nearest,
        mipmap_mode: SamplerFilter::Nearest,
        address_u: SamplerAddressMode::ClampToEdge,
        address_v: SamplerAddressMode::ClampToEdge,
        address_w: SamplerAddressMode::ClampToEdge,
        mip_lod_bias_bits: 0,
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: Some(CompareOp::LessOrEqual),
        min_lod_bits: 0,
        max_lod_bits: 0,
        border_color: SamplerBorderColor::TransparentBlack,
    }
}

fn open_vulkan_device() -> VulkanDevice {
    let instance = Arc::new(must(VulkanInstance::new(false), "create instance"));
    let probed = must(
        probe_and_select_device(&instance, None, false),
        "select device",
    );
    let request = DeviceOpenRequest {
        enable_presentation: false,
        preferred_device_uuid: None,
        run_pipeline_cache_probe: false,
    };
    must(
        VulkanDevice::open(instance, probed, &request),
        "open vulkan device",
    )
}

fn create_compare_pipeline(device: &dyn GraphicsDevice) -> PipelineHandle {
    let layout = must(
        device.create_pipeline_layout(&PipelineLayoutDesc {
            bindings: vec![
                DescriptorBindingSpec {
                    set: 0,
                    binding: 0,
                    kind: DescriptorBindingKind::SampledTexture,
                    count: 1,
                    stages: PipelineStageMask::COMPUTE,
                    shape: DescriptorBindingShape::Fixed,
                    image_component_type: Some(ImageComponentType::DepthCompare),
                    image_view_kind: Some(ImageViewKind::Dim2D),
                },
                DescriptorBindingSpec {
                    set: 0,
                    binding: 1,
                    kind: DescriptorBindingKind::Sampler,
                    count: 1,
                    stages: PipelineStageMask::COMPUTE,
                    shape: DescriptorBindingShape::Fixed,
                    image_component_type: None,
                    image_view_kind: None,
                },
                DescriptorBindingSpec {
                    set: 0,
                    binding: 2,
                    kind: DescriptorBindingKind::StorageTexture,
                    count: 1,
                    stages: PipelineStageMask::COMPUTE,
                    shape: DescriptorBindingShape::Fixed,
                    image_component_type: Some(ImageComponentType::Float),
                    image_view_kind: Some(ImageViewKind::Dim2D),
                },
            ],
            push_constant_bytes: 0,
        }),
        "create layout",
    );
    must(
        device.create_compute_pipeline(&compare_compute_shader(), layout),
        "create pipeline",
    )
    .handle
}

fn submit_and_wait(device: &dyn GraphicsDevice, ops: &[RecordedGpuOp], label: &str) {
    let ticket = must(device.submit_ops(QueueRole::Graphics, ops, &[]), label);
    must(device.wait_ticket(ticket), label);
}

fn compare_ops(
    pipeline: PipelineHandle,
    source: ImageHandle,
    target: ImageHandle,
) -> Vec<RecordedGpuOp> {
    vec![
        RecordedGpuOp::BindComputePipeline(pipeline),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline,
            is_compute: true,
            writes: vec![
                DescriptorBindingWrite {
                    set: 0,
                    binding: 0,
                    resource: DescriptorResourceRef::Image {
                        image: source,
                        view: None,
                    },
                },
                DescriptorBindingWrite {
                    set: 0,
                    binding: 1,
                    resource: DescriptorResourceRef::Sampler(nearest_compare_sampler()),
                },
                DescriptorBindingWrite {
                    set: 0,
                    binding: 2,
                    resource: DescriptorResourceRef::Image {
                        image: target,
                        view: None,
                    },
                },
            ],
            sampler_heap: None,
            resource_heap: None,
        }),
        RecordedGpuOp::Dispatch(DispatchOp {
            group_x: 1,
            group_y: 1,
            group_z: 1,
        }),
    ]
}

#[test]
#[ignore = "requires a Vulkan device"]
fn failed_submit_through_memory_backend_does_not_commit_compare_mirror_sync() {
    let device = open_vulkan_device();
    let pipeline = create_compare_pipeline(&device);
    let img_desc = |format| ImageDesc {
        dimension: ImageDimension::Tex2D,
        width: nz(SIDE),
        height: nz(SIDE),
        depth_or_layers: nz(1),
        mip_levels: nz(1),
        format,
        sample_count: nz(1),
        usage: ImageUsageFlags::SAMPLED
            | ImageUsageFlags::STORAGE
            | ImageUsageFlags::TRANSFER_SRC
            | ImageUsageFlags::TRANSFER_DST,
    };
    let source = must(
        device.create_image(&img_desc(PixelFormat::R32Float)),
        "create source",
    );
    let target = must(
        device.create_image(&img_desc(PixelFormat::Rgba32Float)),
        "create target",
    );
    let readback_bytes = u64::try_from(TEXELS * 16).unwrap_or(16);
    let readback = must(
        device.create_buffer(&BufferDesc {
            size: NonZeroU64::new(readback_bytes).unwrap_or(NonZeroU64::MIN),
            usage: BufferUsageFlags::TRANSFER_DST,
            role: MemoryRole::Readback,
        }),
        "create readback",
    );

    let mut submit1 = vec![RecordedGpuOp::ClearColorImage(ClearColorOp {
        image: source,
        view_format: PixelFormat::R32Float,
        color: [0.2, 0.0, 0.0, 0.0],
        rects: Vec::new(),
    })];
    submit1.extend(compare_ops(pipeline, source, target));
    submit_and_wait(&device, &submit1, "submit 1");

    submit_and_wait(
        &device,
        &[RecordedGpuOp::ClearColorImage(ClearColorOp {
            image: source,
            view_format: PixelFormat::R32Float,
            color: [0.8, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        })],
        "submit 2",
    );

    let bogus_handle = BufferHandle::new(NonZeroU64::MAX);
    let mut failing = compare_ops(pipeline, source, target);
    failing.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
        src: bogus_handle,
        src_offset: 0,
        dst: readback,
        dst_offset: 0,
        size: 16,
    }));
    let fail_res = device.submit_ops(QueueRole::Graphics, &failing, &[]);
    assert_eq!(
        fail_res,
        Err(GfxError::InvalidBufferHandle {
            handle: bogus_handle,
        })
    );

    let mut submit4 = compare_ops(pipeline, source, target);
    submit4.push(RecordedGpuOp::CopyImageToBuffer(BufferImageCopyOp {
        buffer: readback,
        buffer_offset: 0,
        row_length_texels: 0,
        image_height_texels: 0,
        image: target,
        mip_level: 0,
        array_layer: 0,
        image_offset: [0; 3],
        image_extent: [SIDE, SIDE, 1],
    }));
    submit_and_wait(&device, &submit4, "submit 4");
}
