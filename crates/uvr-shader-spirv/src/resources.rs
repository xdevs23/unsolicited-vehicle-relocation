// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rspirv::dr::Builder;
use spirv::{Decoration, ExecutionModel, StorageClass, Word};
use uvr_gfx_core::{ImageComponentType, ImageViewKind};
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BindingCount, BuiltInKind,
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, ImageDim, IrModule, IrType,
    RESOURCE_HEAP_STRIDE_BINDING, ResourceBinding, ResourceKind, ScalarType, ShaderError,
    ShaderStage,
};

use crate::coherent_memory::declare_coherent_word_block;
use crate::emit_code_data::{CodeDataVar, declare_code_data};
use crate::policy::LoweringPlan;
use crate::policy_scan::{BufferStrideUsage, ResourceHeapSampledKey, ResourceHeapStorageKey};
use crate::resources_buffers::{declare_buffers, declare_storage_buffer};
pub use crate::resources_caps::{emit_capabilities_and_extensions, emit_execution_modes};
use crate::resources_images::{declare_images_and_samplers, declare_resource_heap_buffers};
use crate::resources_io::declare_io_and_builtins;
use crate::resources_mesh::{MeshResources, declare_mesh_resources};
use crate::types::TypeCache;

#[derive(Debug, Clone, Copy)]
pub enum BufferVar {
    StorageBuffer(Word),
    UniformBuffer(Word),
    PushConstant(Word),
}

#[derive(Debug, Clone, Copy)]
pub struct SampledTextureVar {
    pub var: Word,
    pub image_ty: Word,
    pub sampled_image_ty: Word,
    pub dim: ImageDim,
    pub sampled_scalar: ScalarType,
}

#[derive(Debug, Clone, Copy)]
pub struct StorageTextureVar {
    pub var: Word,
    pub image_ty: Word,
    pub dim: ImageDim,
    pub sampled_scalar: ScalarType,
}

#[derive(Debug, Clone, Copy)]
pub struct InterfaceVar {
    pub var: Word,
    pub var_ir_ty: IrType,
}

#[derive(Debug, Default)]
pub struct Resources {
    pub read_buffers: BTreeMap<u32, BufferVar>,
    pub write_buffers: BTreeMap<u32, Word>,
    pub sampled_textures: BTreeMap<u32, SampledTextureVar>,
    pub storage_textures: BTreeMap<u32, StorageTextureVar>,
    pub image_component_types: BTreeMap<(u32, u32), ImageComponentType>,
    pub image_view_kinds: BTreeMap<(u32, u32), ImageViewKind>,
    pub samplers: BTreeMap<u32, (Word, Word)>,
    pub sampler_heap: Option<(Word, Word)>,
    pub resource_heap_buffers: Option<Word>,
    pub resource_heap_buffer_struct_ty: Option<Word>,
    pub resource_heap_sampled_images: BTreeMap<ResourceHeapSampledKey, SampledTextureVar>,
    pub resource_heap_storage_images: BTreeMap<ResourceHeapStorageKey, StorageTextureVar>,
    pub resource_heap_stride_table_var: Option<Word>,
    pub push_constant_var: Option<Word>,
    pub push_constant_dwords: u32,
    pub shared_var: Option<Word>,
    pub(crate) code_data: Option<CodeDataVar>,
    pub global_va_table_var: Option<Word>,
    pub coherent_word_block_ty: Option<Word>,
    pub buffer_stride_table_var: Option<Word>,
    pub inputs: BTreeMap<u32, InterfaceVar>,
    pub outputs: BTreeMap<u32, InterfaceVar>,
    pub loaded_builtins: BTreeMap<BuiltInKind, (Word, IrType)>,
    pub stored_builtins: BTreeMap<BuiltInKind, (Word, IrType)>,
    pub base_vertex_var: Option<Word>,
    pub base_instance_var: Option<Word>,
    pub sample_mask_var: Option<Word>,
    pub subgroup_local_id_var: Option<Word>,
    pub subgroup_size_var: Option<Word>,
    pub helper_invocation_var: Option<Word>,
    pub mesh: Option<MeshResources>,
    pub interface_vars: Vec<Word>,
}

const fn scalar_to_image_component_type(scalar: ScalarType) -> ImageComponentType {
    match scalar {
        ScalarType::U32 => ImageComponentType::Uint,
        ScalarType::I32 => ImageComponentType::Sint,
        _ => ImageComponentType::Float,
    }
}

const fn image_dim_to_view_kind(dim: ImageDim) -> ImageViewKind {
    match dim {
        ImageDim::D1 => ImageViewKind::Dim1D,
        ImageDim::D1Array => ImageViewKind::Dim1DArray,
        ImageDim::D2 => ImageViewKind::Dim2D,
        ImageDim::D2Array => ImageViewKind::Dim2DArray,
        ImageDim::D2Msaa => ImageViewKind::Dim2DMs,
        ImageDim::D2MsaaArray => ImageViewKind::Dim2DArrayMs,
        ImageDim::D3 => ImageViewKind::Dim3D,
        ImageDim::Cube => ImageViewKind::Cube,
    }
}

impl Resources {
    pub fn record_image_metadata(
        &mut self,
        binding: ResourceBinding,
        dim: ImageDim,
        scalar: ScalarType,
        uses_dref: bool,
        is_atomic: bool,
    ) {
        let key = (binding.set, binding.binding);
        let component = if is_atomic {
            if scalar == ScalarType::U64 {
                ImageComponentType::AtomicUint64
            } else {
                ImageComponentType::AtomicUint
            }
        } else if uses_dref {
            ImageComponentType::DepthCompare
        } else {
            scalar_to_image_component_type(scalar)
        };
        self.image_component_types.extend([(key, component)]);
        self.image_view_kinds
            .extend([(key, image_dim_to_view_kind(dim))]);
    }
}

pub fn declare_resources(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
) -> Result<Resources, ShaderError> {
    let mut res = Resources::default();
    declare_buffers(builder, types, module, plan, &mut res)?;
    declare_resource_heap_buffers(builder, types, plan, &mut res);
    declare_images_and_samplers(builder, types, module, plan, &mut res)?;

    if plan.usage.uses_global_memory {
        let binding = ResourceBinding::new(
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            GLOBAL_VA_TABLE_BINDING,
            ResourceKind::GlobalVaTable,
            BindingCount::Fixed(1),
        );
        let var = declare_storage_buffer(
            builder,
            types,
            binding,
            &[Decoration::NonWritable],
            &mut res.interface_vars,
        );
        res.global_va_table_var = Some(var);
        if plan.usage.coherent.global_memory {
            res.coherent_word_block_ty = Some(declare_coherent_word_block(builder, types));
        }
    }

    if plan.usage.buffer_stride_table == BufferStrideUsage::Used {
        let binding = ResourceBinding::new(
            BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
            BUFFER_STRIDE_TABLE_BINDING,
            ResourceKind::BufferStrideTable,
            BindingCount::Fixed(1),
        );
        let var = declare_storage_buffer(
            builder,
            types,
            binding,
            &[Decoration::NonWritable],
            &mut res.interface_vars,
        );
        res.buffer_stride_table_var = Some(var);
    }

    if plan.usage.resource_heap_stride_table == crate::policy_scan::BufferStrideUsage::Used {
        let binding = ResourceBinding::new(
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            RESOURCE_HEAP_STRIDE_BINDING,
            ResourceKind::ResourceHeapStrideTable,
            BindingCount::Fixed(1),
        );
        let var = declare_storage_buffer(
            builder,
            types,
            binding,
            &[Decoration::NonWritable],
            &mut res.interface_vars,
        );
        res.resource_heap_stride_table_var = Some(var);
    }

    if plan.usage.uses_shared_memory {
        let u32_ty = types.scalar_ty(builder, ScalarType::U32);
        let len_const = types.const_u32(builder, plan.shared_mem_words);
        let arr_id = builder.id();
        let arr_ty = builder.type_array_id(Some(arr_id), u32_ty, len_const);
        let ptr_ty = types.pointer_ty(builder, StorageClass::Workgroup, arr_ty);
        let var = builder.variable(ptr_ty, None, StorageClass::Workgroup, None);
        res.interface_vars.push(var);
        res.shared_var = Some(var);
    }

    res.code_data = declare_code_data(builder, types, module, &mut res.interface_vars)?;
    declare_io_and_builtins(builder, types, module, plan, &mut res)?;
    declare_mesh_resources(builder, types, module, plan, &mut res)?;
    Ok(res)
}

#[must_use]
pub const fn execution_model_for_stage(stage: ShaderStage) -> ExecutionModel {
    match stage {
        ShaderStage::Vertex => ExecutionModel::Vertex,
        ShaderStage::TessellationControl => ExecutionModel::TessellationControl,
        ShaderStage::TessellationEvaluation => ExecutionModel::TessellationEvaluation,
        ShaderStage::Geometry => ExecutionModel::Geometry,
        ShaderStage::Task => ExecutionModel::TaskEXT,
        ShaderStage::Mesh => ExecutionModel::MeshEXT,
        ShaderStage::Fragment => ExecutionModel::Fragment,
        ShaderStage::Compute => ExecutionModel::GLCompute,
    }
}
