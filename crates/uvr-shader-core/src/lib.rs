// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::any;
use std::collections::BTreeMap;
use std::sync::Arc;

pub mod error;
pub mod ir;
mod ir_buffer;
pub mod ir_cfg;
mod ir_code_data;
mod ir_const_bits;
mod ir_const_eval;
mod ir_const_float;
mod ir_image;
mod ir_lane_eval;
pub mod ir_opt;
mod ir_opt_algebra;
mod ir_opt_algebra_bits;
mod ir_opt_cfg;
mod ir_opt_cfg_struct;
mod ir_opt_gvn;
mod ir_opt_licm;
mod ir_opt_local;
mod ir_opt_mem;
mod ir_opt_sccp;
mod ir_rewrite;
mod ir_subgroup;
mod ir_uses;
pub mod ir_value_equiv;
pub mod ir_verify;
mod ir_verify_buffer;
mod ir_verify_error;
mod ir_verify_image;
mod ir_verify_ops;
mod ir_verify_types;
mod ir_wave_reduce;
pub mod profile;
mod profile_codec;
mod profile_policies;
pub mod stage;
pub mod target;
pub mod user_data;

#[cfg(test)]
mod tests_image_load_lod;
#[cfg(test)]
mod tests_ir_code_data;
#[cfg(test)]
mod tests_ir_equiv;
#[cfg(test)]
mod tests_ir_guest_address;
#[cfg(test)]
mod tests_ir_interp;
#[cfg(test)]
mod tests_ir_interp_alu;
#[cfg(test)]
mod tests_ir_interp_ops;
#[cfg(test)]
mod tests_ir_opt;
#[cfg(test)]
mod tests_ir_opt_coherent;
#[cfg(test)]
mod tests_ir_opt_hardening;
#[cfg(test)]
mod tests_ir_opt_sccp;
#[cfg(test)]
mod tests_ir_opt_tier2;
#[cfg(test)]
mod tests_ir_verify;
#[cfg(test)]
mod tests_ir_verify_hardening;
#[cfg(test)]
mod tests_profile;

pub use error::{
    CodeDataErrorKind, ContainerErrorKind, DecodeErrorKind, EmissionErrorKind, IrErrorKind,
    ShaderError,
};
pub use ir::{
    AtomicOp, BinaryOp, BlockId, BufferFormatAccess, BuiltInKind, CodeDataTable, ComparePredicate,
    FormatRegisterWidth, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod, IndexUniformity,
    IrBlock, IrInst, IrModule, IrOp, IrType, MemoryScope, ResourceRef, SamplerRef, ScalarType,
    SubgroupOp, SubgroupReduceOp, UnaryOp, ValueId,
};
pub use ir_opt::{
    OptimizationConfig, OptimizationPass, OptimizationProfile, OptimizationReport, optimize_module,
    optimize_module_with_config, profile_passes, run_pass,
};
pub use ir_value_equiv::{ExprId, ValueEquiv};
pub use ir_verify::{IrVerifyError, verify_module};
pub use ir_wave_reduce::reduce_whole_wave_ladders;
pub use profile::{
    AdaptationGoal, BranchLoweringPolicy, ControlFlowPolicy, FullSubgroupPolicy, LoopControlPolicy,
    LoweringObservation, LoweringProfile, ObservedProfileComparison, PolicyMeasurement,
    PrecisionFlags, PrecisionPolicy, ProfileDecodeError, RelaxedPrecisionMode,
    SelectLoweringPolicy, StageSubgroupWidth, SubgroupPolicy, WaveNarrowingPolicy,
    is_low_precision_render_target,
};
pub use stage::{
    BindingCount, CompareOp, FragmentExecutionControl, FragmentOutputScalar, FragmentOutputTypes,
    InterpolationMode, MeshContract, MeshOutputParam, MeshOutputTopology, PsConservativeZ,
    PsInterpolantDesc, PsStageContract, RectListVaryingDesc, RegisterContract, ResourceBinding,
    ResourceKind, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter, ShaderStage,
    VertexInputSemantic, VsInputAttr, VsOutputAttr, VsStageContract, WaveSize,
};
pub use target::{LoweringFeatureFlags, LoweringTarget};
pub use user_data::{
    BUFFER_ELEMENT_STRIDE_BITS, BUFFER_FORMAT_NUMERIC_BITS, BUFFER_STRIDE_TABLE_BINDING,
    BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD,
    BUFFER_STRIDE_TABLE_GUEST_ADDRESS_DWORDS, BUFFER_STRIDE_TABLE_HEADER_BYTES,
    BUFFER_STRIDE_TABLE_HEADER_DWORDS, BUFFER_STRIDE_TABLE_LANE_BASE_DWORD,
    BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD, BUFFER_STRIDE_TABLE_LANE_DWORDS,
    BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD, BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD,
    BUFFER_STRIDE_TABLE_ZERO_DWORD, BufferComponentField, BufferElement, BufferFormat,
    BufferFormatLayout, BufferNumericFormat, BufferStrideTableEntry,
    COMPUTE_SPILL_TABLE_FIRST_SGPR, D3D12_MAX_ROOT_COST, DESCRIPTOR_BINDING_PARAM_STRIDE,
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GLOBAL_VA_TABLE_ENTRY_BYTES,
    GLOBAL_VA_TABLE_ENTRY_DWORDS, GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD,
    GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD, GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD,
    GLOBAL_VA_TABLE_HEADER_BYTES, GLOBAL_VA_TABLE_HEADER_DWORDS,
    GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD, GLOBAL_VA_TABLE_HEADER_HEAP_SLOT_COUNT_DWORD,
    GlobalVaTableEntry, GlobalVaTableHeader, HEAP_SLOT_KEY_BASE, HEAP_SLOT_KEY_STRIDE,
    RESOURCE_HEAP_BINDING, RESOURCE_HEAP_META_STRIDE_BYTES, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    RESOURCE_HEAP_STRIDE_BINDING, RootArgumentKind, RootArgumentLayout, SAMPLER_HEAP_BINDING,
    SAMPLER_HEAP_DESCRIPTOR_SET, UserSgprContent, UserSgprLayout, UserSgprSlot,
    decode_resource_binding, pack_buffer_stride_table,
};
use uvr_gfx_core::{ImageComponentType, ImageViewKind, PipelineResolverFactory};
use uvr_registry_core::{Capability, LayerStore, RegistryError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedContainer {
    pub stage: ShaderStage,
    pub hw_stage: ShaderStage,
    pub bytecode: Vec<u8>,
    pub bindings: Vec<ResourceBinding>,
    pub register_contract: RegisterContract,
    pub user_sgpr_layout: UserSgprLayout,
    pub content_digest: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvBinary {
    pub stage: ShaderStage,
    pub words: Vec<u32>,
    pub entry_point: String,
    pub required_subgroup_size: Option<u32>,
    pub require_full_subgroups: bool,
    pub workgroup_x_divisor: u32,
    pub image_component_types: BTreeMap<(u32, u32), ImageComponentType>,
    pub image_view_kinds: BTreeMap<(u32, u32), ImageViewKind>,
}

pub trait ContainerDecoder: Send + Sync {
    fn format_name(&self) -> &'static str;
    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError>;

    fn estimate_bytecode_bytes(&self, raw: &[u8]) -> Option<u64> {
        u64::try_from(raw.len()).ok()
    }
}

pub trait IsaLifter: Send + Sync {
    fn lift(
        &self,
        container: &DecodedContainer,
        root_layout: Option<&RootArgumentLayout>,
    ) -> Result<IrModule, ShaderError>;
}

pub trait SpirvEmitter: Send + Sync {
    fn emit_with_profile(
        &self,
        module: &IrModule,
        profile: &LoweringProfile,
    ) -> Result<SpirvBinary, ShaderError>;

    fn emit(&self, module: &IrModule, target: &LoweringTarget) -> Result<SpirvBinary, ShaderError> {
        self.emit_with_profile(module, &LoweringProfile::from_target(*target))
    }

    fn emit_rectlist_geometry(
        &self,
        _outputs: &[RectListVaryingDesc],
    ) -> Result<SpirvBinary, ShaderError> {
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Geometry,
            reason: EmissionErrorKind::UnsupportedStage,
        })
    }
}

fn take_single<C: Capability>(store: &mut LayerStore) -> Result<C::Object, RegistryError> {
    let mut items = store.take_all::<C>()?;
    match items.len() {
        1 => items.pop().ok_or(RegistryError::Missing {
            type_name: any::type_name::<C>(),
        }),
        0 => Err(RegistryError::Missing {
            type_name: any::type_name::<C>(),
        }),
        count => Err(RegistryError::Ambiguous {
            type_name: any::type_name::<C>(),
            count,
        }),
    }
}

pub struct ShaderStageTools {
    pub decoders: Vec<Box<dyn ContainerDecoder>>,
    pub lifter: Box<dyn IsaLifter>,
    pub emitter: Box<dyn SpirvEmitter>,
}

impl ShaderStageTools {
    pub fn from_store(store: &mut LayerStore) -> Result<Self, RegistryError> {
        let decoders = store.take_all::<ContainerDecoderSlot>()?;
        let lifter = take_single::<IsaLifterSlot>(store)?;
        let emitter = take_single::<SpirvEmitterSlot>(store)?;
        Ok(Self {
            decoders,
            lifter,
            emitter,
        })
    }
}

pub trait PipelineCompiler: Send + Sync {
    fn build_resolver_factory(&self, tools: ShaderStageTools) -> Arc<dyn PipelineResolverFactory>;
}

pub struct ContainerDecoderSlot;

impl Capability for ContainerDecoderSlot {
    type Object = Box<dyn ContainerDecoder>;
}

pub struct IsaLifterSlot;

impl Capability for IsaLifterSlot {
    type Object = Box<dyn IsaLifter>;
}

pub struct SpirvEmitterSlot;

impl Capability for SpirvEmitterSlot {
    type Object = Box<dyn SpirvEmitter>;
}

pub struct PipelineCompilerSlot;

impl Capability for PipelineCompilerSlot {
    type Object = Box<dyn PipelineCompiler>;
}

#[cfg(test)]
mod tests {
    use uvr_registry_core::LayerStore;

    use crate::{
        BindingCount, BlockId, ContainerDecoder, ContainerDecoderSlot, ContainerErrorKind,
        DecodeErrorKind, InterpolationMode, IrBlock, IrErrorKind, IrInst, IrModule, IrOp, IrType,
        IsaLifter, IsaLifterSlot, PipelineCompiler, PipelineCompilerSlot, RegisterContract,
        ResourceBinding, ResourceKind, ScalarType, ShaderError, ShaderStage, SpirvEmitter,
        SpirvEmitterSlot, ValueId, WaveSize,
    };

    #[test]
    fn constructs_target_neutral_ir_module_and_formats_errors() {
        let entry = BlockId(0);
        let module = IrModule {
            stage: ShaderStage::Compute,
            hw_stage: ShaderStage::Compute,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            entry_block: entry,
            bindings: vec![ResourceBinding::new(
                0,
                1,
                ResourceKind::StorageBuffer,
                BindingCount::Fixed(1),
            )],
            root_argument_layout: crate::RootArgumentLayout::default(),
            mesh: None,
            fragment_control: crate::FragmentExecutionControl::default(),
            code_data: None,
            blocks: vec![IrBlock {
                id: entry,
                instructions: vec![
                    IrInst {
                        result: Some(ValueId(0)),
                        result_type: IrType::Scalar(ScalarType::U32),
                        op: IrOp::Const { bits: 4 },
                    },
                    IrInst {
                        result: Some(ValueId(1)),
                        result_type: IrType::Scalar(ScalarType::F16),
                        op: IrOp::LoadInput {
                            location: 0,
                            interpolation: InterpolationMode::Smooth,
                        },
                    },
                    IrInst {
                        result: Some(ValueId(2)),
                        result_type: IrType::Vector {
                            lanes: 2,
                            scalar: ScalarType::I16,
                        },
                        op: IrOp::LoadInput {
                            location: 1,
                            interpolation: InterpolationMode::Flat,
                        },
                    },
                    IrInst {
                        result: Some(ValueId(3)),
                        result_type: IrType::Scalar(ScalarType::U16),
                        op: IrOp::LoadInput {
                            location: 2,
                            interpolation: InterpolationMode::NoPerspective,
                        },
                    },
                    IrInst {
                        result: None,
                        result_type: IrType::Void,
                        op: IrOp::Return,
                    },
                ],
            }],
        };

        assert_eq!(module.blocks.len(), 1);
        assert_eq!(module.blocks[0].instructions.len(), 5);
        assert_eq!(module.wave_size.lanes(), 32);
        assert_eq!(WaveSize::Wave64.lanes(), 64);
        assert_eq!(module.hw_stage, ShaderStage::Compute);
        assert_eq!(
            module.blocks[0].instructions[1].result_type,
            IrType::Scalar(ScalarType::F16)
        );
        assert_eq!(
            module.blocks[0].instructions[2].result_type,
            IrType::Vector {
                lanes: 2,
                scalar: ScalarType::I16,
            }
        );

        let contract = RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: vec![(0, InterpolationMode::Smooth)],
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        };
        assert_eq!(contract.wave_size, WaveSize::Wave32);
    }

    #[test]
    fn formats_shader_errors() {
        let err = ShaderError::InvalidContainer {
            offset: 16,
            reason: ContainerErrorKind::InvalidMagic,
        };
        assert!(err.to_string().contains("16"));

        let ir_err = ShaderError::InvalidIr {
            block: BlockId(2),
            reason: IrErrorKind::IrreducibleControlFlow,
        };
        assert!(ir_err.to_string().contains("irreducible"));

        let decode_err = ShaderError::DecodeFailed {
            offset: 8,
            reason: DecodeErrorKind::TruncatedInstruction,
        };
        assert!(decode_err.to_string().contains('8'));

        let emit_err = ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: crate::EmissionErrorKind::EmptyModule,
        };
        assert!(emit_err.to_string().contains("compute"));
    }

    #[test]
    fn formats_all_unified_shader_stages() {
        assert_eq!(ShaderStage::Vertex.to_string(), "vertex");
        assert_eq!(
            ShaderStage::TessellationControl.to_string(),
            "tessellation control"
        );
        assert_eq!(
            ShaderStage::TessellationEvaluation.to_string(),
            "tessellation evaluation"
        );
        assert_eq!(ShaderStage::Geometry.to_string(), "geometry");
        assert_eq!(ShaderStage::Task.to_string(), "task");
        assert_eq!(ShaderStage::Mesh.to_string(), "mesh");
        assert_eq!(ShaderStage::Fragment.to_string(), "fragment");
        assert_eq!(ShaderStage::Compute.to_string(), "compute");
    }

    #[test]
    fn shader_pipeline_traits_and_slots_are_usable_in_layer_store() {
        fn assert_object_safe<T: ?Sized + Send + Sync>() {}

        assert_object_safe::<dyn ContainerDecoder>();
        assert_object_safe::<dyn IsaLifter>();
        assert_object_safe::<dyn SpirvEmitter>();
        assert_object_safe::<dyn PipelineCompiler>();

        let store = LayerStore::new();
        assert_eq!(store.all::<ContainerDecoderSlot>().map(|v| v.len()), Ok(0));
        assert_eq!(store.all::<IsaLifterSlot>().map(|v| v.len()), Ok(0));
        assert_eq!(store.all::<SpirvEmitterSlot>().map(|v| v.len()), Ok(0));
        assert_eq!(store.all::<PipelineCompilerSlot>().map(|v| v.len()), Ok(0));
    }
}
