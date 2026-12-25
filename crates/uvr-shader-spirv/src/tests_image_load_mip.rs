// SPDX-License-Identifier: MIT

use rspirv::dr::{Instruction, Module, Operand};
use spirv::{ImageOperands, Op};
use uvr_shader_core::{
    BinaryOp, BindingCount, ImageDim, IndexUniformity, IrErrorKind, IrInst, IrModule, IrOp, IrType,
    RESOURCE_HEAP_BINDING, RESOURCE_HEAP_SAMPLED_IMAGE_SET, ResourceBinding, ResourceKind,
    ResourceRef, ScalarType, ShaderError, ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{fixed_binding, validate_spirv};
use crate::tests_image_dim::{single_block_module, vec_ty};

const MIP_LEVEL: u32 = 3;

fn load_level(texture: ResourceRef, dim: ImageDim, sample: Option<ValueId>) -> IrInst {
    val(
        4,
        vec_ty(4, ScalarType::F32),
        IrOp::ImageLoad {
            texture,
            dim,
            coords: ValueId(1),
            sample,
            lod: Some(ValueId(2)),
            coherent: false,
        },
    )
}

fn level_load_module(
    wave_size: WaveSize,
    binding: ResourceBinding,
    level: IrInst,
    load: IrInst,
) -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    single_block_module(
        ShaderStage::Compute,
        wave_size,
        vec![binding],
        vec![
            val(0, u32_t, IrOp::Const { bits: 1 }),
            val(
                1,
                vec_ty(2, ScalarType::U32),
                IrOp::Construct {
                    elements: vec![ValueId(0); 2],
                },
            ),
            level,
            load,
            void_op(IrOp::Return),
        ],
    )
}

fn constant_level() -> IrInst {
    val(
        2,
        IrType::Scalar(ScalarType::U32),
        IrOp::Const {
            bits: u64::from(MIP_LEVEL),
        },
    )
}

fn emit_valid(module: &IrModule) -> Module {
    let bin = match emit_via_registry(module, &target_wave32_max()) {
        Ok(bin) => bin,
        Err(err) => panic!("level load shader must emit: {err}"),
    };
    validate_spirv(&bin.words);
    decode_spirv_module(&bin.words)
}

fn body_ops(module: &Module, op: Op) -> Vec<&Instruction> {
    module
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .filter(|inst| inst.class.opcode == op)
        .collect()
}

fn fetch_level(fetch: &Instruction) -> u32 {
    assert_eq!(
        fetch.operands.get(2),
        Some(&Operand::ImageOperands(ImageOperands::LOD))
    );
    let Some(&Operand::IdRef(level)) = fetch.operands.get(3) else {
        panic!("level operand must be an id");
    };
    level
}

fn constant_value(module: &Module, id: u32) -> Option<u32> {
    module
        .types_global_values
        .iter()
        .find(|inst| inst.result_id == Some(id))
        .and_then(|inst| match inst.operands.first() {
            Some(&Operand::LiteralBit32(bits)) => Some(bits),
            _ => None,
        })
}

#[test]
fn sampled_image_loads_fetch_the_requested_level() {
    let heap_binding = ResourceBinding::new(
        RESOURCE_HEAP_SAMPLED_IMAGE_SET,
        RESOURCE_HEAP_BINDING,
        ResourceKind::ResourceHeapSampledImages,
        BindingCount::Unbounded,
    );
    let heap_texture = ResourceRef::Heap {
        index: ValueId(0),
        uniformity: IndexUniformity::DrawUniform,
    };
    for (binding, texture) in [
        (
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            ResourceRef::Binding(0),
        ),
        (heap_binding, heap_texture),
    ] {
        let load = load_level(texture, ImageDim::D2, None);
        let spv = emit_valid(&level_load_module(
            WaveSize::Wave32,
            binding,
            constant_level(),
            load,
        ));
        let fetches = body_ops(&spv, Op::ImageFetch);
        assert_eq!(fetches.len(), 1);
        assert_eq!(
            constant_value(&spv, fetch_level(fetches[0])),
            Some(MIP_LEVEL)
        );
    }
}

#[test]
fn wave64_level_that_varies_by_lane_fetches_once_per_half() {
    let lane_level = val(
        2,
        IrType::Scalar(ScalarType::U32),
        IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            args: Vec::new(),
        },
    );
    let mut module = level_load_module(
        WaveSize::Wave64,
        fixed_binding(1, 0, ResourceKind::SampledTexture),
        lane_level,
        load_level(ResourceRef::Binding(0), ImageDim::D2, None),
    );
    let ret = module.blocks[0].instructions.pop();
    module.blocks[0].instructions.push(val(
        5,
        vec_ty(4, ScalarType::F32),
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs: ValueId(4),
            rhs: ValueId(4),
        },
    ));
    if let Some(term) = ret {
        module.blocks[0].instructions.push(term);
    }
    let spv = emit_valid(&module);
    let fetches = body_ops(&spv, Op::ImageFetch);
    assert_eq!(fetches.len(), 2);
    assert_ne!(fetch_level(fetches[0]), fetch_level(fetches[1]));
    assert_eq!(body_ops(&spv, Op::FAdd).len(), 2);
}

#[test]
fn storage_image_loads_read_without_a_level_operand() {
    let spv = emit_valid(&level_load_module(
        WaveSize::Wave32,
        fixed_binding(3, 0, ResourceKind::StorageTexture),
        constant_level(),
        load_level(ResourceRef::Binding(0), ImageDim::D2, None),
    ));
    let reads = body_ops(&spv, Op::ImageRead);
    assert_eq!(reads.len(), 1);
    assert_eq!(reads[0].operands.len(), 2);
    assert_eq!(body_ops(&spv, Op::ImageFetch).len(), 0);
}

#[test]
fn rejects_levels_on_multisampled_images_and_non_integer_levels() {
    let float_level = val(2, IrType::Scalar(ScalarType::F32), IrOp::Const { bits: 0 });
    for (level, dim, sample) in [
        (constant_level(), ImageDim::D2Msaa, Some(ValueId(0))),
        (float_level, ImageDim::D2, None),
    ] {
        let module = level_load_module(
            WaveSize::Wave32,
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            level,
            load_level(ResourceRef::Binding(0), dim, sample),
        );
        let result = emit_via_registry(&module, &target_wave32_max());
        assert!(matches!(
            result,
            Err(ShaderError::InvalidIr {
                reason: IrErrorKind::TypeMismatch,
                ..
            })
        ));
    }
}
