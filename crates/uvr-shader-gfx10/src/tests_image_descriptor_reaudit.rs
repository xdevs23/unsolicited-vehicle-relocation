// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, ImageDim, IndexUniformity, IrBlock, IrInst, IrModule, IrOp,
    IrType, ResourceBinding, ResourceKind, ResourceRef, ScalarType, ShaderStage, UserSgprContent,
    UserSgprLayout, UserSgprSlot, ValueId, WaveSize, verify_module,
};

use crate::image_descriptor_dims::{DescriptorAccess, DescriptorAccesses};
use crate::lift_bindings::reconcile_bindings;
use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, mimg_op, sop1, sopp};
use crate::tests_ir_eval_ops::{
    eval_binary, eval_bitfield_extract, eval_convert, eval_unary, scalar_of,
};
use crate::tests_sampler_heap::{smem_soff, try_lift_fragment, v_mov_b32_sgpr};

const LOAD_DWORDS_4: u8 = 0x02;
const LOAD_DWORDS_8: u8 = 0x03;
const IMAGE_LOAD: u8 = 0x00;
const DESCRIPTOR: u8 = 8;
const NEXT_DESCRIPTOR: u8 = 16;
const TABLE: u8 = 28;
const DIM_2D: u8 = 1;

fn inst(result: Option<u32>, result_type: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: result.map(ValueId),
        result_type,
        op,
    }
}

fn equal_shr_d2_and_d2array_module() -> IrModule {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let vec_u32 = |lanes| IrType::Vector {
        lanes,
        scalar: ScalarType::U32,
    };
    let texel_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let heap_load = |id, index, dim, coords| {
        inst(
            Some(id),
            texel_ty,
            IrOp::ImageLoad {
                texture: ResourceRef::Heap {
                    index: ValueId(index),
                    uniformity: IndexUniformity::DrawUniform,
                },
                dim,
                coords: ValueId(coords),
                sample: None,
                lod: Some(ValueId(2)),
                coherent: false,
            },
        )
    };
    let shr = |id| {
        inst(
            Some(id),
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: ValueId(0),
                rhs: ValueId(1),
            },
        )
    };
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(
                    Some(0),
                    u32_ty,
                    IrOp::LoadRootConstant {
                        parameter: 0,
                        dword: 0,
                    },
                ),
                inst(Some(1), u32_ty, IrOp::Const { bits: 5 }),
                inst(Some(2), u32_ty, IrOp::Const { bits: 0 }),
                shr(3),
                shr(4),
                inst(
                    Some(5),
                    vec_u32(2),
                    IrOp::Construct {
                        elements: vec![ValueId(2), ValueId(2)],
                    },
                ),
                inst(
                    Some(6),
                    vec_u32(3),
                    IrOp::Construct {
                        elements: vec![ValueId(2), ValueId(2), ValueId(2)],
                    },
                ),
                heap_load(7, 3, ImageDim::D2, 5),
                heap_load(8, 4, ImageDim::D2Array, 6),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }],
    }
}

#[test]
fn exact_heap_value_id_wins_over_equivalent_expr_id_dimension() {
    let module = equal_shr_d2_and_d2array_module();
    let accesses = DescriptorAccesses::of_module(&module, |_| false, &BTreeSet::new(), &[]);
    assert_eq!(
        accesses.access_of(ResourceRef::Heap {
            index: ValueId(3),
            uniformity: IndexUniformity::DrawUniform,
        }),
        Some(DescriptorAccess::Image {
            dim: ImageDim::D2,
            is_cube: false,
        })
    );
    assert_eq!(
        accesses.access_of(ResourceRef::Heap {
            index: ValueId(4),
            uniformity: IndexUniformity::DrawUniform,
        }),
        Some(DescriptorAccess::Image {
            dim: ImageDim::D2Array,
            is_cube: false,
        })
    );
}

fn eval_word(module: &IrModule, id: ValueId, size: [u32; 4]) -> u64 {
    let instructions = || module.blocks.iter().flat_map(|block| &block.instructions);
    let Some(inst) = instructions().find(|inst| inst.result == Some(id)) else {
        panic!("{id:?} must be defined");
    };
    let scalar = scalar_of(inst.result_type);
    let operand = |val: ValueId| eval_word(module, val, size);
    let word = |val: ValueId| u32::try_from(operand(val)).unwrap_or(u32::MAX);
    match inst.op {
        IrOp::Const { bits } => bits,
        IrOp::Bitcast { value } => operand(value),
        IrOp::Convert { value } => {
            let source = instructions()
                .find(|inst| inst.result == Some(value))
                .map(|inst| scalar_of(inst.result_type));
            eval_convert(source.unwrap_or(scalar), scalar, operand(value))
        }
        IrOp::Unary { op, value } => eval_unary(op, scalar, operand(value)),
        IrOp::Binary { op, lhs, rhs } => eval_binary(op, scalar, operand(lhs), operand(rhs)),
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => u64::from(eval_bitfield_extract(
            word(value),
            word(offset),
            word(count),
            signed,
        )),
        IrOp::Extract { index, .. } => u64::from(size[usize::try_from(index).unwrap_or(0)]),
        ref other => panic!("unexpected {other:?} in image descriptor word"),
    }
}

#[test]
fn four_dword_fetch_of_image_slot_uses_image_dimension_without_buffer_binding() {
    let layout = UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: TABLE,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 64,
            },
        }],
        spilled_slots: Vec::new(),
    };
    let mut words = vec![sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80)];
    words.extend(smem_soff(
        LOAD_DWORDS_8,
        DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x40,
    ));
    words.extend(smem_soff(
        LOAD_DWORDS_4,
        NEXT_DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x40,
    ));
    words.extend(mimg_op(IMAGE_LOAD, 0xF, DIM_2D, 0, 0, DESCRIPTOR, 0));
    words.push(v_mov_b32_sgpr(4, DESCRIPTOR + 2));
    words.push(v_mov_b32_sgpr(5, NEXT_DESCRIPTOR + 2));
    words.push(v_mov_b32_sgpr(6, DESCRIPTOR + 2));
    words.push(v_mov_b32_sgpr(7, NEXT_DESCRIPTOR + 2));
    words.extend(exp_mrt(0, [4, 5, 6, 7], false));
    words.extend(exp_mrt(1, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = match try_lift_fragment(&words, 30, layout, None) {
        Ok(module) => module,
        Err(err) => panic!("mixed 8-dword and 4-dword image fetch must lift, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
    assert!(
        !module
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|inst| matches!(inst.op, IrOp::BufferByteLength { .. })),
        "4-dword fetch of an image slot must not emit BufferByteLength"
    );
    assert!(
        !module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::StorageBuffer),
        "4-dword fetch of an image slot must not create a Set 0 storage buffer binding"
    );

    let elements: Vec<ValueId> = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find_map(|inst| match inst.op {
            IrOp::StoreOutput {
                location: 0, value, ..
            } => module
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .find_map(|def| match &def.op {
                    IrOp::Construct { elements } if def.result == Some(value) => {
                        Some(elements.clone())
                    }
                    _ => None,
                }),
            _ => None,
        })
        .unwrap_or_default();
    assert_eq!(elements.len(), 4);
    let size = [1280, 720, 1, 1];
    let w2_from_8 = eval_word(&module, elements[0], size);
    let w2_from_4 = eval_word(&module, elements[1], size);
    let expected = u64::from(((size[0] - 1) >> 2) | ((size[1] - 1) << 14));
    assert_eq!(w2_from_8, expected);
    assert_eq!(w2_from_4, w2_from_8);
}

#[test]
fn reconcile_bindings_disqualifies_uniform_buffer_for_buffer_byte_length() {
    let explicit = vec![ResourceBinding::new(
        0,
        0,
        ResourceKind::UniformBuffer,
        BindingCount::Fixed(1),
    )];
    let blocks = vec![IrBlock {
        id: BlockId(0),
        instructions: vec![
            inst(
                Some(0),
                IrType::Scalar(ScalarType::U32),
                IrOp::BufferByteLength {
                    buffer: ResourceRef::Binding(0),
                },
            ),
            inst(None, IrType::Void, IrOp::Return),
        ],
    }];
    assert_eq!(
        reconcile_bindings(&explicit, &blocks, &BTreeMap::new()),
        vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )]
    );
}
