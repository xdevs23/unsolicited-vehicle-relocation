// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::time::Instant;

use uvr_shader_core::{
    BinaryOp, BlockId, ImageDim, IndexUniformity, IrBlock, IrInst, IrModule, IrOp, IrType,
    ResourceKind, ResourceRef, ScalarType, ShaderStage, UserSgprContent, UserSgprLayout,
    UserSgprSlot, ValueId, WaveSize, verify_module,
};

use crate::image_descriptor_dims::{DescriptorAccess, DescriptorAccesses};
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_BFE_U32, SOP2_OP_CSELECT_B32, SOPC_OP_CMP_EQ_U32, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, mimg_op, sop1, sopp};
use crate::tests_ir_eval_ops::{
    eval_binary, eval_bitfield_extract, eval_compare, eval_convert, eval_unary, scalar_of,
};
use crate::tests_resource_heap::resource_heap_layout;
use crate::tests_sampler_heap::{smem_soff, sop2, sopc, try_lift_fragment, v_mov_b32_sgpr};

const LOAD_DWORDS_4: u8 = 0x02;
const LOAD_DWORDS_8: u8 = 0x03;
const BUFFER_LOAD_DWORD: u8 = 0x08;
const IMAGE_LOAD: u8 = 0x00;
const DESCRIPTOR: u8 = 8;
const NEXT_DESCRIPTOR: u8 = 16;
const TABLE: u8 = 28;
const LITERAL: u8 = 255;
const DIM_2D: u8 = 1;
const GUEST_ADDRESS_HIGH: u32 = 0x12;
const GUEST_ADDRESS: u64 = ((GUEST_ADDRESS_HIGH as u64) << 32) | 0x3456_7800;

fn export_sgprs(sgprs: [u8; 4], target: u8, last: bool) -> Vec<u32> {
    let mut words: Vec<u32> = (4u8..)
        .zip(sgprs)
        .map(|(vgpr, sgpr)| v_mov_b32_sgpr(vgpr, sgpr))
        .collect();
    words.extend(exp_mrt(target, [4, 5, 6, 7], last));
    words
}

fn lift_table(words: &[u32]) -> IrModule {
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
    let mut full = vec![sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80)];
    full.extend_from_slice(words);
    full.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = match try_lift_fragment(&full, 30, layout, None) {
        Ok(module) => module,
        Err(err) => panic!("table shader must lift, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
    module
}

fn lift_heap(words: &[u32]) -> IrModule {
    let mut full = vec![
        sop1(SOP1_OP_MOV_B32, TABLE, 4),
        sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80),
    ];
    full.extend_from_slice(words);
    full.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = match try_lift_fragment(&full, 8, resource_heap_layout(false).0, None) {
        Ok(module) => module,
        Err(err) => panic!("heap shader must lift, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
    module
}

fn instructions(module: &IrModule) -> impl Iterator<Item = &IrInst> {
    module.blocks.iter().flat_map(|block| &block.instructions)
}

fn eval_with_env(
    module: &IrModule,
    id: ValueId,
    image_size: [u32; 4],
    buf_byte_len: u32,
    buf_stride: u32,
) -> u64 {
    let Some(inst) = instructions(module).find(|inst| inst.result == Some(id)) else {
        panic!("{id:?} must be defined");
    };
    let scalar = scalar_of(inst.result_type);
    let operand = |id: ValueId| eval_with_env(module, id, image_size, buf_byte_len, buf_stride);
    let word = |id: ValueId| u32::try_from(operand(id)).unwrap_or(u32::MAX);
    match inst.op {
        IrOp::Const { bits } => bits,
        IrOp::Bitcast { value } => operand(value),
        IrOp::Convert { value } => {
            let source = instructions(module)
                .find(|inst| inst.result == Some(value))
                .map(|inst| scalar_of(inst.result_type));
            eval_convert(source.unwrap_or(scalar), scalar, operand(value))
        }
        IrOp::Unary { op, value } => eval_unary(op, scalar, operand(value)),
        IrOp::Binary { op, lhs, rhs } => eval_binary(op, scalar, operand(lhs), operand(rhs)),
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let lhs_scalar = instructions(module)
                .find(|inst| inst.result == Some(lhs))
                .map_or(ScalarType::U32, |inst| scalar_of(inst.result_type));
            eval_compare(predicate, lhs_scalar, operand(lhs), operand(rhs))
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            if operand(cond) != 0 {
                operand(if_true)
            } else {
                operand(if_false)
            }
        }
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
        IrOp::Extract { index, .. } => u64::from(image_size[usize::try_from(index).unwrap_or(0)]),
        IrOp::BufferByteLength { .. } => u64::from(buf_byte_len),
        IrOp::BufferStride { .. } => u64::from(buf_stride),
        IrOp::BufferGuestAddress { .. } => GUEST_ADDRESS,
        ref other => panic!("unexpected {other:?} in descriptor evaluation"),
    }
}

fn exported_words<const N: usize>(
    module: &IrModule,
    image_size: [u32; 4],
    buf_byte_len: u32,
    buf_stride: u32,
) -> [u32; N] {
    let elements = instructions(module)
        .filter_map(|inst| match inst.op {
            IrOp::StoreOutput { value, .. } => Some(value),
            _ => None,
        })
        .flat_map(|vector| {
            instructions(module)
                .find_map(|inst| match &inst.op {
                    IrOp::Construct { elements } if inst.result == Some(vector) => {
                        Some(elements.clone())
                    }
                    _ => None,
                })
                .unwrap_or_default()
        });
    let words: Vec<u32> = elements
        .take(N)
        .map(|id| {
            u32::try_from(eval_with_env(
                module,
                id,
                image_size,
                buf_byte_len,
                buf_stride,
            ))
            .unwrap_or(u32::MAX)
        })
        .collect();
    let Ok(words) = words.try_into() else {
        panic!("shader must export {N} components");
    };
    words
}

#[test]
fn four_dword_and_eight_dword_buffer_descriptors_emit_real_stride_and_num_records() {
    for (name, load_op, use_heap) in [
        ("table 4-dword", LOAD_DWORDS_4, false),
        ("heap 4-dword", LOAD_DWORDS_4, true),
        ("table 8-dword", LOAD_DWORDS_8, false),
        ("heap 8-dword", LOAD_DWORDS_8, true),
    ] {
        let mut body = smem_soff(load_op, DESCRIPTOR, TABLE, SMEM_SOFFSET_NULL, 0x40).to_vec();
        if load_op == LOAD_DWORDS_8 {
            body.extend(smem_soff(
                BUFFER_LOAD_DWORD,
                44,
                DESCRIPTOR,
                SMEM_SOFFSET_NULL,
                0,
            ));
            body.extend(export_sgprs(
                [
                    DESCRIPTOR + 1,
                    DESCRIPTOR + 2,
                    DESCRIPTOR + 3,
                    DESCRIPTOR + 2,
                ],
                0,
                false,
            ));
            body.extend(export_sgprs([44; 4], 1, true));
        } else {
            body.extend(export_sgprs(
                [
                    DESCRIPTOR + 1,
                    DESCRIPTOR + 2,
                    DESCRIPTOR + 3,
                    DESCRIPTOR + 2,
                ],
                0,
                true,
            ));
        }
        let module = if use_heap {
            lift_heap(&body)
        } else {
            lift_table(&body)
        };
        assert!(
            instructions(&module).any(|inst| matches!(inst.op, IrOp::BufferByteLength { .. })),
            "{name} must emit BufferByteLength"
        );
        assert!(
            instructions(&module).any(|inst| matches!(inst.op, IrOp::BufferStride { .. })),
            "{name} must emit BufferStride"
        );
        assert!(
            !instructions(&module).any(|inst| matches!(inst.op, IrOp::ImageQuerySize { .. })),
            "{name} must not emit ImageQuerySize"
        );
        assert!(
            !module.bindings.iter().any(|b| matches!(
                b.kind,
                ResourceKind::SampledTexture
                    | ResourceKind::StorageTexture
                    | ResourceKind::ResourceHeapSampledImages
                    | ResourceKind::ResourceHeapStorageImages
            )),
            "{name} must not add image bindings"
        );
        assert_eq!(
            exported_words::<4>(&module, [0; 4], 800, 80),
            [(80 << 16) | GUEST_ADDRESS_HIGH, 10, 0, 10],
            "{name} structured buffer"
        );
        assert_eq!(
            exported_words::<4>(&module, [0; 4], 800, 0),
            [GUEST_ADDRESS_HIGH, 800, 0, 800],
            "{name} raw buffer"
        );
        assert_eq!(
            exported_words::<4>(&module, [0; 4], 0, 0),
            [GUEST_ADDRESS_HIGH, 0, 0, 0],
            "{name} null buffer"
        );
    }
}

#[test]
fn four_dword_buffer_descriptor_address_bits_read_only_the_guest_address() {
    let mut low_bits =
        smem_soff(LOAD_DWORDS_4, DESCRIPTOR, TABLE, SMEM_SOFFSET_NULL, 0x40).to_vec();
    low_bits.extend([
        sop2(SOP2_OP_BFE_U32, 40, DESCRIPTOR + 1, LITERAL),
        (16 << 16),
    ]);
    low_bits.extend(export_sgprs([40; 4], 0, true));
    let module = lift_table(&low_bits);
    assert!(!instructions(&module).any(|inst| matches!(
        inst.op,
        IrOp::BufferByteLength { .. } | IrOp::BufferStride { .. }
    )));
    assert_eq!(
        exported_words::<4>(&module, [0; 4], 800, 80),
        [GUEST_ADDRESS_HIGH; 4]
    );
}

#[test]
fn comparing_two_fetches_of_one_descriptor_when_only_one_extracts_height_compares_equal() {
    let mut same_slot =
        smem_soff(LOAD_DWORDS_8, DESCRIPTOR, TABLE, SMEM_SOFFSET_NULL, 0x40).to_vec();
    same_slot.extend(smem_soff(
        LOAD_DWORDS_8,
        NEXT_DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x40,
    ));
    same_slot.extend(mimg_op(IMAGE_LOAD, 0xF, DIM_2D, 0, 0, DESCRIPTOR, 0));
    same_slot.push(sopc(
        SOPC_OP_CMP_EQ_U32,
        DESCRIPTOR + 2,
        NEXT_DESCRIPTOR + 2,
    ));
    same_slot.push(sop2(SOP2_OP_CSELECT_B32, 40, 0x80 + 1, 0x80));
    same_slot.extend([
        sop2(SOP2_OP_BFE_U32, 41, DESCRIPTOR + 2, LITERAL),
        (14 << 16) + 14,
    ]);
    same_slot.extend(export_sgprs([40, 41, 40, 41], 0, false));
    same_slot.extend(exp_mrt(1, [0, 1, 2, 3], true));
    let module = lift_table(&same_slot);
    assert_eq!(
        exported_words::<4>(&module, [640, 480, 1, 1], 0, 0),
        [1, 479, 1, 479]
    );

    let mut diff_slots =
        smem_soff(LOAD_DWORDS_8, DESCRIPTOR, TABLE, SMEM_SOFFSET_NULL, 0x40).to_vec();
    diff_slots.extend(smem_soff(
        LOAD_DWORDS_8,
        NEXT_DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x60,
    ));
    diff_slots.extend(mimg_op(IMAGE_LOAD, 0xF, DIM_2D, 0, 0, DESCRIPTOR, 0));
    diff_slots.push(sopc(
        SOPC_OP_CMP_EQ_U32,
        DESCRIPTOR + 2,
        NEXT_DESCRIPTOR + 2,
    ));
    diff_slots.push(sop2(SOP2_OP_CSELECT_B32, 40, 0x80 + 1, 0x80));
    diff_slots.extend([
        sop2(SOP2_OP_BFE_U32, 41, DESCRIPTOR + 2, LITERAL),
        (14 << 16) + 14,
    ]);
    diff_slots.extend(export_sgprs([40, 41, 40, 41], 0, false));
    diff_slots.extend(exp_mrt(1, [0, 1, 2, 3], true));
    let diff_module = lift_table(&diff_slots);
    let query_count = instructions(&diff_module)
        .filter(|inst| matches!(inst.op, IrOp::ImageQuerySize { .. }))
        .count();
    assert_eq!(query_count, 2);
}

fn build_heap_fetches_module(count: u32) -> (IrModule, Vec<ValueId>) {
    let mut insts = Vec::with_capacity(usize::try_from(count).unwrap_or(0) * 4 + 4);
    let mut next_id = 0u32;
    let mut emit = |insts: &mut Vec<IrInst>, ty: IrType, op: IrOp| {
        let id = ValueId(next_id);
        next_id += 1;
        insts.push(IrInst {
            result: Some(id),
            result_type: ty,
            op,
        });
        id
    };
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let texel_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let base = emit(
        &mut insts,
        u32_ty,
        IrOp::LoadRootConstant {
            parameter: 0,
            dword: 0,
        },
    );
    let zero = emit(&mut insts, u32_ty, IrOp::Const { bits: 0 });
    let coord = emit(
        &mut insts,
        IrType::Vector {
            lanes: 2,
            scalar: ScalarType::U32,
        },
        IrOp::Construct {
            elements: vec![zero, zero],
        },
    );
    let mut query_indices = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    for i in 0..count {
        let off = emit(&mut insts, u32_ty, IrOp::Const { bits: u64::from(i) });
        let idx1 = emit(
            &mut insts,
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: base,
                rhs: off,
            },
        );
        let idx2 = emit(
            &mut insts,
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: base,
                rhs: off,
            },
        );
        let load_id = emit(
            &mut insts,
            texel_ty,
            IrOp::ImageLoad {
                texture: ResourceRef::Heap {
                    index: idx1,
                    uniformity: IndexUniformity::DrawUniform,
                },
                dim: ImageDim::D2,
                coords: coord,
                sample: None,
                lod: Some(zero),
                coherent: false,
            },
        );
        assert_ne!(load_id, idx1);
        query_indices.push(idx2);
    }
    insts.push(IrInst {
        result: None,
        result_type: IrType::Void,
        op: IrOp::Return,
    });
    let module = IrModule {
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
            instructions: insts,
        }],
    };
    (module, query_indices)
}

#[test]
fn descriptor_accesses_lookup_is_linear_for_1600_heap_fetches() {
    let (module, query_indices) = build_heap_fetches_module(1600);
    let start = Instant::now();
    let accesses = DescriptorAccesses::of_module(&module, |_| false, &BTreeSet::new(), &[]);
    for idx in query_indices {
        assert_eq!(
            accesses.access_of(ResourceRef::Heap {
                index: idx,
                uniformity: IndexUniformity::DrawUniform,
            }),
            Some(DescriptorAccess::Image {
                dim: ImageDim::D2,
                is_cube: false,
            })
        );
    }
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_millis() < 100,
        "1600 heap fetches DescriptorAccesses took {elapsed:?}"
    );
}
