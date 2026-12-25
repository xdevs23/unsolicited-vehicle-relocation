// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rspirv::dr::{Instruction, Operand};
use spirv::{Capability, Op, Word};
use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrBlock, IrModule, IrOp, IrType, LoweringFeatureFlags,
    LoweringTarget, ResourceKind, ResourceRef, ScalarType, ShaderStage, SubgroupOp, ValueId,
    WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::{fixed_binding, validate_spirv};

fn target_wave64_native() -> LoweringTarget {
    let mut target = target_wave32_max();
    target.subgroup_size = 64;
    target.subgroup_max_size = Some(64);
    target
}

fn build_predicated_broadcast_first_module(wave_size: WaveSize) -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    u32_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::LaneId,
                        args: Vec::new(),
                    },
                ),
                val(1, u32_t, IrOp::Const { bits: 3 }),
                val(
                    2,
                    bool_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::Ge,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                val(
                    3,
                    u32_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::BroadcastFirst,
                        args: vec![ValueId(0), ValueId(2)],
                    },
                ),
                val(4, u32_t, IrOp::Const { bits: 0 }),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(4),
                    value: ValueId(3),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        }],
    }
}

fn collect_u32_constants(spv: &rspirv::dr::Module) -> BTreeMap<Word, u32> {
    let mut u32_types = Vec::new();
    let mut consts = BTreeMap::new();
    for inst in &spv.types_global_values {
        if inst.class.opcode == Op::TypeInt
            && inst.operands == [Operand::LiteralBit32(32), Operand::LiteralBit32(0)]
            && let Some(id) = inst.result_id
        {
            u32_types.push(id);
        }
    }
    for inst in &spv.types_global_values {
        if inst.class.opcode == Op::Constant
            && inst.result_type.is_some_and(|t| u32_types.contains(&t))
            && let Some(id) = inst.result_id
            && let Some(Operand::LiteralBit32(val)) = inst.operands.first()
        {
            consts.extend([(id, *val)]);
        }
    }
    consts
}

fn collect_body_defs(spv: &rspirv::dr::Module) -> BTreeMap<Word, &Instruction> {
    let mut defs = BTreeMap::new();
    for block in &spv.functions[0].blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result_id {
                defs.extend([(id, inst)]);
            }
        }
    }
    defs
}

fn is_direct_zero_fallback_select(
    id: Word,
    defs: &BTreeMap<Word, &Instruction>,
    const_u32: &BTreeMap<Word, u32>,
) -> bool {
    let Some(&inst) = defs.get(&id) else {
        return false;
    };
    if inst.class.opcode != Op::Select {
        return false;
    }
    let Some(Operand::IdRef(false_id)) = inst.operands.get(2) else {
        return false;
    };
    const_u32.get(false_id) == Some(&0)
}

fn assert_shuffle_lane_guarded_with_zero(
    spv: &rspirv::dr::Module,
    expected_shuffles: usize,
    expect_nested_lo_hi: bool,
) {
    let const_u32 = collect_u32_constants(spv);
    let defs = collect_body_defs(spv);
    let shuffles: Vec<&Instruction> = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter(|i| i.class.opcode == Op::GroupNonUniformShuffle)
        .collect();
    assert_eq!(shuffles.len(), expected_shuffles);

    for shuffle in shuffles {
        let Some(Operand::IdRef(lane_id)) = shuffle.operands.get(2) else {
            panic!("OpGroupNonUniformShuffle must carry a lane IdRef operand");
        };
        let Some(&lane_inst) = defs.get(lane_id) else {
            panic!("missing definition for shuffle lane operand %{lane_id}");
        };
        assert_eq!(lane_inst.class.opcode, Op::Select);
        if expect_nested_lo_hi {
            let Some(Operand::IdRef(lo_id)) = lane_inst.operands.get(1) else {
                panic!("missing true operand on native broadcast-first OpSelect");
            };
            let Some(Operand::IdRef(hi_id)) = lane_inst.operands.get(2) else {
                panic!("missing false operand on native broadcast-first OpSelect");
            };
            assert!(is_direct_zero_fallback_select(*lo_id, &defs, &const_u32));
            assert!(is_direct_zero_fallback_select(*hi_id, &defs, &const_u32));
        } else {
            assert!(is_direct_zero_fallback_select(*lane_id, &defs, &const_u32));
        }
    }
}

#[test]
fn two_arg_broadcast_first_guards_find_ilsb_shuffle_with_zero_and_validates() {
    let w32_mod = build_predicated_broadcast_first_module(WaveSize::Wave32);
    let Ok(w32_bin) = emit_via_registry(&w32_mod, &target_wave32_max()) else {
        panic!("Wave32 native 2-arg BroadcastFirst must emit");
    };
    validate_spirv(&w32_bin.words);
    assert_shuffle_lane_guarded_with_zero(&decode_spirv_module(&w32_bin.words), 1, false);

    let w64_mod = build_predicated_broadcast_first_module(WaveSize::Wave64);
    let Ok(w64_native) = emit_via_registry(&w64_mod, &target_wave64_native()) else {
        panic!("Wave64 native 2-arg BroadcastFirst must emit");
    };
    validate_spirv(&w64_native.words);
    assert_shuffle_lane_guarded_with_zero(&decode_spirv_module(&w64_native.words), 1, true);

    let Ok(w64_emulated) = emit_via_registry(&w64_mod, &target_wave32_max()) else {
        panic!("Wave64-on-Wave32 emulated 2-arg BroadcastFirst must emit");
    };
    validate_spirv(&w64_emulated.words);
    assert_shuffle_lane_guarded_with_zero(&decode_spirv_module(&w64_emulated.words), 2, false);
}

fn bin_i32(id: u32, op: BinaryOp, lhs: u32, rhs: u32) -> uvr_shader_core::IrInst {
    val(
        id,
        IrType::Scalar(ScalarType::I32),
        IrOp::Binary {
            op,
            lhs: ValueId(lhs),
            rhs: ValueId(rhs),
        },
    )
}

fn build_signed_overflow_module() -> IrModule {
    let i32_t = IrType::Scalar(ScalarType::I32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(1, u32_t, IrOp::Const { bits: 4 }),
                val(
                    2,
                    i32_t,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                val(
                    3,
                    i32_t,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(1),
                        coherent: false,
                    },
                ),
                val(4, i32_t, IrOp::Const { bits: 0 }),
                bin_i32(5, BinaryOp::Add, 2, 3),
                bin_i32(6, BinaryOp::BitXor, 2, 5),
                bin_i32(7, BinaryOp::BitXor, 3, 5),
                bin_i32(8, BinaryOp::BitAnd, 6, 7),
                val(
                    9,
                    bool_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::Lt,
                        lhs: ValueId(8),
                        rhs: ValueId(4),
                    },
                ),
                bin_i32(10, BinaryOp::Sub, 2, 3),
                bin_i32(11, BinaryOp::BitXor, 2, 3),
                bin_i32(12, BinaryOp::BitXor, 2, 10),
                bin_i32(13, BinaryOp::BitAnd, 11, 12),
                val(
                    14,
                    bool_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::Lt,
                        lhs: ValueId(13),
                        rhs: ValueId(4),
                    },
                ),
                val(
                    15,
                    bool_t,
                    IrOp::Binary {
                        op: BinaryOp::BitOr,
                        lhs: ValueId(9),
                        rhs: ValueId(14),
                    },
                ),
                val(16, u32_t, IrOp::Const { bits: 1 }),
                val(
                    17,
                    u32_t,
                    IrOp::Select {
                        cond: ValueId(15),
                        if_true: ValueId(16),
                        if_false: ValueId(0),
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: ValueId(17),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn signed_add_and_sub_overflow_scc_emits_without_int64_capability_and_validates() {
    let module = build_signed_overflow_module();
    let mut target = target_wave32_max();
    target.features.remove(LoweringFeatureFlags::INT64);

    let Ok(bin) = emit_via_registry(&module, &target) else {
        panic!("32-bit signed add/sub overflow checks must emit without Int64");
    };
    validate_spirv(&bin.words);
    assert!(!has_capability(
        &decode_spirv_module(&bin.words),
        Capability::Int64
    ));
}
