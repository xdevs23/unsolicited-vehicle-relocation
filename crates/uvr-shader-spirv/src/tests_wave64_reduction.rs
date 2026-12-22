// SPDX-License-Identifier: MIT

use spirv::Op;
use uvr_shader_core::{
    BinaryOp, BlockId, EmissionErrorKind, InterpolationMode, IrBlock, IrInst, IrModule, IrOp,
    IrType, LoweringTarget, ResourceKind, ResourceRef, RootArgumentLayout, ScalarType, ShaderError,
    ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const I32_T: IrType = IrType::Scalar(ScalarType::I32);
const F32_T: IrType = IrType::Scalar(ScalarType::F32);

fn wave64_fragment_module(instructions: Vec<IrInst>) -> IrModule {
    IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave64,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

fn target_native_wave64() -> LoweringTarget {
    let mut target = target_wave32_max();
    target.subgroup_size = 64;
    target.subgroup_min_size = Some(64);
    target.subgroup_max_size = Some(64);
    target
}

fn count_op(ops: &[Op], op: Op) -> usize {
    ops.iter().filter(|&&body_op| body_op == op).count()
}

fn fragment_reduction_body(ty: IrType, op: BinaryOp, swapped: bool) -> Vec<IrInst> {
    let (lhs, rhs) = if swapped {
        (ValueId(4), ValueId(6))
    } else {
        (ValueId(6), ValueId(4))
    };
    let mut insts = vec![
        val(
            0,
            ty,
            IrOp::LoadInput {
                location: 0,
                interpolation: InterpolationMode::Flat,
            },
        ),
        val(
            1,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        val(2, U32_T, IrOp::Const { bits: 16 }),
        val(
            3,
            U32_T,
            IrOp::Binary {
                op: BinaryOp::BitXor,
                lhs: ValueId(1),
                rhs: ValueId(2),
            },
        ),
        val(
            4,
            ty,
            IrOp::Subgroup {
                op: SubgroupOp::IntraHalfShuffle,
                args: vec![ValueId(0), ValueId(3)],
            },
        ),
        val(5, U32_T, IrOp::Const { bits: 32 }),
        val(
            6,
            ty,
            IrOp::Subgroup {
                op: SubgroupOp::Broadcast,
                args: vec![ValueId(4), ValueId(5)],
            },
        ),
        val(7, ty, IrOp::Binary { op, lhs, rhs }),
        val(8, U32_T, IrOp::Const { bits: 0 }),
        val(
            9,
            ty,
            IrOp::Subgroup {
                op: SubgroupOp::Broadcast,
                args: vec![ValueId(7), ValueId(8)],
            },
        ),
    ];
    insts.push(void_op(IrOp::StoreOutput {
        location: 0,
        value: ValueId(9),
        predicate: None,
    }));
    insts.push(void_op(IrOp::Return));
    insts
}

#[test]
fn narrows_wave64_fragment_intra_half_shuffle_and_half_combine_reductions() {
    let cases = [
        (U32_T, BinaryOp::Min, false),
        (I32_T, BinaryOp::Min, true),
        (F32_T, BinaryOp::Min, false),
        (U32_T, BinaryOp::Max, false),
        (F32_T, BinaryOp::Max, true),
        (U32_T, BinaryOp::BitAnd, false),
        (U32_T, BinaryOp::BitOr, true),
        (U32_T, BinaryOp::Add, false),
        (F32_T, BinaryOp::Add, true),
        (U32_T, BinaryOp::BitXor, false),
        (U32_T, BinaryOp::Mul, false),
        (F32_T, BinaryOp::Mul, true),
    ];

    for (ty, op, swapped) in cases {
        let module = wave64_fragment_module(fragment_reduction_body(ty, op, swapped));
        let bin = match emit_via_registry(&module, &target_wave32_max()) {
            Ok(b) => b,
            Err(err) => {
                panic!("expected ({ty:?}, {op:?}, swapped={swapped}) to narrow to wave32: {err}")
            }
        };
        let ops = collect_body_ops(&bin.words);
        assert_eq!(count_op(&ops, Op::GroupNonUniformShuffle), 1);
        assert_eq!(count_op(&ops, Op::GroupNonUniformBroadcast), 1);
        validate_spirv(&bin.words);

        let w64 = match emit_via_registry(&module, &target_native_wave64()) {
            Ok(b) => b,
            Err(err) => panic!("expected native wave64 emission to succeed: {err}"),
        };
        let w64_ops = collect_body_ops(&w64.words);
        assert_eq!(count_op(&w64_ops, Op::GroupNonUniformBroadcast), 2);
        validate_spirv(&w64.words);
    }
}

#[test]
fn narrows_bitcast_wrapped_u32_broadcast_for_float_add_and_mul_reductions() {
    for op in [BinaryOp::Add, BinaryOp::Mul, BinaryOp::Min, BinaryOp::Max] {
        let mut insts = fragment_reduction_body(U32_T, BinaryOp::Add, false)[..5].to_vec();
        insts.extend([
            val(5, U32_T, IrOp::Const { bits: 32 }),
            val(
                6,
                U32_T,
                IrOp::Subgroup {
                    op: SubgroupOp::Broadcast,
                    args: vec![ValueId(4), ValueId(5)],
                },
            ),
            val(7, F32_T, IrOp::Bitcast { value: ValueId(6) }),
            val(8, F32_T, IrOp::Bitcast { value: ValueId(4) }),
            val(
                9,
                F32_T,
                IrOp::Binary {
                    op,
                    lhs: ValueId(7),
                    rhs: ValueId(8),
                },
            ),
            void_op(IrOp::StoreOutput {
                location: 0,
                value: ValueId(9),
                predicate: None,
            }),
            void_op(IrOp::Return),
        ]);
        let module = wave64_fragment_module(insts);
        let bin = match emit_via_registry(&module, &target_wave32_max()) {
            Ok(b) => b,
            Err(err) => panic!("expected bitcast-wrapped {op:?} reduction to narrow: {err}"),
        };
        let ops = collect_body_ops(&bin.words);
        assert_eq!(count_op(&ops, Op::GroupNonUniformBroadcast), 0);
        validate_spirv(&bin.words);
    }

    let raw_input_combine = wave64_fragment_module(with_tail(
        fragment_input_and_broadcast32(),
        vec![
            val(
                3,
                U32_T,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: ValueId(2),
                    rhs: ValueId(0),
                },
            ),
            void_op(IrOp::StoreOutput {
                location: 0,
                value: ValueId(3),
                predicate: None,
            }),
            void_op(IrOp::Return),
        ],
    ));
    assert!(matches!(
        emit_via_registry(&raw_input_combine, &target_wave32_max()),
        Err(ShaderError::EmissionFailed {
            reason: EmissionErrorKind::UnsupportedWaveLowering,
            ..
        })
    ));
}

fn fragment_input_and_broadcast32() -> Vec<IrInst> {
    vec![
        val(
            0,
            U32_T,
            IrOp::LoadInput {
                location: 0,
                interpolation: InterpolationMode::Flat,
            },
        ),
        val(1, U32_T, IrOp::Const { bits: 32 }),
        val(
            2,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::Broadcast,
                args: vec![ValueId(0), ValueId(1)],
            },
        ),
    ]
}

fn with_tail(mut prefix: Vec<IrInst>, tail: Vec<IrInst>) -> Vec<IrInst> {
    prefix.extend(tail);
    prefix
}

fn with_store_and_return(mut insts: Vec<IrInst>, out_val: ValueId) -> Vec<IrInst> {
    insts.push(void_op(IrOp::StoreOutput {
        location: 0,
        value: out_val,
        predicate: None,
    }));
    insts.push(void_op(IrOp::Return));
    insts
}

#[test]
fn rejects_non_reduction_broadcast_lane_32_on_wave32_target() {
    let expected = Err(ShaderError::EmissionFailed {
        stage: ShaderStage::Fragment,
        reason: EmissionErrorKind::UnsupportedWaveLowering,
    });

    let unused = with_tail(
        fragment_input_and_broadcast32(),
        vec![void_op(IrOp::Return)],
    );
    let direct_store = with_store_and_return(fragment_input_and_broadcast32(), ValueId(2));
    let non_reduction_sub = with_store_and_return(
        with_tail(
            fragment_input_and_broadcast32(),
            vec![val(
                3,
                U32_T,
                IrOp::Binary {
                    op: BinaryOp::Sub,
                    lhs: ValueId(2),
                    rhs: ValueId(0),
                },
            )],
        ),
        ValueId(3),
    );
    let unrelated_other_operand = with_store_and_return(
        with_tail(
            fragment_input_and_broadcast32(),
            vec![
                val(3, U32_T, IrOp::Const { bits: 9 }),
                val(
                    4,
                    U32_T,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(2),
                        rhs: ValueId(3),
                    },
                ),
            ],
        ),
        ValueId(4),
    );
    let conflicting_combines = with_store_and_return(
        with_tail(
            fragment_input_and_broadcast32(),
            vec![
                val(
                    3,
                    U32_T,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(2),
                        rhs: ValueId(0),
                    },
                ),
                val(
                    4,
                    U32_T,
                    IrOp::Binary {
                        op: BinaryOp::Min,
                        lhs: ValueId(2),
                        rhs: ValueId(0),
                    },
                ),
                val(
                    5,
                    U32_T,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(3),
                        rhs: ValueId(4),
                    },
                ),
            ],
        ),
        ValueId(5),
    );

    for body in [
        unused,
        direct_store,
        non_reduction_sub,
        unrelated_other_operand,
        conflicting_combines,
    ] {
        assert_eq!(
            emit_via_registry(&wave64_fragment_module(body), &target_wave32_max()),
            expected
        );
    }
}

#[test]
fn emulates_intra_half_shuffle_locally_per_half_in_wave64_on_wave32_compute() {
    let empty_lane = IrOp::Subgroup {
        op: SubgroupOp::LaneId,
        args: Vec::new(),
    };
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave64,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, U32_T, empty_lane),
                val(1, U32_T, IrOp::Const { bits: 16 }),
                val(
                    2,
                    U32_T,
                    IrOp::Binary {
                        op: BinaryOp::BitXor,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                val(
                    3,
                    U32_T,
                    IrOp::Subgroup {
                        op: SubgroupOp::IntraHalfShuffle,
                        args: vec![ValueId(0), ValueId(2)],
                    },
                ),
                val(4, U32_T, IrOp::Const { bits: 2 }),
                val(
                    5,
                    U32_T,
                    IrOp::Binary {
                        op: BinaryOp::Shl,
                        lhs: ValueId(0),
                        rhs: ValueId(4),
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(5),
                    value: ValueId(3),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected emulated wave64 compute with intra-half shuffle: {err}"),
    };
    assert_eq!(bin.workgroup_x_divisor, 2);
    let spv = decode_spirv_module(&bin.words);
    let ops: Vec<Op> = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| i.class.opcode))
        .collect();
    assert_eq!(count_op(&ops, Op::GroupNonUniformShuffle), 2);
    assert_eq!(count_op(&ops, Op::Select), 0);
    validate_spirv(&bin.words);
}

#[test]
fn narrows_select_wrapped_wave64_fragment_reduction_and_rejects_unguarded() {
    let sel = |id, c, t, f| {
        let op = IrOp::Select {
            cond: ValueId(c),
            if_true: ValueId(t),
            if_false: ValueId(f),
        };
        val(id, U32_T, op)
    };
    let bcast = |id, v, l| {
        val(
            id,
            U32_T,
            IrOp::Subgroup {
                op: SubgroupOp::Broadcast,
                args: vec![ValueId(v), ValueId(l)],
            },
        )
    };
    let cmp = IrOp::Compare {
        predicate: uvr_shader_core::ComparePredicate::Ne,
        lhs: ValueId(0),
        rhs: ValueId(2),
    };
    let base_ops = &fragment_reduction_body(U32_T, BinaryOp::BitOr, false)[..5];
    let mut base = base_ops.to_vec();
    base.extend([
        val(5, IrType::Scalar(ScalarType::Bool), cmp),
        sel(6, 5, 4, 0),
        val(7, U32_T, IrOp::Const { bits: 32 }),
        bcast(8, 6, 7),
        val(
            9,
            U32_T,
            IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs: ValueId(8),
                rhs: ValueId(4),
            },
        ),
    ]);
    let tail = vec![
        sel(10, 5, 9, 0),
        val(11, U32_T, IrOp::Const { bits: 0 }),
        bcast(12, 10, 11),
    ];
    let guarded = with_store_and_return(with_tail(base.clone(), tail), ValueId(12));
    let Ok(out) = emit_via_registry(&wave64_fragment_module(guarded), &target_wave32_max()) else {
        panic!("expected select-wrapped wave64 reduction to narrow");
    };
    assert_eq!(
        count_op(&collect_body_ops(&out.words), Op::GroupNonUniformBroadcast),
        1
    );
    validate_spirv(&out.words);
    let unguarded = wave64_fragment_module(with_store_and_return(base, ValueId(9)));
    assert_eq!(
        emit_via_registry(&unguarded, &target_wave32_max()),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        })
    );
}
