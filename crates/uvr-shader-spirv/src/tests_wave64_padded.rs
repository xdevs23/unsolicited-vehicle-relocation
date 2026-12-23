// SPDX-License-Identifier: MIT

use spirv::{Capability, Op};
use uvr_shader_core::{
    AtomicOp, BinaryOp, BlockId, BuiltInKind, ComparePredicate, EmissionErrorKind, ImageDim,
    InterpolationMode, IrBlock, IrInst, IrModule, IrOp, IrType, ResourceBinding, ResourceKind,
    ResourceRef, ScalarType, ShaderError, ShaderStage, SubgroupOp, UnaryOp, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};
use crate::tests_spirv_audit::SpirvAudit;
use crate::tests_wave64_emulation::extract_local_size;

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const U64_T: IrType = IrType::Scalar(ScalarType::U64);
const BOOL_T: IrType = IrType::Scalar(ScalarType::Bool);
const UVEC2_T: IrType = IrType::Vector {
    lanes: 2,
    scalar: ScalarType::U32,
};
const UVEC3_T: IrType = IrType::Vector {
    lanes: 3,
    scalar: ScalarType::U32,
};
const VEC4_F32_T: IrType = IrType::Vector {
    lanes: 4,
    scalar: ScalarType::F32,
};

fn compute_wave64(
    workgroup_size: [u32; 3],
    bindings: Vec<ResourceBinding>,
    blocks: Vec<IrBlock>,
) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave64,
        workgroup_size,
        entry_block: BlockId(0),
        bindings,
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

fn sub(id: u32, ty: IrType, op: SubgroupOp, args: &[u32]) -> IrInst {
    val(
        id,
        ty,
        IrOp::Subgroup {
            op,
            args: args.iter().copied().map(ValueId).collect(),
        },
    )
}

fn bin(id: u32, op: BinaryOp, lhs: u32, rhs: u32) -> IrInst {
    val(
        id,
        U32_T,
        IrOp::Binary {
            op,
            lhs: ValueId(lhs),
            rhs: ValueId(rhs),
        },
    )
}

fn build_cross_half_reduction_block() -> IrBlock {
    IrBlock {
        id: BlockId(0),
        instructions: vec![
            val(0, BOOL_T, IrOp::Const { bits: 1 }),
            sub(1, U64_T, SubgroupOp::Ballot, &[0]),
            sub(2, U32_T, SubgroupOp::LaneId, &[]),
            val(3, U32_T, IrOp::Const { bits: 1 }),
            bin(4, BinaryOp::BitXor, 2, 3),
            sub(5, U32_T, SubgroupOp::Shuffle, &[2, 4]),
            val(6, U32_T, IrOp::Const { bits: 32 }),
            sub(7, U32_T, SubgroupOp::Broadcast, &[5, 6]),
            bin(8, BinaryOp::Add, 5, 7),
            val(9, U32_T, IrOp::Const { bits: 0 }),
            sub(10, U32_T, SubgroupOp::Broadcast, &[8, 9]),
            val(11, U32_T, IrOp::Convert { value: ValueId(1) }),
            bin(12, BinaryOp::Add, 10, 11),
            val(13, U32_T, IrOp::Const { bits: 2 }),
            bin(14, BinaryOp::Shl, 2, 13),
            val(
                15,
                U32_T,
                IrOp::SharedLoad {
                    byte_offset: ValueId(14),
                },
            ),
            bin(16, BinaryOp::Add, 12, 15),
            void_op(IrOp::BufferStore {
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(14),
                value: ValueId(16),
                predicate: None,
            }),
            void_op(IrOp::Return),
        ],
    }
}

fn build_vote_and_stores_entry_block() -> IrBlock {
    IrBlock {
        id: BlockId(0),
        instructions: vec![
            val(0, U32_T, IrOp::Const { bits: 0 }),
            val(1, U32_T, IrOp::Const { bits: 1 }),
            val(2, U32_T, IrOp::Const { bits: 2 }),
            val(
                3,
                UVEC3_T,
                IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId),
            ),
            val(
                4,
                U32_T,
                IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
            ),
            val(
                16,
                UVEC3_T,
                IrOp::LoadBuiltIn(BuiltInKind::GlobalInvocationId),
            ),
            val(
                5,
                BOOL_T,
                IrOp::Compare {
                    predicate: ComparePredicate::Gt,
                    lhs: ValueId(4),
                    rhs: ValueId(0),
                },
            ),
            sub(6, BOOL_T, SubgroupOp::Any, &[5]),
            sub(7, BOOL_T, SubgroupOp::All, &[5]),
            sub(8, U32_T, SubgroupOp::BroadcastFirst, &[4, 5]),
            val(
                9,
                U32_T,
                IrOp::Select {
                    cond: ValueId(6),
                    if_true: ValueId(8),
                    if_false: ValueId(0),
                },
            ),
            val(
                10,
                U32_T,
                IrOp::Select {
                    cond: ValueId(7),
                    if_true: ValueId(9),
                    if_false: ValueId(1),
                },
            ),
            bin(11, BinaryOp::Shl, 4, 2),
            void_op(IrOp::SharedStore {
                byte_offset: ValueId(11),
                value: ValueId(10),
                predicate: None,
            }),
            val(
                12,
                U32_T,
                IrOp::Extract {
                    vector: ValueId(16),
                    index: 0,
                },
            ),
            val(
                13,
                U32_T,
                IrOp::Extract {
                    vector: ValueId(3),
                    index: 1,
                },
            ),
            val(
                14,
                UVEC2_T,
                IrOp::Construct {
                    elements: vec![ValueId(12), ValueId(13)],
                },
            ),
            val(15, VEC4_F32_T, IrOp::Const { bits: 0 }),
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(14),
                sample: None,
                value: ValueId(15),
                predicate: None,
            }),
            void_op(IrOp::Branch { target: BlockId(1) }),
        ],
    }
}

fn build_atomic_loop_and_exit_blocks() -> [IrBlock; 2] {
    [
        IrBlock {
            id: BlockId(1),
            instructions: vec![
                val(
                    20,
                    U32_T,
                    IrOp::Phi {
                        incoming: vec![(BlockId(0), ValueId(0)), (BlockId(1), ValueId(23))],
                    },
                ),
                val(
                    21,
                    U32_T,
                    IrOp::Phi {
                        incoming: vec![(BlockId(0), ValueId(0)), (BlockId(1), ValueId(26))],
                    },
                ),
                val(
                    22,
                    U32_T,
                    IrOp::BufferAtomic {
                        op: AtomicOp::Add,
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        value: ValueId(1),
                        predicate: None,
                    },
                ),
                val(
                    25,
                    U32_T,
                    IrOp::SharedLoad {
                        byte_offset: ValueId(0),
                    },
                ),
                bin(26, BinaryOp::Add, 22, 25),
                bin(23, BinaryOp::Add, 20, 1),
                val(
                    24,
                    BOOL_T,
                    IrOp::Compare {
                        predicate: ComparePredicate::Lt,
                        lhs: ValueId(23),
                        rhs: ValueId(2),
                    },
                ),
                void_op(IrOp::LoopMerge {
                    merge_block: BlockId(2),
                    continue_block: BlockId(1),
                }),
                void_op(IrOp::BranchConditional {
                    cond: ValueId(24),
                    true_target: BlockId(1),
                    false_target: BlockId(2),
                    merge_block: None,
                }),
            ],
        },
        IrBlock {
            id: BlockId(2),
            instructions: vec![
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(11),
                    value: ValueId(21),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        },
    ]
}

#[test]
fn wave64_workgroup_of_32_with_cross_half_reduction_emulates_with_padded_mask() {
    let module = compute_wave64(
        [32, 1, 1],
        vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        vec![build_cross_half_reduction_block()],
    );
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected [32,1,1] wave64 reduction to emulate cleanly, got {err}"),
    };
    assert_eq!(bin.required_subgroup_size, Some(32));
    assert!(bin.require_full_subgroups);
    assert_eq!(bin.workgroup_x_divisor, 2);
    assert_eq!(extract_local_size(&bin.words), Some([32, 1, 1]));
    let audit = SpirvAudit::from_words(&bin.words);
    let active = audit.active_predicates(32);
    audit.assert_masked_vote(Op::GroupNonUniformBallot, &active);
    let (stores, _, _, shared_loads) = audit.assert_guarded_ops(&active);
    assert_eq!(stores, 2);
    assert_eq!(shared_loads, 2);
    assert!(collect_body_ops(&bin.words).contains(&Op::GroupNonUniformShuffle));
    validate_spirv(&bin.words);
}

#[test]
fn padded_wave64_emulation_guards_vote_stores_and_loop_header_atomics() {
    for (wg, expected_local, total_threads) in [
        ([48, 1, 1], [32, 1, 1], 48),
        ([65, 1, 1], [64, 1, 1], 65),
        ([6, 6, 1], [32, 1, 1], 36),
    ] {
        let [loop_blk, exit_blk] = build_atomic_loop_and_exit_blocks();
        let module = compute_wave64(
            wg,
            vec![
                fixed_binding(0, 0, ResourceKind::StorageBuffer),
                fixed_binding(3, 0, ResourceKind::StorageTexture),
            ],
            vec![build_vote_and_stores_entry_block(), loop_blk, exit_blk],
        );
        let bin = match emit_via_registry(&module, &target_wave32_max()) {
            Ok(b) => b,
            Err(err) => panic!("expected {wg:?} padded emulation to emit cleanly, got {err}"),
        };
        assert_eq!(bin.required_subgroup_size, Some(32));
        assert!(bin.require_full_subgroups);
        assert_eq!(bin.workgroup_x_divisor, 2);
        assert_eq!(extract_local_size(&bin.words), Some(expected_local));
        let audit = SpirvAudit::from_words(&bin.words);
        let active = audit.active_predicates(total_threads);
        audit.assert_clamped_to(total_threads - 1);
        audit.assert_masked_vote(Op::GroupNonUniformBallot, &active);
        audit.assert_masked_vote(Op::GroupNonUniformAny, &active);
        audit.assert_all_masked(&active);
        let (stores, img_writes, atomics, shared_loads) = audit.assert_guarded_ops(&active);
        assert_eq!(stores, 4);
        assert_eq!(img_writes, 2);
        assert_eq!(atomics, 2);
        assert_eq!(shared_loads, 2);
        validate_spirv(&bin.words);
    }
}

fn b64(id: u32, op: BinaryOp, l: u32, r: u32) -> IrInst {
    val(
        id,
        U64_T,
        IrOp::Binary {
            op,
            lhs: ValueId(l),
            rhs: ValueId(r),
        },
    )
}

fn find_lsb64_broadcast_tail(mask64: u32, payload: u32, b: u32) -> Vec<IrInst> {
    let k = |id, ty, bits| val(id, ty, IrOp::Const { bits });
    let cvt = |id, v| val(id, U32_T, IrOp::Convert { value: ValueId(v) });
    let mut out = vec![
        k(b, U32_T, 0),
        k(b + 1, U32_T, 32),
        k(b + 2, U64_T, 32),
        k(b + 3, U32_T, u64::from(u32::MAX)),
        cvt(b + 4, mask64),
        b64(b + 5, BinaryOp::ShrLogical, mask64, b + 2),
        cvt(b + 6, b + 5),
    ];
    for (off, src) in [(7, b + 4), (8, b + 6)] {
        let value = ValueId(src);
        out.push(val(
            b + off,
            U32_T,
            IrOp::Unary {
                op: UnaryOp::FindLsb,
                value,
            },
        ));
        let op = IrOp::Compare {
            predicate: ComparePredicate::Ne,
            lhs: value,
            rhs: ValueId(b),
        };
        out.push(val(b + off + 2, BOOL_T, op));
    }
    out.push(bin(b + 11, BinaryOp::Add, b + 8, b + 1));
    for (id, c, t, f) in [
        (b + 12, b + 10, b + 11, b + 3),
        (b + 13, b + 9, b + 7, b + 12),
    ] {
        let op = IrOp::Select {
            cond: ValueId(c),
            if_true: ValueId(t),
            if_false: ValueId(f),
        };
        out.push(val(id, U32_T, op));
    }
    out.push(sub(
        b + 14,
        U32_T,
        SubgroupOp::Broadcast,
        &[payload, b + 13],
    ));
    let store = IrOp::StoreOutput {
        location: 0,
        value: ValueId(b + 14),
        predicate: None,
    };
    out.extend([void_op(store), void_op(IrOp::Return)]);
    out
}

#[test]
fn narrows_wave64_fragment_dynamic_find_lsb_active_mask_broadcast_via_shuffle() {
    let frag = |blocks| {
        let mut m = compute_wave64([1, 1, 1], Vec::new(), blocks);
        (m.stage, m.hw_stage) = (ShaderStage::Fragment, ShaderStage::Fragment);
        m
    };
    let blk = |id, instructions| IrBlock {
        id: BlockId(id),
        instructions,
    };
    let flat = |id, location| {
        val(
            id,
            U32_T,
            IrOp::LoadInput {
                location,
                interpolation: InterpolationMode::Flat,
            },
        )
    };
    let cvt = |id, ty, v| val(id, ty, IrOp::Convert { value: ValueId(v) });
    let phi = |id, v| {
        let incoming = vec![(BlockId(0), ValueId(v)), (BlockId(1), ValueId(v))];
        val(id, U32_T, IrOp::Phi { incoming })
    };
    let direct: Vec<_> = [
        flat(0, 0),
        flat(1, 1),
        val(2, BOOL_T, IrOp::Const { bits: 1 }),
        sub(3, U64_T, SubgroupOp::Ballot, &[2]),
        cvt(4, U64_T, 1),
        b64(5, BinaryOp::BitAnd, 3, 4),
    ]
    .into_iter()
    .chain(find_lsb64_broadcast_tail(5, 0, 10))
    .collect();
    let b2: Vec<_> = [
        phi(7, 4),
        phi(8, 6),
        cvt(9, U64_T, 7),
        cvt(10, U64_T, 8),
        b64(11, BinaryOp::Shl, 10, 2),
        b64(12, BinaryOp::BitOr, 9, 11),
    ]
    .into_iter()
    .chain(find_lsb64_broadcast_tail(12, 0, 20))
    .collect();
    let b0 = vec![
        flat(0, 0),
        val(1, BOOL_T, IrOp::Const { bits: 1 }),
        val(2, U64_T, IrOp::Const { bits: 32 }),
        sub(3, U64_T, SubgroupOp::Ballot, &[1]),
        cvt(4, U32_T, 3),
        b64(5, BinaryOp::ShrLogical, 3, 2),
        cvt(6, U32_T, 5),
        void_op(IrOp::BranchConditional {
            cond: ValueId(1),
            true_target: BlockId(1),
            false_target: BlockId(2),
            merge_block: Some(BlockId(2)),
        }),
    ];
    let cap = rspirv::dr::Operand::Capability(Capability::GroupNonUniformShuffle);
    let b1 = blk(1, vec![void_op(IrOp::Branch { target: BlockId(2) })]);
    for blocks in [vec![blk(0, direct)], vec![blk(0, b0), b1, blk(2, b2)]] {
        let Ok(out) = emit_via_registry(&frag(blocks), &target_wave32_max()) else {
            panic!("expected active-mask dynamic broadcast to narrow");
        };
        let caps = &decode_spirv_module(&out.words).capabilities;
        let ops = collect_body_ops(&out.words);
        assert!(caps.iter().any(|i| i.operands.first() == Some(&cap)));
        assert!(ops.contains(&Op::GroupNonUniformShuffle) && ops.contains(&Op::BitwiseAnd));
        assert!(!ops.contains(&Op::ULessThan));
        assert!(!ops.contains(&Op::GroupNonUniformBroadcast));
        validate_spirv(&out.words);
    }
    let unmasked: Vec<_> = [flat(0, 0), flat(1, 1), cvt(2, U64_T, 1)]
        .into_iter()
        .chain(find_lsb64_broadcast_tail(2, 0, 10))
        .collect();
    let err = emit_via_registry(&frag(vec![blk(0, unmasked)]), &target_wave32_max());
    let expected = EmissionErrorKind::UnsupportedWaveLowering;
    assert!(matches!(err, Err(ShaderError::EmissionFailed { reason, .. }) if reason == expected));
}
