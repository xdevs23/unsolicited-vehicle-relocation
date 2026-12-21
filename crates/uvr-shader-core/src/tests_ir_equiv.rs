// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::tests_ir_interp::{InterpInput, InterpValue, interpret_module};
use crate::tests_ir_opt::optimize_verifying_each_pass;
use crate::tests_ir_verify::{bin_val, load_flat, module_with_blocks, store_out, val, void_op};
use crate::{
    BinaryOp, BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType,
    OptimizationProfile, ScalarType, UnaryOp, ValueId, verify_module,
};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0);
        let Ok(bound_u64) = u64::try_from(bound) else {
            panic!("bound exceeds u64");
        };
        let Ok(val) = usize::try_from(self.next() % bound_u64) else {
            panic!("modulo value exceeds usize");
        };
        val
    }
}

fn check_differential(module: &IrModule, inputs: &[InterpInput]) {
    assert_eq!(verify_module(module), Ok(()));
    let t1_mod = optimize_verifying_each_pass(module, OptimizationProfile::Tier1FastCold);
    let t2_mod = optimize_verifying_each_pass(module, OptimizationProfile::Tier2HotThroughput);

    for input in inputs {
        let orig = interpret_module(module, input);
        assert!(orig.is_ok(), "original exec failed: {orig:?}");
        assert_eq!(interpret_module(&t1_mod, input), orig);
        assert_eq!(interpret_module(&t2_mod, input), orig);
    }
}

fn pick_random_op(
    rng: &mut SplitMix64,
    insts: &mut Vec<IrInst>,
    next_id: &mut u32,
    a: ValueId,
    b: ValueId,
) -> IrOp {
    const BIN_OPS: &[BinaryOp] = &[
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Min,
        BinaryOp::Max,
        BinaryOp::BitAnd,
        BinaryOp::BitOr,
        BinaryOp::BitXor,
        BinaryOp::MulHigh,
    ];
    const UN_OPS: &[UnaryOp] = &[
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Not,
        UnaryOp::BitCount,
        UnaryOp::BitReverse,
        UnaryOp::FindLsb,
        UnaryOp::FindMsb,
        UnaryOp::Clz,
    ];
    match rng.next_usize(6) {
        0 => IrOp::Binary {
            op: BIN_OPS[rng.next_usize(BIN_OPS.len())],
            lhs: a,
            rhs: b,
        },
        1 => IrOp::Unary {
            op: UN_OPS[rng.next_usize(UN_OPS.len())],
            value: a,
        },
        2 => IrOp::BitFieldExtract {
            value: a,
            offset: ValueId(5),
            count: ValueId(6),
            signed: (rng.next() & 1) == 1,
        },
        3 => IrOp::BitFieldInsert {
            base: a,
            insert: b,
            offset: ValueId(5),
            count: ValueId(6),
        },
        4 => IrOp::Binary {
            op: if (rng.next() & 1) == 0 {
                BinaryOp::Shl
            } else {
                BinaryOp::ShrLogical
            },
            lhs: a,
            rhs: ValueId(5),
        },
        _ => {
            let cmp_id = *next_id;
            *next_id += 1;
            insts.push(val(
                cmp_id,
                IrType::Scalar(ScalarType::Bool),
                IrOp::Compare {
                    predicate: ComparePredicate::Lt,
                    lhs: a,
                    rhs: b,
                },
            ));
            IrOp::Select {
                cond: ValueId(cmp_id),
                if_true: a,
                if_false: b,
            }
        }
    }
}

fn random_alu_insts(rng: &mut SplitMix64) -> (Vec<IrInst>, ValueId, ValueId, u32) {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let mut insts = vec![
        load_flat(0, u32_t, 0),
        load_flat(1, u32_t, 1),
        val(
            2,
            u32_t,
            IrOp::Const {
                bits: rng.next() & 0xFFFF,
            },
        ),
        val(3, u32_t, IrOp::Const { bits: 0 }),
        val(4, u32_t, IrOp::Const { bits: 1 }),
        val(
            5,
            u32_t,
            IrOp::Const {
                bits: rng.next() & 15,
            },
        ),
        val(
            6,
            u32_t,
            IrOp::Const {
                bits: 1 + (rng.next() & 7),
            },
        ),
    ];
    let mut pool: Vec<ValueId> = (0..=6).map(ValueId).collect();
    let mut next_id = 7u32;
    for _ in 0..18 {
        let a = pool[rng.next_usize(pool.len())];
        let b = pool[rng.next_usize(pool.len())];
        let op = pick_random_op(rng, &mut insts, &mut next_id, a, b);
        insts.push(val(next_id, u32_t, op));
        pool.push(ValueId(next_id));
        next_id += 1;
    }
    (insts, pool[pool.len() - 1], pool[pool.len() - 2], next_id)
}

fn build_random_alu_branch_module(seed: u64) -> IrModule {
    let mut rng = SplitMix64::new(seed);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let (mut insts, final_a, final_b, mut next_id) = random_alu_insts(&mut rng);
    let cond_id = next_id;
    next_id += 1;
    insts.push(val(
        cond_id,
        bool_t,
        IrOp::Compare {
            predicate: ComparePredicate::Ne,
            lhs: final_a,
            rhs: ValueId(3),
        },
    ));
    insts.push(void_op(IrOp::BranchConditional {
        cond: ValueId(cond_id),
        true_target: BlockId(1),
        false_target: BlockId(2),
        merge_block: Some(BlockId(3)),
    }));
    let (t_res, f_res, phi_res, sh_res, out_res) =
        (next_id, next_id + 1, next_id + 2, next_id + 3, next_id + 4);
    module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: insts,
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    bin_val(t_res, u32_t, BinaryOp::Add, final_a, final_b),
                    void_op(IrOp::Branch { target: BlockId(3) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![
                    bin_val(f_res, u32_t, BinaryOp::BitXor, final_a, ValueId(2)),
                    void_op(IrOp::Branch { target: BlockId(3) }),
                ],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![
                    val(
                        phi_res,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![
                                (BlockId(1), ValueId(t_res)),
                                (BlockId(2), ValueId(f_res)),
                            ],
                        },
                    ),
                    void_op(IrOp::SharedStore {
                        byte_offset: ValueId(3),
                        value: ValueId(phi_res),
                        predicate: None,
                    }),
                    val(
                        sh_res,
                        u32_t,
                        IrOp::SharedLoad {
                            byte_offset: ValueId(3),
                        },
                    ),
                    bin_val(out_res, u32_t, BinaryOp::Add, ValueId(sh_res), final_b),
                    store_out(0, ValueId(out_res)),
                    void_op(IrOp::Return),
                ],
            },
        ],
    )
}

#[test]
fn randomized_differential_alu_bitfield_branch_and_memory_equivalence() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let edge_pairs: &[(u64, u64)] = &[
        (0, 0),
        (0, 1),
        (1, 0),
        (u64::from(u32::MAX), 1),
        (0x8000_0000, 0xFFFF_FFFF),
        (0x1234_5678, 0x9ABC_DEF0),
    ];
    let inputs: Vec<InterpInput> = edge_pairs
        .iter()
        .map(|&(a, b)| InterpInput {
            inputs: BTreeMap::from([
                (
                    0,
                    InterpValue {
                        ty: u32_t,
                        lanes: [a, 0, 0, 0],
                    },
                ),
                (
                    1,
                    InterpValue {
                        ty: u32_t,
                        lanes: [b, 0, 0, 0],
                    },
                ),
            ]),
            ..InterpInput::default()
        })
        .collect();

    for seed in 1..=24 {
        let module = build_random_alu_branch_module(seed);
        check_differential(&module, &inputs);
    }
}

fn build_float_and_signed_edge_module() -> IrModule {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let i32_t = IrType::Scalar(ScalarType::I32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                load_flat(0, f32_t, 0),
                load_flat(1, f32_t, 1),
                load_flat(2, i32_t, 2),
                load_flat(3, i32_t, 3),
                val(
                    4,
                    f32_t,
                    IrOp::Unary {
                        op: UnaryOp::Neg,
                        value: ValueId(0),
                    },
                ),
                val(
                    5,
                    f32_t,
                    IrOp::Unary {
                        op: UnaryOp::Neg,
                        value: ValueId(4),
                    },
                ),
                bin_val(6, f32_t, BinaryOp::Add, ValueId(5), ValueId(1)),
                val(
                    7,
                    bool_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::OrderedEq,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                val(
                    8,
                    bool_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::UnorderedNe,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                bin_val(9, i32_t, BinaryOp::Add, ValueId(2), ValueId(3)),
                bin_val(10, i32_t, BinaryOp::Min, ValueId(9), ValueId(9)),
                bin_val(11, f32_t, BinaryOp::Min, ValueId(0), ValueId(1)),
                bin_val(12, f32_t, BinaryOp::Min, ValueId(1), ValueId(0)),
                store_out(0, ValueId(6)),
                store_out(1, ValueId(7)),
                store_out(2, ValueId(8)),
                store_out(3, ValueId(10)),
                store_out(4, ValueId(11)),
                store_out(5, ValueId(12)),
                void_op(IrOp::Return),
            ],
        }],
    )
}

#[test]
fn differential_float_edge_cases_and_signed_integer_boundaries() {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let i32_t = IrType::Scalar(ScalarType::I32);
    let module = build_float_and_signed_edge_module();
    let float_vals: &[f32] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let int_vals: &[i32] = &[0, 1, -1, i32::MIN, i32::MAX];
    let mut inputs = Vec::new();
    for (&fa, &ia) in float_vals.iter().zip(int_vals.iter().cycle()) {
        for (&fb, &ib) in float_vals.iter().zip(int_vals.iter().rev().cycle()) {
            inputs.push(InterpInput {
                inputs: BTreeMap::from([
                    (
                        0,
                        InterpValue {
                            ty: f32_t,
                            lanes: [u64::from(fa.to_bits()), 0, 0, 0],
                        },
                    ),
                    (
                        1,
                        InterpValue {
                            ty: f32_t,
                            lanes: [u64::from(fb.to_bits()), 0, 0, 0],
                        },
                    ),
                    (
                        2,
                        InterpValue {
                            ty: i32_t,
                            lanes: [u64::from(u32::from_ne_bytes(ia.to_ne_bytes())), 0, 0, 0],
                        },
                    ),
                    (
                        3,
                        InterpValue {
                            ty: i32_t,
                            lanes: [u64::from(u32::from_ne_bytes(ib.to_ne_bytes())), 0, 0, 0],
                        },
                    ),
                ]),
                ..InterpInput::default()
            });
        }
    }
    check_differential(&module, &inputs);
}
