// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, CodeDataErrorKind, ComparePredicate, IrBlock, IrErrorKind, IrInst, IrOp, IrType,
    ScalarType, ShaderError, ValueId,
};

use crate::code_data::embed_code_data;
use crate::code_pointer::CodePointers;

const IR_U32: IrType = IrType::Scalar(ScalarType::U32);
const IR_U64: IrType = IrType::Scalar(ScalarType::U64);
const IR_BOOL: IrType = IrType::Scalar(ScalarType::Bool);

fn ir_val(id: u32, result_type: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type,
        op,
    }
}

fn ir_term(op: IrOp) -> IrInst {
    IrInst {
        result: None,
        result_type: IrType::Void,
        op,
    }
}

struct DiamondBuilder {
    blocks: Vec<IrBlock>,
    next_id: u32,
    cur_block: u32,
    cur_insts: Vec<IrInst>,
    cur_addr: ValueId,
    cur_tag: ValueId,
}

impl DiamondBuilder {
    fn new() -> Self {
        let mut blocks = vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    ir_val(0, IR_U32, IrOp::Const { bits: 4 }),
                    ir_val(
                        1,
                        IR_U32,
                        IrOp::LoadRootConstant {
                            parameter: 0,
                            dword: 0,
                        },
                    ),
                    ir_val(2, IR_U32, IrOp::Const { bits: 0 }),
                    ir_val(3, IR_U32, IrOp::Const { bits: 1 }),
                    ir_val(
                        4,
                        IR_U32,
                        IrOp::LoadRootConstant {
                            parameter: 0,
                            dword: 1,
                        },
                    ),
                    ir_val(
                        5,
                        IR_BOOL,
                        IrOp::Compare {
                            predicate: ComparePredicate::Eq,
                            lhs: ValueId(4),
                            rhs: ValueId(2),
                        },
                    ),
                    ir_term(IrOp::BranchConditional {
                        cond: ValueId(5),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: None,
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![ir_term(IrOp::Branch { target: BlockId(3) })],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![ir_term(IrOp::Branch { target: BlockId(3) })],
            },
        ];
        blocks.reserve(80);
        Self {
            blocks,
            next_id: 12,
            cur_block: 3,
            cur_insts: vec![
                ir_val(
                    10,
                    IR_U32,
                    IrOp::Phi {
                        incoming: vec![(BlockId(1), ValueId(0)), (BlockId(2), ValueId(1))],
                    },
                ),
                ir_val(
                    11,
                    IR_U32,
                    IrOp::Phi {
                        incoming: vec![(BlockId(1), ValueId(2)), (BlockId(2), ValueId(3))],
                    },
                ),
            ],
            cur_addr: ValueId(10),
            cur_tag: ValueId(11),
        }
    }

    fn alloc(&mut self) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        id
    }

    fn append_diamond(&mut self, step: u32) {
        let cond_param = self.alloc();
        let cond_bool = self.alloc();
        let left = self.cur_block + 1;
        let right = self.cur_block + 2;
        let join = self.cur_block + 3;
        self.cur_insts.push(ir_val(
            cond_param.0,
            IR_U32,
            IrOp::LoadRootConstant {
                parameter: 0,
                dword: step + 2,
            },
        ));
        self.cur_insts.push(ir_val(
            cond_bool.0,
            IR_BOOL,
            IrOp::Compare {
                predicate: ComparePredicate::Eq,
                lhs: cond_param,
                rhs: ValueId(2),
            },
        ));
        self.cur_insts.push(ir_term(IrOp::BranchConditional {
            cond: cond_bool,
            true_target: BlockId(left),
            false_target: BlockId(right),
            merge_block: None,
        }));
        let flushed = std::mem::take(&mut self.cur_insts);
        self.blocks.push(IrBlock {
            id: BlockId(self.cur_block),
            instructions: flushed,
        });
        let left_tag = self.alloc();
        let right_tag = self.alloc();
        self.blocks.push(IrBlock {
            id: BlockId(left),
            instructions: vec![
                ir_val(
                    left_tag.0,
                    IR_U32,
                    IrOp::Select {
                        cond: cond_bool,
                        if_true: self.cur_tag,
                        if_false: ValueId(3),
                    },
                ),
                ir_term(IrOp::Branch {
                    target: BlockId(join),
                }),
            ],
        });
        self.blocks.push(IrBlock {
            id: BlockId(right),
            instructions: vec![
                ir_val(
                    right_tag.0,
                    IR_U32,
                    IrOp::Select {
                        cond: cond_bool,
                        if_true: ValueId(2),
                        if_false: self.cur_tag,
                    },
                ),
                ir_term(IrOp::Branch {
                    target: BlockId(join),
                }),
            ],
        });
        let next_addr = self.alloc();
        let next_tag = self.alloc();
        self.cur_insts = vec![
            ir_val(
                next_addr.0,
                IR_U32,
                IrOp::Phi {
                    incoming: vec![
                        (BlockId(left), self.cur_addr),
                        (BlockId(right), self.cur_addr),
                    ],
                },
            ),
            ir_val(
                next_tag.0,
                IR_U32,
                IrOp::Phi {
                    incoming: vec![(BlockId(left), left_tag), (BlockId(right), right_tag)],
                },
            ),
        ];
        self.cur_addr = next_addr;
        self.cur_tag = next_tag;
        self.cur_block = join;
    }

    fn finish(mut self) -> Vec<IrBlock> {
        let check = self.alloc();
        let load_blk = self.cur_block + 1;
        let exit_blk = self.cur_block + 2;
        self.cur_insts.push(ir_val(
            check.0,
            IR_BOOL,
            IrOp::Compare {
                predicate: ComparePredicate::Eq,
                lhs: self.cur_tag,
                rhs: ValueId(2),
            },
        ));
        self.cur_insts.push(ir_term(IrOp::BranchConditional {
            cond: check,
            true_target: BlockId(load_blk),
            false_target: BlockId(exit_blk),
            merge_block: None,
        }));
        let flushed = std::mem::take(&mut self.cur_insts);
        self.blocks.push(IrBlock {
            id: BlockId(self.cur_block),
            instructions: flushed,
        });
        let addr64 = self.alloc();
        let loaded = self.alloc();
        self.blocks.push(IrBlock {
            id: BlockId(load_blk),
            instructions: vec![
                ir_val(
                    addr64.0,
                    IR_U64,
                    IrOp::Convert {
                        value: self.cur_addr,
                    },
                ),
                ir_val(
                    loaded.0,
                    IR_U32,
                    IrOp::GlobalLoad {
                        addr: addr64,
                        coherent: false,
                    },
                ),
                ir_term(IrOp::Return),
            ],
        });
        self.blocks.push(IrBlock {
            id: BlockId(exit_blk),
            instructions: vec![ir_term(IrOp::Return)],
        });
        self.blocks
    }
}

#[test]
fn branch_diamond_chain_completes_within_memo_budget() {
    let mut builder = DiamondBuilder::new();
    for step in 0..24u32 {
        builder.append_diamond(step);
    }
    let mut blocks = builder.finish();
    let pointers = CodePointers {
        byte_by_base: [(ValueId(0), 4)].into_iter().collect(),
        ..CodePointers::default()
    };
    assert!(matches!(
        embed_code_data(&mut blocks, &pointers, &[0; 16]),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::CodeData(CodeDataErrorKind::AmbiguousAddress),
            ..
        })
    ));
}
