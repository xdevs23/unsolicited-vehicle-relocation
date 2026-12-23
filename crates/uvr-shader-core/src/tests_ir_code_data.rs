// SPDX-License-Identifier: MIT

use crate::ir_rewrite::remap_op_uses;
use crate::tests_ir_interp::{InterpInput, interpret_module};
use crate::tests_ir_verify::{bin_val, load_flat, module_with_blocks, store_out, val, void_op};
use crate::{
    BinaryOp, BlockId, CodeDataTable, IrBlock, IrInst, IrModule, IrOp, IrType, IrVerifyError,
    OptimizationProfile, ScalarType, ValueId, optimize_module, verify_module,
};

const U32: IrType = IrType::Scalar(ScalarType::U32);
const U64: IrType = IrType::Scalar(ScalarType::U64);
const TABLE_BYTE: u32 = 8;
const TABLE_WORDS: [u32; 3] = [0x1111_1111, 0x2222_2222, 0x3333_3333];

fn table() -> CodeDataTable {
    let bytecode: Vec<u8> = [0xBF81_0000u32, 0xBF9F_0000]
        .iter()
        .chain(&TABLE_WORDS)
        .flat_map(|word| word.to_le_bytes())
        .collect();
    match CodeDataTable::from_bytecode(&bytecode, TABLE_BYTE) {
        Some(table) => table,
        None => panic!("table inside the bytecode must be embedded"),
    }
}

fn code_data_module(mut instructions: Vec<IrInst>) -> IrModule {
    instructions.push(void_op(IrOp::Return));
    let mut module = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    );
    module.code_data = Some(table());
    module
}

fn load(id: u32, byte_offset: u32) -> IrInst {
    val(
        id,
        U32,
        IrOp::LoadCodeData {
            byte_offset: ValueId(byte_offset),
        },
    )
}

fn count_loads(module: &IrModule) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| matches!(inst.op, IrOp::LoadCodeData { .. }))
        .count()
}

fn optimize_tier2(module: &IrModule) -> IrModule {
    match optimize_module(module, OptimizationProfile::Tier2HotThroughput) {
        Ok(optimized) => optimized,
        Err(err) => panic!("tier-2 optimization must keep the module valid, got {err}"),
    }
}

fn output(module: &IrModule, inputs: &InterpInput) -> u64 {
    match interpret_module(module, inputs) {
        Ok(out) => out.outputs[&0].lanes[0],
        Err(err) => panic!("module must interpret, got {err:?}"),
    }
}

#[test]
fn table_loads_words_by_byte_and_reads_zero_outside() {
    let table = table();
    assert_eq!(table.base_byte(), TABLE_BYTE);
    assert_eq!(table.words(), TABLE_WORDS);
    for (byte, word) in (TABLE_BYTE..).step_by(4).zip(TABLE_WORDS) {
        assert_eq!(table.load(byte), word);
    }
    assert_eq!(table.load(TABLE_BYTE - 4), 0);
    assert_eq!(table.load(TABLE_BYTE + 12), 0);
    assert_eq!(table.load(u32::MAX), 0);
}

#[test]
fn table_aligns_its_start_down_and_pads_a_partial_last_word() {
    let Some(table) = CodeDataTable::from_bytecode(&[1, 2, 3, 4, 5, 6], 6) else {
        panic!("start inside the padded last word must be embedded");
    };
    assert_eq!(table.base_byte(), 4);
    assert_eq!(table.words(), [0x0000_0605]);
    assert_eq!(CodeDataTable::from_bytecode(&[1, 2, 3, 4], 4), None);
    assert_eq!(CodeDataTable::from_bytecode(&[1, 2, 3, 4], 400), None);
}

#[test]
fn byte_offset_is_a_visited_and_remapped_use() {
    let mut op = IrOp::LoadCodeData {
        byte_offset: ValueId(7),
    };
    let mut uses = Vec::new();
    op.visit_uses(&mut |used| uses.push(used));
    assert_eq!(uses, [ValueId(7)]);
    remap_op_uses(&mut op, &mut |used| ValueId(used.0 + 1));
    assert_eq!(
        op,
        IrOp::LoadCodeData {
            byte_offset: ValueId(8)
        }
    );
}

#[test]
fn verifier_requires_a_table_and_word_types() {
    let valid = code_data_module(vec![load_flat(0, U32, 0), load(1, 0)]);
    assert_eq!(verify_module(&valid), Ok(()));

    let mut without_table = valid.clone();
    without_table.code_data = None;
    assert_eq!(
        verify_module(&without_table),
        Err(IrVerifyError::MissingCodeData {
            block: BlockId(0),
            inst_index: 1
        })
    );

    let wide_offset = code_data_module(vec![load_flat(0, U64, 0), load(1, 0)]);
    assert_eq!(
        verify_module(&wide_offset),
        Err(IrVerifyError::TypeMismatch {
            block: BlockId(0),
            inst_index: 1,
            expected: U32,
            actual: U64
        })
    );

    let wide_result = code_data_module(vec![
        load_flat(0, U32, 0),
        val(
            1,
            U64,
            IrOp::LoadCodeData {
                byte_offset: ValueId(0),
            },
        ),
    ]);
    assert_eq!(
        verify_module(&wide_result),
        Err(IrVerifyError::TypeMismatch {
            block: BlockId(0),
            inst_index: 1,
            expected: U32,
            actual: U64
        })
    );
}

#[test]
fn tier2_folds_constant_offsets_to_the_embedded_word() {
    for (byte, expected) in [
        (TABLE_BYTE + 4, u64::from(TABLE_WORDS[1])),
        (TABLE_BYTE + 12, 0),
        (0, 0),
    ] {
        let module = code_data_module(vec![
            val(
                0,
                U32,
                IrOp::Const {
                    bits: u64::from(byte),
                },
            ),
            load(1, 0),
            store_out(0, ValueId(1)),
        ]);
        let optimized = optimize_tier2(&module);
        assert_eq!(count_loads(&optimized), 0);
        assert_eq!(output(&module, &InterpInput::default()), expected);
        assert_eq!(output(&optimized, &InterpInput::default()), expected);
    }
}

#[test]
fn tier2_merges_equal_loads_and_removes_dead_ones() {
    let module = code_data_module(vec![
        load_flat(0, U32, 0),
        load_flat(1, U32, 1),
        load(2, 0),
        load(3, 0),
        load(4, 1),
        bin_val(5, U32, BinaryOp::Add, ValueId(2), ValueId(3)),
        store_out(0, ValueId(5)),
    ]);
    let optimized = optimize_tier2(&module);
    assert_eq!(count_loads(&optimized), 1);
    let Some(offset) = crate::tests_ir_interp::InterpValue::scalar(U32, u64::from(TABLE_BYTE + 8))
    else {
        panic!("word input must be representable");
    };
    let inputs = InterpInput {
        inputs: [(0, offset), (1, offset)].into(),
        ..InterpInput::default()
    };
    let expected = u64::from(TABLE_WORDS[2].wrapping_mul(2));
    assert_eq!(output(&module, &inputs), expected);
    assert_eq!(output(&optimized, &inputs), expected);
}
