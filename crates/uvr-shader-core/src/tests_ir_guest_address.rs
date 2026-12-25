// SPDX-License-Identifier: MIT

use crate::ir::{
    BinaryOp, BlockId, IndexUniformity, IrBlock, IrInst, IrModule, IrOp, IrType, ResourceRef,
    ScalarType, ValueId,
};
use crate::ir_opt::{OptimizationProfile, optimize_module};
use crate::ir_verify::{IrVerifyError, verify_module};
use crate::stage::{FragmentExecutionControl, ShaderStage, WaveSize};
use crate::user_data::RootArgumentLayout;

const U32: IrType = IrType::Scalar(ScalarType::U32);
const U64: IrType = IrType::Scalar(ScalarType::U64);

fn value(id: u32, result_type: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type,
        op,
    }
}

fn module(mut instructions: Vec<IrInst>) -> IrModule {
    instructions.push(IrInst {
        result: None,
        result_type: IrType::Void,
        op: IrOp::Return,
    });
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

fn address_of(buffer: ResourceRef) -> IrOp {
    IrOp::BufferGuestAddress { buffer }
}

fn address_reads(module: &IrModule) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| matches!(inst.op, IrOp::BufferGuestAddress { .. }))
        .count()
}

#[test]
fn guest_addresses_must_be_64_bit_and_use_defined_heap_indices() {
    let view = ResourceRef::Binding(3);
    assert_eq!(
        verify_module(&module(vec![value(0, U64, address_of(view))])),
        Ok(())
    );
    assert_eq!(
        verify_module(&module(vec![value(0, U32, address_of(view))])),
        Err(IrVerifyError::TypeMismatch {
            block: BlockId(0),
            inst_index: 0,
            expected: U64,
            actual: U32,
        })
    );
    let undefined_slot = ResourceRef::Heap {
        index: ValueId(9),
        uniformity: IndexUniformity::NonUniform,
    };
    assert!(verify_module(&module(vec![value(0, U64, address_of(undefined_slot))])).is_err());
}

#[test]
fn optimizer_shares_equal_guest_addresses_and_drops_unused_ones() {
    let (view, unused) = (ResourceRef::Binding(3), ResourceRef::Binding(4));
    let mut instructions = vec![
        value(0, U64, address_of(view)),
        value(1, U64, address_of(view)),
        value(2, U64, address_of(unused)),
        value(
            3,
            U64,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: ValueId(0),
                rhs: ValueId(1),
            },
        ),
        value(4, U32, IrOp::Const { bits: 7 }),
    ];
    instructions.push(IrInst {
        result: None,
        result_type: IrType::Void,
        op: IrOp::GlobalStore {
            addr: ValueId(3),
            value: ValueId(4),
            predicate: None,
            coherent: false,
        },
    });
    let optimized = match optimize_module(
        &module(instructions),
        OptimizationProfile::Tier2HotThroughput,
    ) {
        Ok(optimized) => optimized,
        Err(err) => panic!("guest address module must optimize, got {err}"),
    };
    assert_eq!(address_reads(&optimized), 1);
}
