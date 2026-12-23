// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{GlslStd450Op as GLOp, Op};
use uvr_shader_core::{
    BinaryOp, BlockId, IrBlock, IrModule, IrOp, IrType, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::validate_spirv;

#[test]
fn float_min_and_max_emit_glsl_nmin_and_nmax() {
    let f32_t = IrType::Scalar(ScalarType::F32);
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
            instructions: vec![
                val(0, f32_t, IrOp::Const { bits: 0x3F80_0000 }),
                val(1, f32_t, IrOp::Const { bits: 0x4000_0000 }),
                val(
                    2,
                    f32_t,
                    IrOp::Binary {
                        op: BinaryOp::Min,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                val(
                    3,
                    f32_t,
                    IrOp::Binary {
                        op: BinaryOp::Max,
                        lhs: ValueId(2),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("float min/max shader must emit");
    };
    validate_spirv(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    let ext_ops: Vec<u32> = spv
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instructions.iter())
        .filter(|i| i.class.opcode == Op::ExtInst)
        .filter_map(|i| match i.operands.get(1) {
            Some(&Operand::LiteralExtInstInteger(op)) => Some(op),
            _ => None,
        })
        .collect();
    assert!(ext_ops.contains(&(GLOp::NMin as u32)));
    assert!(ext_ops.contains(&(GLOp::NMax as u32)));
    assert!(!ext_ops.contains(&(GLOp::FMin as u32)));
    assert!(!ext_ops.contains(&(GLOp::FMax as u32)));
}
