// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{
    BlockId, ImageDim, IrBlock, IrInst, IrModule, IrOp, IrType, ResourceRef, ScalarType, ValueId,
};
use crate::ir_rewrite::substitute_values;
use crate::ir_verify::{IrVerifyError, verify_module};
use crate::stage::{FragmentExecutionControl, ShaderStage, WaveSize};
use crate::user_data::RootArgumentLayout;

fn image_load_module(dim: ImageDim, level_type: IrType, sample: Option<ValueId>) -> IrModule {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let coord_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let res_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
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
            instructions: vec![
                IrInst {
                    result: Some(ValueId(0)),
                    result_type: u32_ty,
                    op: IrOp::Const { bits: 0 },
                },
                IrInst {
                    result: Some(ValueId(1)),
                    result_type: coord_ty,
                    op: IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                },
                IrInst {
                    result: Some(ValueId(2)),
                    result_type: level_type,
                    op: IrOp::Const { bits: 2 },
                },
                IrInst {
                    result: Some(ValueId(3)),
                    result_type: res_ty,
                    op: IrOp::ImageLoad {
                        texture: ResourceRef::Binding(0),
                        dim,
                        coords: ValueId(1),
                        sample,
                        lod: Some(ValueId(2)),
                        coherent: false,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ],
        }],
    }
}

#[test]
fn image_load_lod_participates_in_use_visit_rewrite_and_verification() {
    let op = IrOp::ImageLoad {
        texture: ResourceRef::Binding(0),
        dim: ImageDim::D2,
        coords: ValueId(1),
        sample: None,
        lod: Some(ValueId(2)),
        coherent: false,
    };
    let mut uses = Vec::new();
    op.visit_uses(&mut |id| uses.push(id));
    assert_eq!(uses, vec![ValueId(1), ValueId(2)]);

    let mut module = image_load_module(ImageDim::D2, IrType::Scalar(ScalarType::U32), None);
    let mut map = BTreeMap::new();
    map.extend([(ValueId(2), ValueId(9))]);
    assert!(substitute_values(&mut module, &map));
    assert!(matches!(
        module.blocks[0].instructions[3].op,
        IrOp::ImageLoad {
            lod: Some(ValueId(9)),
            ..
        }
    ));

    let valid = image_load_module(ImageDim::D2, IrType::Scalar(ScalarType::U32), None);
    assert_eq!(verify_module(&valid), Ok(()));

    let bad_type = image_load_module(ImageDim::D2, IrType::Scalar(ScalarType::F32), None);
    assert!(matches!(
        verify_module(&bad_type),
        Err(IrVerifyError::InvalidScalarKind { .. })
    ));

    let bad_msaa = image_load_module(
        ImageDim::D2Msaa,
        IrType::Scalar(ScalarType::U32),
        Some(ValueId(0)),
    );
    assert!(matches!(
        verify_module(&bad_msaa),
        Err(IrVerifyError::InvalidOperandCount { .. })
    ));
}
