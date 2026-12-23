// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{IrInst, IrOp, IrType, ScalarType, ShaderStage, ValueId};

use crate::opcodes::SOPP_OP_ENDPGM;
use crate::tests_exec_waterfall::{mubuf_store_dword, sopp};
use crate::tests_image_dim::lift_words;
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_ir_eval_ops::{EvalValue, eval_inst, lookup_val, scalar_of};

pub(crate) const TEXEL: [f32; 4] = [0.5, 1.0, -2.0, 4.0];
pub(crate) const F16_HALF: u32 = 0x3800;
pub(crate) const F16_ONE: u32 = 0x3C00;
pub(crate) const F16_NEG_TWO: u32 = 0xC000;
pub(crate) const F16_FOUR: u32 = 0x4400;
pub(crate) const INTEGER_TEXEL: [u32; 4] = [0x0003, 0xFFFE, 0x8000, 0x0041];

pub(crate) const fn halves(low: u32, high: u32) -> u32 {
    (high << 16) | low
}

fn texel_bits(ty: IrType) -> [u64; 4] {
    match scalar_of(ty) {
        ScalarType::F16 => [F16_HALF, F16_ONE, F16_NEG_TWO, F16_FOUR],
        ScalarType::F32 => TEXEL.map(f32::to_bits),
        _ => INTEGER_TEXEL,
    }
    .map(u64::from)
}

pub(crate) struct ImageShaderRun {
    instructions: Vec<IrInst>,
    values: BTreeMap<ValueId, (IrType, EvalValue)>,
    stored: BTreeMap<usize, u32>,
}

impl ImageShaderRun {
    pub(crate) fn new(
        stage: ShaderStage,
        vgprs: &[(u8, u32)],
        image: &[u32],
        observed: &[u8],
    ) -> Self {
        let mut words: Vec<u32> = vgprs
            .iter()
            .flat_map(|&(vgpr, bits)| vop1_mov_lit(vgpr, bits))
            .collect();
        words.extend_from_slice(image);
        for (offset, &vgpr) in (0u16..).step_by(4).zip(observed) {
            words.extend_from_slice(&mubuf_store_dword(vgpr, offset));
        }
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_words(stage, &words);
        let mut run = Self {
            instructions: module
                .blocks
                .iter()
                .flat_map(|b| b.instructions.clone())
                .collect(),
            values: BTreeMap::new(),
            stored: BTreeMap::new(),
        };
        run.evaluate();
        run
    }

    fn evaluate(&mut self) {
        for inst in &self.instructions {
            let value = match inst.op {
                IrOp::ImageLoad { .. } | IrOp::ImageSample { .. } | IrOp::ImageGather { .. } => {
                    let texel = texel_bits(inst.result_type);
                    match inst.result_type {
                        IrType::Scalar(_) => EvalValue::Scalar(texel[0]),
                        _ => EvalValue::Vector(texel.to_vec()),
                    }
                }
                IrOp::ImageQuerySize { .. } => EvalValue::Vector(vec![0; 4]),
                IrOp::ImageQueryLod { .. } => EvalValue::Vector(vec![0; 2]),
                IrOp::ImageAtomic { .. } => EvalValue::Scalar(0),
                IrOp::BufferStore { value, .. } => {
                    let bits = lookup_val(&self.values, value).1.as_scalar();
                    let Ok(bits) = u32::try_from(bits) else {
                        panic!("stored register {bits:#x} must fit in a dword");
                    };
                    self.stored.extend([(self.stored.len(), bits)]);
                    continue;
                }
                _ if inst.result.is_none() => continue,
                _ => eval_inst(inst, 0, &self.values),
            };
            if let Some(result) = inst.result {
                self.values.extend([(result, (inst.result_type, value))]);
            }
        }
    }

    pub(crate) fn image_op(&self) -> &IrOp {
        let found = self.instructions.iter().find(|inst| {
            matches!(
                inst.op,
                IrOp::ImageLoad { .. }
                    | IrOp::ImageStore { .. }
                    | IrOp::ImageAtomic { .. }
                    | IrOp::ImageSample { .. }
                    | IrOp::ImageGather { .. }
                    | IrOp::ImageQuerySize { .. }
                    | IrOp::ImageQueryLod { .. }
            )
        });
        let Some(inst) = found else {
            panic!("shader must contain an image operation");
        };
        &inst.op
    }

    pub(crate) fn lanes(&self, id: ValueId) -> Vec<u64> {
        match &lookup_val(&self.values, id).1 {
            EvalValue::Scalar(bits) => vec![*bits],
            EvalValue::Vector(lanes) => lanes.clone(),
        }
    }

    pub(crate) fn registers(&self) -> Vec<u32> {
        self.stored.values().copied().collect()
    }
}
