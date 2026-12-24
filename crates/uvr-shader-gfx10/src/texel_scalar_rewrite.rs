// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rustc_hash::{FxHashMap, FxHashSet};
use uvr_shader_core::{IrInst, IrModule, IrOp, IrType, ScalarType, ShaderError, ValueId};

use crate::dense_val::DenseValSet;
use crate::ssa_rewrite::map_uses_in_op;
use crate::texel_scalar_infer::{ImageKey, infer_integer_images};
use crate::texel_walk::is_packed_16bit_vector;

const TEXEL_LANES: u8 = 4;

const fn integer_of_width(float: ScalarType, integer: ScalarType) -> Option<ScalarType> {
    match (float, integer) {
        (ScalarType::F32, _) => Some(integer),
        (ScalarType::F16, ScalarType::I32) => Some(ScalarType::I16),
        (ScalarType::F16, _) => Some(ScalarType::U16),
        _ => None,
    }
}

const fn texel_scalar(ty: IrType) -> Option<ScalarType> {
    match ty {
        IrType::Vector {
            lanes: TEXEL_LANES,
            scalar,
        } => Some(scalar),
        _ => None,
    }
}

const fn texel_vector(scalar: ScalarType) -> IrType {
    IrType::Vector {
        lanes: TEXEL_LANES,
        scalar,
    }
}

const fn defines(result: ValueId, scalar: ScalarType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(result),
        result_type: IrType::Scalar(scalar),
        op,
    }
}

struct TexelRetyper {
    scalars: BTreeMap<ImageKey, ScalarType>,
    retyped_casts: FxHashSet<ValueId>,
    next_id: u32,
}

impl TexelRetyper {
    fn alloc_id(&mut self) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn retyped_loads(&self, module: &IrModule) -> FxHashMap<ValueId, ScalarType> {
        module
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|inst| {
                let IrOp::ImageLoad { texture, .. } = inst.op else {
                    return None;
                };
                let integer = *self.scalars.get(&texture.into())?;
                let scalar = integer_of_width(texel_scalar(inst.result_type)?, integer)?;
                Some((inst.result?, scalar))
            })
            .collect()
    }

    fn retype_loads(&mut self, module: &mut IrModule) {
        let loads = self.retyped_loads(module);
        if loads.is_empty() {
            return;
        }
        for block in &mut module.blocks {
            let original = std::mem::take(&mut block.instructions);
            block.instructions.reserve(original.len());
            for mut inst in original {
                if let Some(&scalar) = inst.result.and_then(|result| loads.get(&result)) {
                    inst.result_type = texel_vector(scalar);
                } else if let IrOp::Extract { vector, .. } = inst.op
                    && let Some(&scalar) = loads.get(&vector)
                {
                    let channel = self.alloc_id();
                    block
                        .instructions
                        .push(defines(channel, scalar, inst.op.clone()));
                    inst.op = IrOp::Bitcast { value: channel };
                    if let Some(result) = inst.result {
                        self.retyped_casts.extend([result]);
                    }
                }
                block.instructions.push(inst);
            }
        }
    }

    fn retype_store(
        &mut self,
        definitions: &FxHashMap<ValueId, IrInst>,
        value: ValueId,
        integer: ScalarType,
        out: &mut Vec<IrInst>,
    ) -> Option<ValueId> {
        let texel = definitions.get(&value)?;
        let IrOp::Construct { elements } = &texel.op else {
            return None;
        };
        let scalar = integer_of_width(texel_scalar(texel.result_type)?, integer)?;
        let mut channels: Vec<ValueId> = Vec::with_capacity(elements.len());
        for (index, &element) in elements.iter().enumerate() {
            if let Some(known) = elements[..index].iter().position(|&seen| seen == element) {
                channels.push(channels[known]);
                continue;
            }
            let op = match definitions.get(&element).map(|inst| &inst.op) {
                Some(&IrOp::Const { bits }) => IrOp::Const { bits },
                Some(&IrOp::Bitcast { value }) => IrOp::Bitcast { value },
                _ => IrOp::Bitcast { value: element },
            };
            let channel = self.alloc_id();
            if matches!(op, IrOp::Bitcast { .. }) {
                self.retyped_casts.extend([channel]);
            }
            out.push(defines(channel, scalar, op));
            channels.push(channel);
        }
        let result = self.alloc_id();
        out.push(IrInst {
            result: Some(result),
            result_type: texel_vector(scalar),
            op: IrOp::Construct { elements: channels },
        });
        Some(result)
    }

    fn retype_stores(&mut self, module: &mut IrModule) {
        let definitions: FxHashMap<ValueId, IrInst> = module
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|inst| {
                matches!(
                    inst.op,
                    IrOp::Construct { .. } | IrOp::Const { .. } | IrOp::Bitcast { .. }
                )
            })
            .filter_map(|inst| Some((inst.result?, inst.clone())))
            .collect();
        for block in &mut module.blocks {
            let original = std::mem::take(&mut block.instructions);
            block.instructions.reserve(original.len());
            for mut inst in original {
                if let IrOp::ImageStore { texture, value, .. } = &mut inst.op
                    && let Some(&integer) = self.scalars.get(&ImageKey::from(*texture))
                    && let Some(retyped) =
                        self.retype_store(&definitions, *value, integer, &mut block.instructions)
                {
                    *value = retyped;
                }
                block.instructions.push(inst);
            }
        }
    }
}

fn forward_matching_bitcasts(module: &mut IrModule, retyped_casts: &FxHashSet<ValueId>) {
    let mut types: FxHashMap<ValueId, IrType> = FxHashMap::default();
    let mut sources: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for inst in module.blocks.iter().flat_map(|block| &block.instructions) {
        if let Some(result) = inst.result {
            types.extend([(result, inst.result_type)]);
            if let IrOp::Bitcast { value } = inst.op {
                sources.extend([(result, value)]);
            }
        }
    }
    let origin = |mut value: ValueId| {
        while retyped_casts.contains(&value) {
            let Some(&source) = sources.get(&value) else {
                break;
            };
            value = source;
        }
        value
    };
    let forwarded: FxHashMap<ValueId, ValueId> = sources
        .iter()
        .filter(|&(&cast, &input)| retyped_casts.contains(&cast) || retyped_casts.contains(&input))
        .map(|(&cast, &input)| (cast, origin(input)))
        .filter(|(cast, source)| types.get(cast) == types.get(source))
        .collect();
    for inst in module
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        if let IrOp::Bitcast { value } = &mut inst.op
            && retyped_casts.contains(value)
        {
            let root = origin(*value);
            let valid_pack = !is_packed_16bit_vector(inst.result_type)
                || matches!(
                    types.get(&root),
                    Some(IrType::Scalar(ScalarType::U32 | ScalarType::I32))
                );
            if valid_pack {
                *value = root;
            }
        }
        map_uses_in_op(&mut inst.op, &mut |used| {
            if let Some(&source) = forwarded.get(used) {
                *used = source;
            }
        });
    }
}

pub(crate) fn retype_integer_images(
    module: &mut IrModule,
    masked_writes: &DenseValSet,
) -> Result<(), ShaderError> {
    let scalars = infer_integer_images(module, masked_writes)?;
    if scalars.is_empty() {
        return Ok(());
    }
    let next_id = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| inst.result.map(|id| id.0.saturating_add(1)))
        .max()
        .unwrap_or(0);
    let mut retyper = TexelRetyper {
        scalars,
        retyped_casts: FxHashSet::default(),
        next_id,
    };
    retyper.retype_loads(module);
    retyper.retype_stores(module);
    forward_matching_bitcasts(module, &retyper.retyped_casts);
    Ok(())
}
