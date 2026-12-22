// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, HashMap};

use uvr_gfx_core::{GfxError, InlineSamplerBinding, SamplerDesc, ShaderStage};
use uvr_shader_core::{BindingCount, IrModule, IrOp, ResourceBinding, ResourceKind, SamplerRef};

pub const INLINE_SAMPLER_SET: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineInlineSamplers {
    pub stage_remaps: Vec<Vec<(u32, u32)>>,
    pub bindings: Vec<InlineSamplerBinding>,
}

fn max_reserved_sampler_slot(stages: &[(ShaderStage, &[ResourceBinding])]) -> Option<u32> {
    let mut max_slot: Option<u32> = None;
    for &(_, bindings) in stages {
        for binding in bindings {
            let reserves_slot = !matches!(binding.kind, ResourceKind::InlineSampler(_))
                && (binding.set == INLINE_SAMPLER_SET || binding.kind == ResourceKind::Sampler);
            if !reserves_slot {
                continue;
            }
            let extra = match binding.count {
                BindingCount::Fixed(count) => count.saturating_sub(1),
                BindingCount::Unbounded => 0,
            };
            let last_slot = binding.binding.saturating_add(extra);
            max_slot = Some(max_slot.map_or(last_slot, |prev| prev.max(last_slot)));
        }
    }
    max_slot
}

fn compute_stage_inline_remap(
    bindings: &[ResourceBinding],
    slot_by_desc: &HashMap<SamplerDesc, u32>,
) -> BTreeMap<u32, u32> {
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    for binding in bindings {
        if let ResourceKind::InlineSampler(desc) = binding.kind
            && let Some(&assigned_slot) = slot_by_desc.get(&desc)
        {
            remap.extend([(binding.binding, assigned_slot)]);
        }
    }
    remap
}

fn rewrite_stage_inline_samplers(
    module: &mut IrModule,
    slot_by_desc: &HashMap<SamplerDesc, u32>,
) -> Vec<(u32, u32)> {
    let remap = compute_stage_inline_remap(&module.bindings, slot_by_desc);
    if remap.is_empty() {
        return Vec::new();
    }

    let mut seen_inline_slots: BTreeSet<u32> = BTreeSet::new();
    let mut rewritten_bindings = Vec::with_capacity(module.bindings.len());
    for binding in &module.bindings {
        if let ResourceKind::InlineSampler(desc) = binding.kind
            && let Some(&assigned_slot) = slot_by_desc.get(&desc)
        {
            if seen_inline_slots.insert(assigned_slot) {
                rewritten_bindings.push(ResourceBinding::new(
                    INLINE_SAMPLER_SET,
                    assigned_slot,
                    ResourceKind::InlineSampler(desc),
                    BindingCount::Fixed(1),
                ));
            }
        } else {
            rewritten_bindings.push(*binding);
        }
    }

    module.bindings = rewritten_bindings;
    for block in &mut module.blocks {
        for inst in &mut block.instructions {
            match &mut inst.op {
                IrOp::ImageSample {
                    sampler: SamplerRef::Binding(sampler_binding),
                    ..
                }
                | IrOp::ImageGather {
                    sampler: SamplerRef::Binding(sampler_binding),
                    ..
                } => {
                    if let Some(&assigned_slot) = remap.get(sampler_binding) {
                        *sampler_binding = assigned_slot;
                    }
                }
                _ => {}
            }
        }
    }

    remap.into_iter().collect()
}

fn collect_inline_sampler_slots(
    stages: &[(ShaderStage, &[ResourceBinding])],
) -> Result<(HashMap<SamplerDesc, u32>, Vec<InlineSamplerBinding>), GfxError> {
    let mut stage_order: Vec<usize> = (0..stages.len()).collect();
    stage_order.sort_by_key(|&idx| (stages[idx].0.rank(), idx));

    let max_reserved = max_reserved_sampler_slot(stages);
    let mut next_slot: Option<u32> = None;
    let mut slot_by_desc: HashMap<SamplerDesc, u32> = HashMap::new();
    let mut assigned_bindings: Vec<InlineSamplerBinding> = Vec::new();

    for &idx in &stage_order {
        let mut stage_inlines: Vec<(u32, u32, SamplerDesc)> = stages[idx]
            .1
            .iter()
            .filter_map(|b| b.kind.inline_sampler().map(|desc| (b.set, b.binding, desc)))
            .collect();
        stage_inlines.sort_by_key(|&(set, binding, _)| (set, binding));

        for (_, _, desc) in stage_inlines {
            if slot_by_desc.contains_key(&desc) {
                continue;
            }
            let slot = match next_slot {
                None => match max_reserved {
                    None => 0,
                    Some(max_slot) => max_slot
                        .checked_add(1)
                        .ok_or(GfxError::HandleSpaceExhausted)?,
                },
                Some(prev) => prev.checked_add(1).ok_or(GfxError::HandleSpaceExhausted)?,
            };
            next_slot = Some(slot);
            slot_by_desc.extend([(desc, slot)]);
            assigned_bindings.push(InlineSamplerBinding {
                set: INLINE_SAMPLER_SET,
                binding: slot,
                desc,
            });
        }
    }

    Ok((slot_by_desc, assigned_bindings))
}

fn collect_module_inline_sampler_slots(
    modules: &[IrModule],
) -> Result<(HashMap<SamplerDesc, u32>, Vec<InlineSamplerBinding>), GfxError> {
    let stage_bindings: Vec<(ShaderStage, &[ResourceBinding])> = modules
        .iter()
        .map(|module| (module.stage, module.bindings.as_slice()))
        .collect();
    collect_inline_sampler_slots(&stage_bindings)
}

pub fn plan_pipeline_inline_samplers(
    stages: &[(ShaderStage, &[ResourceBinding])],
) -> Result<PipelineInlineSamplers, GfxError> {
    let (slot_by_desc, assigned_bindings) = collect_inline_sampler_slots(stages)?;
    if assigned_bindings.is_empty() {
        return Ok(PipelineInlineSamplers {
            stage_remaps: vec![Vec::new(); stages.len()],
            bindings: Vec::new(),
        });
    }

    let stage_remaps = stages
        .iter()
        .map(|&(_, bindings)| {
            compute_stage_inline_remap(bindings, &slot_by_desc)
                .into_iter()
                .collect()
        })
        .collect();

    Ok(PipelineInlineSamplers {
        stage_remaps,
        bindings: assigned_bindings,
    })
}

pub fn assign_pipeline_inline_samplers(
    modules: &mut [IrModule],
) -> Result<PipelineInlineSamplers, GfxError> {
    let (slot_by_desc, assigned_bindings) = collect_module_inline_sampler_slots(modules)?;
    if assigned_bindings.is_empty() {
        return Ok(PipelineInlineSamplers {
            stage_remaps: vec![Vec::new(); modules.len()],
            bindings: Vec::new(),
        });
    }

    let stage_remaps = modules
        .iter_mut()
        .map(|module| rewrite_stage_inline_samplers(module, &slot_by_desc))
        .collect();

    Ok(PipelineInlineSamplers {
        stage_remaps,
        bindings: assigned_bindings,
    })
}

pub fn rewrite_pipeline_inline_samplers(modules: &mut [IrModule]) -> Result<(), GfxError> {
    assign_pipeline_inline_samplers(modules).map(|_| ())
}
