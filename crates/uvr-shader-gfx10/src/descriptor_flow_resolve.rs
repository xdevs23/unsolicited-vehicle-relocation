// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{BlockId, IrErrorKind, RootArgumentLayout, ShaderError, UserSgprContent};

use crate::decoder::Gfx10InstKind;
use crate::descriptor_flow::{DescriptorFlowAnalysis, DescriptorHeapKind, MimgSamplerSource};
use crate::descriptor_flow_lattice::{
    ConflictSources, SgprFlowState, SgprOrigin, table_stride_bytes,
};
use crate::descriptor_track::{
    mimg_srsrc_dwords, mimg_uses_sampler, mubuf_is_cache_op, smem_is_cache_op, smem_load_dwords,
    smem_uses_buffer_descriptor,
};
use crate::operand::{SMEM_SOFFSET_NULL, ScalarDst};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DescriptorOriginResolution {
    Single(u32),
    RootDescriptor(u32),
    Multi(Vec<u32>),
    ResourceHeap,
    Error(IrErrorKind),
}

pub(crate) fn validate_smem_table_fetch(
    block: BlockId,
    kind: &Gfx10InstKind,
    root_layout: &RootArgumentLayout,
    state: &SgprFlowState,
) -> Result<(), ShaderError> {
    let Gfx10InstKind::Smem {
        op,
        sdata: ScalarDst::Sgpr(_),
        sbase,
        soffset,
        offset,
        ..
    } = *kind
    else {
        return Ok(());
    };
    if smem_is_cache_op(op)
        || smem_uses_buffer_descriptor(op)
        || soffset != SMEM_SOFFSET_NULL
        || !matches!(smem_load_dwords(op), 4 | 8 | 16)
    {
        return Ok(());
    }
    let lo = state.get(usize::from(sbase));
    let hi = state.get(usize::from(sbase.saturating_add(1)));
    if let (
        Some(SgprOrigin::UserBase(UserSgprContent::DescriptorTable { parameter, .. })),
        Some(SgprOrigin::Const(_)),
    ) = (lo, hi)
    {
        let stride = table_stride_bytes(root_layout, *parameter);
        let valid = u32::try_from(offset).is_ok_and(|byte_off| byte_off.is_multiple_of(stride));
        if !valid {
            return Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::InvalidDescriptorTableOffset { offset },
            });
        }
    }
    Ok(())
}

const fn conflict_has_foreign_descriptor(s: ConflictSources) -> bool {
    s.contains(ConflictSources::ROOT_DESCRIPTOR)
        || s.contains(ConflictSources::SAMPLER_HEAP_FETCH)
        || s.contains(ConflictSources::RESOURCE_HEAP_FETCH)
        || s.contains(ConflictSources::SAMPLER_HEAP_BASE)
        || s.contains(ConflictSources::RESOURCE_HEAP_BASE)
}

const fn is_non_descriptor_patch(origin: &SgprOrigin) -> bool {
    match origin {
        SgprOrigin::Const(_)
        | SgprOrigin::Unknown
        | SgprOrigin::UserBase(UserSgprContent::RootConstants { .. }) => true,
        SgprOrigin::Conflict(s) => {
            !conflict_has_foreign_descriptor(*s) && !s.contains(ConflictSources::TABLE_FETCH)
        }
        _ => false,
    }
}

fn upper_word_compatible_with_table_set(
    word: &SgprOrigin,
    candidates: &BTreeSet<(u32, u32)>,
    base_has_unknown: bool,
) -> bool {
    match word {
        SgprOrigin::TableFetch { parameter, slot } => candidates.contains(&(*parameter, *slot)),
        SgprOrigin::TableSet { entries: upper, .. } => {
            if base_has_unknown {
                !upper.is_disjoint(candidates)
            } else {
                upper.is_subset(candidates)
            }
        }
        SgprOrigin::Conflict(s) if base_has_unknown => !conflict_has_foreign_descriptor(*s),
        other => is_non_descriptor_patch(other),
    }
}

fn resolve_table_origin(
    slice: &[SgprOrigin],
    base_sgpr: u8,
    pc: usize,
    root_layout: &RootArgumentLayout,
) -> DescriptorOriginResolution {
    match slice.first() {
        Some(&SgprOrigin::TableFetch { parameter, slot }) => {
            let compatible = slice[1..].iter().all(|w| match w {
                SgprOrigin::TableFetch {
                    parameter: p,
                    slot: s,
                } => (*p, *s) == (parameter, slot),
                SgprOrigin::TableSet { entries, .. } => {
                    entries.len() == 1 && entries.contains(&(parameter, slot))
                }
                other => is_non_descriptor_patch(other),
            });
            if !compatible {
                return DescriptorOriginResolution::Error(
                    IrErrorKind::ConflictingDescriptorSource { pc, base_sgpr },
                );
            }
            match root_layout.table_binding(parameter, slot) {
                Some(binding) => DescriptorOriginResolution::Single(binding),
                None => {
                    DescriptorOriginResolution::Error(IrErrorKind::InvalidDescriptorTableSlot {
                        parameter,
                        slot,
                    })
                }
            }
        }
        Some(SgprOrigin::TableSet {
            entries: candidates,
            has_unknown,
        }) => {
            let compatible = slice[1..]
                .iter()
                .all(|w| upper_word_compatible_with_table_set(w, candidates, *has_unknown));
            if !compatible {
                return DescriptorOriginResolution::Error(
                    IrErrorKind::ConflictingDescriptorSource { pc, base_sgpr },
                );
            }
            let mut namespace: Option<bool> = None;
            let mut bindings = BTreeSet::new();
            for &(parameter, slot) in candidates {
                let Some(is_sampler) = root_layout.table_is_sampler(parameter) else {
                    return DescriptorOriginResolution::Error(
                        IrErrorKind::InvalidDescriptorTableSlot { parameter, slot },
                    );
                };
                if let Some(prev) = namespace {
                    if prev != is_sampler {
                        return DescriptorOriginResolution::Error(
                            IrErrorKind::ConflictingDescriptorSource { pc, base_sgpr },
                        );
                    }
                } else {
                    namespace = Some(is_sampler);
                }
                let Some(binding) = root_layout.table_binding(parameter, slot) else {
                    return DescriptorOriginResolution::Error(
                        IrErrorKind::InvalidDescriptorTableSlot { parameter, slot },
                    );
                };
                bindings.extend([binding]);
            }
            let list: Vec<u32> = bindings.into_iter().collect();
            match list.as_slice() {
                [single] => DescriptorOriginResolution::Single(*single),
                [] => DescriptorOriginResolution::Error(IrErrorKind::ConflictingDescriptorSource {
                    pc,
                    base_sgpr,
                }),
                _ => DescriptorOriginResolution::Multi(list),
            }
        }
        _ => DescriptorOriginResolution::Error(IrErrorKind::ConflictingDescriptorSource {
            pc,
            base_sgpr,
        }),
    }
}

fn resolve_root_descriptor_origin(
    slice: &[SgprOrigin],
    base_sgpr: u8,
    dwords: u8,
    pc: usize,
    root_layout: &RootArgumentLayout,
) -> DescriptorOriginResolution {
    let valid_param = if matches!(dwords, 2 | 4)
        && let Some(&SgprOrigin::RootDescriptorLo { parameter }) = slice.first()
    {
        let hi_ok = matches!(
            slice.get(1),
            Some(SgprOrigin::RootDescriptorHi { parameter: p }) if *p == parameter
        ) || matches!(slice.get(1), Some(SgprOrigin::Unknown));
        let tail_ok = slice
            .get(2..)
            .is_none_or(|tail| tail.iter().all(is_non_descriptor_patch));
        (hi_ok && tail_ok).then_some(parameter)
    } else {
        None
    };
    match valid_param {
        Some(parameter) => match root_layout.root_descriptor_binding(parameter) {
            Some(binding) => DescriptorOriginResolution::RootDescriptor(binding),
            None => {
                DescriptorOriginResolution::Error(IrErrorKind::InvalidRootDescriptorParameter {
                    parameter,
                })
            }
        },
        None => DescriptorOriginResolution::Error(IrErrorKind::ConflictingDescriptorSource {
            pc,
            base_sgpr,
        }),
    }
}

fn resolve_sgpr_descriptor_origin(
    state: &SgprFlowState,
    base_sgpr: u8,
    dwords: u8,
    pc: usize,
    root_layout: &RootArgumentLayout,
) -> Option<DescriptorOriginResolution> {
    let idx = usize::from(base_sgpr);
    let end = idx.checked_add(usize::from(dwords))?;
    let slice = state.get(idx..end)?;

    let touches_table = slice.iter().any(|o| match o {
        SgprOrigin::TableFetch { .. } | SgprOrigin::TableSet { .. } => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::TABLE_FETCH),
        _ => false,
    });
    if touches_table {
        return Some(resolve_table_origin(slice, base_sgpr, pc, root_layout));
    }

    let touches_root_desc = slice.iter().any(|o| match o {
        SgprOrigin::RootDescriptorLo { .. } | SgprOrigin::RootDescriptorHi { .. } => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::ROOT_DESCRIPTOR),
        _ => false,
    });
    if touches_root_desc {
        return Some(resolve_root_descriptor_origin(
            slice,
            base_sgpr,
            dwords,
            pc,
            root_layout,
        ));
    }

    let touches_res_heap = slice.iter().any(|o| match o {
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Resource,
            ..
        } => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::RESOURCE_HEAP_FETCH),
        _ => false,
    });
    if touches_res_heap {
        let lane0_exact = matches!(
            slice.first(),
            Some(SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Resource,
                lane: 0,
            })
        );
        let upper_has_sampler = slice[1..].iter().any(|o| match o {
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                ..
            } => true,
            SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::SAMPLER_HEAP_FETCH),
            _ => false,
        });
        if lane0_exact && !upper_has_sampler {
            return Some(DescriptorOriginResolution::ResourceHeap);
        }
        return Some(DescriptorOriginResolution::Error(
            IrErrorKind::ConflictingDescriptorSource { pc, base_sgpr },
        ));
    }
    None
}

pub(crate) fn record_inst_descriptor_resolutions(
    block: BlockId,
    pc: usize,
    kind: &Gfx10InstKind,
    root_layout: &RootArgumentLayout,
    state: &SgprFlowState,
    analysis: &mut DescriptorFlowAnalysis,
) {
    let is_table_sampler =
        analysis.mimg_sampler_source(block, pc) == Some(MimgSamplerSource::TableBinding);
    let mut record = |base_sgpr: u8, dwords: u8| {
        if let Some(res) = resolve_sgpr_descriptor_origin(state, base_sgpr, dwords, pc, root_layout)
        {
            analysis.record_descriptor_resolution(block, pc, base_sgpr, dwords, res);
        }
    };
    match *kind {
        Gfx10InstKind::Smem { op, sbase, .. } if !smem_is_cache_op(op) => {
            let dwords = if smem_uses_buffer_descriptor(op) {
                4
            } else {
                2
            };
            record(sbase, dwords);
        }
        Gfx10InstKind::Mubuf { op, srsrc, .. } if !mubuf_is_cache_op(op) => {
            record(srsrc, 4);
        }
        Gfx10InstKind::Mtbuf { srsrc, .. } => {
            record(srsrc, 4);
        }
        Gfx10InstKind::Mimg {
            op,
            srsrc,
            ssamp,
            r128,
            ..
        } => {
            record(srsrc, mimg_srsrc_dwords(op, r128));
            if mimg_uses_sampler(op) && is_table_sampler {
                record(ssamp, 4);
            }
        }
        _ => {}
    }
}
