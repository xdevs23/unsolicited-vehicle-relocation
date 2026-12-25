// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BuiltInKind, IrModule, IrOp, IrType, ResourceRef, ValueId};
use crate::ir_cfg::{type_byte_size, value_types};
use crate::ir_const_eval::ConstValue;
use crate::ir_rewrite::substitute_values;
use crate::stage::ShaderStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemLoc {
    Shared {
        offset: ValueId,
    },
    Buffer {
        buffer: ResourceRef,
        offset: ValueId,
    },
    Global {
        addr: ValueId,
    },
    Output {
        location: u32,
    },
    BuiltIn {
        kind: BuiltInKind,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AliasKind {
    Must,
    May,
    None,
}

fn ranges_overlap(off_a: u64, size_a: u64, off_b: u64, size_b: u64) -> bool {
    let Some(end_a) = off_a.checked_add(size_a) else {
        return true;
    };
    let Some(end_b) = off_b.checked_add(size_b) else {
        return true;
    };
    off_a < end_b && off_b < end_a
}

fn offset_alias(
    off_a: ValueId,
    size_a: u64,
    off_b: ValueId,
    size_b: u64,
    consts: &BTreeMap<ValueId, u64>,
) -> AliasKind {
    if off_a == off_b {
        return AliasKind::Must;
    }
    if let (Some(&ca), Some(&cb)) = (consts.get(&off_a), consts.get(&off_b)) {
        if ca == cb {
            return AliasKind::Must;
        }
        if !ranges_overlap(ca, size_a, cb, size_b) {
            return AliasKind::None;
        }
    }
    AliasKind::May
}

fn mem_alias(
    a: MemLoc,
    size_a: u64,
    b: MemLoc,
    size_b: u64,
    consts: &BTreeMap<ValueId, u64>,
) -> AliasKind {
    match (a, b) {
        (MemLoc::Shared { offset: oa }, MemLoc::Shared { offset: ob }) => {
            offset_alias(oa, size_a, ob, size_b, consts)
        }
        (
            MemLoc::Buffer {
                buffer: ba,
                offset: oa,
            },
            MemLoc::Buffer {
                buffer: bb,
                offset: ob,
            },
        ) => {
            let same_buffer = match (ba, bb) {
                (ResourceRef::Binding(a), ResourceRef::Binding(b)) => a == b,
                (ResourceRef::Heap { index: ia, .. }, ResourceRef::Heap { index: ib, .. }) => {
                    ia == ib
                        || consts
                            .get(&ia)
                            .zip(consts.get(&ib))
                            .is_some_and(|(ca, cb)| ca == cb)
                }
                _ => false,
            };
            if same_buffer {
                offset_alias(oa, size_a, ob, size_b, consts)
            } else {
                AliasKind::May
            }
        }
        (MemLoc::Global { addr: aa }, MemLoc::Global { addr: ab }) => {
            offset_alias(aa, size_a, ab, size_b, consts)
        }
        (MemLoc::Global { .. }, MemLoc::Buffer { .. })
        | (MemLoc::Buffer { .. }, MemLoc::Global { .. }) => AliasKind::May,
        (MemLoc::Output { location: la }, MemLoc::Output { location: lb }) => {
            if la == lb {
                AliasKind::Must
            } else {
                AliasKind::None
            }
        }
        (MemLoc::BuiltIn { kind: ka }, MemLoc::BuiltIn { kind: kb }) => {
            if ka == kb {
                AliasKind::Must
            } else {
                AliasKind::None
            }
        }
        _ => AliasKind::None,
    }
}

#[derive(Clone, Copy)]
struct KnownLoad {
    loc: MemLoc,
    ty: IrType,
    size: u64,
    value: ValueId,
}

#[derive(Clone, Copy)]
struct PendingStore {
    loc: MemLoc,
    ty: IrType,
    size: u64,
    inst_idx: usize,
}

fn collect_const_u64s(module: &IrModule) -> BTreeMap<ValueId, u64> {
    let mut map = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result
                && let IrOp::Const { bits } = inst.op
                && let Some(cv) = ConstValue::from_const_op(inst.result_type, bits)
                && let Some(v) = cv.as_u64()
            {
                map.extend([(id, v)]);
            }
        }
    }
    map
}

fn classify_load(op: &IrOp) -> Option<MemLoc> {
    match *op {
        IrOp::SharedLoad { byte_offset } => Some(MemLoc::Shared {
            offset: byte_offset,
        }),
        IrOp::BufferLoad {
            buffer,
            byte_offset,
            ..
        } => Some(MemLoc::Buffer {
            buffer,
            offset: byte_offset,
        }),
        IrOp::GlobalLoad { addr, .. } => Some(MemLoc::Global { addr }),
        _ => None,
    }
}

fn classify_store(op: &IrOp) -> Option<(MemLoc, ValueId, Option<ValueId>)> {
    match *op {
        IrOp::SharedStore {
            byte_offset,
            value,
            predicate,
        } => Some((
            MemLoc::Shared {
                offset: byte_offset,
            },
            value,
            predicate,
        )),
        IrOp::BufferStore {
            buffer,
            byte_offset,
            value,
            predicate,
            ..
        } => Some((
            MemLoc::Buffer {
                buffer,
                offset: byte_offset,
            },
            value,
            predicate,
        )),
        IrOp::GlobalStore {
            addr,
            value,
            predicate,
            ..
        } => Some((MemLoc::Global { addr }, value, predicate)),
        IrOp::StoreOutput {
            location,
            value,
            predicate,
        } => Some((MemLoc::Output { location }, value, predicate)),
        IrOp::StoreBuiltIn {
            kind,
            value,
            predicate,
        } => Some((MemLoc::BuiltIn { kind }, value, predicate)),
        _ => None,
    }
}

const fn is_memory_clobber(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Barrier { .. }
            | IrOp::Demote { .. }
            | IrOp::BufferMaskedStore { .. }
            | IrOp::BufferFormatStore { .. }
            | IrOp::BufferAtomic { .. }
            | IrOp::BufferAtomicCompareExchange { .. }
            | IrOp::GlobalAtomic { .. }
            | IrOp::GlobalAtomicCompareExchange { .. }
            | IrOp::SharedAtomic { .. }
            | IrOp::SharedAtomicCompareExchange { .. }
            | IrOp::ImageAtomic { .. }
            | IrOp::ImageAtomicCompareExchange { .. }
            | IrOp::ImageStore { .. }
            | IrOp::ImageLoad { .. }
            | IrOp::ImageSample { .. }
            | IrOp::ImageGather { .. }
            | IrOp::ImageQuerySize { .. }
            | IrOp::ImageQueryLod { .. }
            | IrOp::BufferLoad { coherent: true, .. }
            | IrOp::BufferStore { coherent: true, .. }
            | IrOp::BufferFormatLoad { coherent: true, .. }
            | IrOp::GlobalLoad { coherent: true, .. }
            | IrOp::GlobalStore { coherent: true, .. }
    )
}

fn optimize_block_memory(
    block: &mut crate::ir::IrBlock,
    allow_store_forward: bool,
    val_types: &BTreeMap<ValueId, IrType>,
    consts: &BTreeMap<ValueId, u64>,
    replacements: &mut BTreeMap<ValueId, ValueId>,
) -> bool {
    let mut known_loads: Vec<KnownLoad> = Vec::new();
    let mut pending_stores: Vec<PendingStore> = Vec::new();
    let mut dead_indices: BTreeSet<usize> = BTreeSet::new();
    let mut changed = false;

    for (idx, inst) in block.instructions.iter().enumerate() {
        if is_memory_clobber(&inst.op) {
            known_loads.clear();
            pending_stores.clear();
            continue;
        }
        if matches!(inst.op, IrOp::BufferFormatLoad { .. }) {
            pending_stores.clear();
            continue;
        }
        if let Some(loc) = classify_load(&inst.op)
            && let Some(res_id) = inst.result
            && let Some(size) = type_byte_size(inst.result_type)
        {
            if let Some(hit) = known_loads.iter().find(|entry| {
                entry.ty == inst.result_type
                    && mem_alias(entry.loc, entry.size, loc, size, consts) == AliasKind::Must
            }) {
                replacements.extend([(res_id, hit.value)]);
                dead_indices.extend([idx]);
                changed = true;
                continue;
            }
            pending_stores
                .retain(|st| mem_alias(st.loc, st.size, loc, size, consts) == AliasKind::None);
            known_loads.push(KnownLoad {
                loc,
                ty: inst.result_type,
                size,
                value: res_id,
            });
            continue;
        }
        if let Some((loc, value, predicate)) = classify_store(&inst.op) {
            let Some(&val_ty) = val_types.get(&value) else {
                known_loads.clear();
                pending_stores.clear();
                continue;
            };
            let Some(size) = type_byte_size(val_ty) else {
                known_loads.clear();
                pending_stores.clear();
                continue;
            };
            if predicate.is_none() {
                let mut remaining_stores = Vec::with_capacity(pending_stores.len());
                for st in pending_stores {
                    let alias = mem_alias(st.loc, st.size, loc, size, consts);
                    if alias == AliasKind::Must && st.ty == val_ty {
                        dead_indices.extend([st.inst_idx]);
                        changed = true;
                    } else if alias == AliasKind::None {
                        remaining_stores.push(st);
                    }
                }
                pending_stores = remaining_stores;
                known_loads
                    .retain(|ld| mem_alias(ld.loc, ld.size, loc, size, consts) == AliasKind::None);
                if allow_store_forward
                    && !matches!(loc, MemLoc::Output { .. } | MemLoc::BuiltIn { .. })
                {
                    known_loads.push(KnownLoad {
                        loc,
                        ty: val_ty,
                        size,
                        value,
                    });
                }
                pending_stores.push(PendingStore {
                    loc,
                    ty: val_ty,
                    size,
                    inst_idx: idx,
                });
            } else {
                known_loads
                    .retain(|ld| mem_alias(ld.loc, ld.size, loc, size, consts) == AliasKind::None);
                pending_stores
                    .retain(|st| mem_alias(st.loc, st.size, loc, size, consts) == AliasKind::None);
            }
        }
    }

    if !dead_indices.is_empty() {
        let mut idx = 0usize;
        block.instructions.retain(|_| {
            let keep = !dead_indices.contains(&idx);
            idx += 1;
            keep
        });
    }
    changed
}

pub(crate) fn run_memory_opt(module: &mut IrModule) -> bool {
    let allow_store_forward = module.stage != ShaderStage::Fragment;
    let val_types = value_types(module);
    let consts = collect_const_u64s(module);
    let mut replacements = BTreeMap::new();
    let mut changed = false;

    for block in &mut module.blocks {
        if optimize_block_memory(
            block,
            allow_store_forward,
            &val_types,
            &consts,
            &mut replacements,
        ) {
            changed = true;
        }
    }

    if substitute_values(module, &replacements) {
        changed = true;
    }
    changed
}
