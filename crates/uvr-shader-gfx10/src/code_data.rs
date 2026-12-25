// SPDX-License-Identifier: MIT

use rustc_hash::FxHashSet;
use uvr_shader_core::{
    BlockId, CodeDataErrorKind, CodeDataTable, IrBlock, IrErrorKind, IrInst, IrOp, ShaderError,
    ValueId,
};

use crate::code_data_offset::ByteOffsetLowering;
use crate::code_pointer::CodePointers;
use crate::code_provenance::{Provenance, ProvenanceMap};
use crate::code_provenance_paths::AddressResolver;

struct CodeDataLoads {
    lowest_byte: u32,
    results: FxHashSet<ValueId>,
}

enum AccessKind {
    Load { result: ValueId },
    Write,
}

struct GlobalAccess {
    kind: AccessKind,
    addr: ValueId,
    lane_predicate: Option<ValueId>,
}

impl GlobalAccess {
    fn of_instruction(inst: &IrInst, pointers: &CodePointers) -> Option<Self> {
        let recorded = inst
            .result
            .and_then(|result| pointers.lane_predicate_by_access.get(&result))
            .copied();
        match inst.op {
            IrOp::GlobalLoad { addr, .. } => Some(Self {
                kind: AccessKind::Load {
                    result: inst.result?,
                },
                addr,
                lane_predicate: recorded,
            }),
            IrOp::GlobalStore {
                addr, predicate, ..
            }
            | IrOp::GlobalAtomic {
                addr, predicate, ..
            }
            | IrOp::GlobalAtomicCompareExchange {
                addr, predicate, ..
            } => Some(Self {
                kind: AccessKind::Write,
                addr,
                lane_predicate: recorded.or(predicate),
            }),
            _ => None,
        }
    }
}

const fn invalid_access(block: BlockId, reason: CodeDataErrorKind) -> ShaderError {
    ShaderError::InvalidIr {
        block,
        reason: IrErrorKind::CodeData(reason),
    }
}

fn find_code_data_loads(
    blocks: &[IrBlock],
    pointers: &CodePointers,
) -> Result<Option<CodeDataLoads>, ShaderError> {
    let provenance = ProvenanceMap::analyze(blocks, pointers)?;
    let mut resolver = AddressResolver::new(&provenance);
    let mut found: Option<CodeDataLoads> = None;
    for (node, block) in provenance.graph.blocks().iter().enumerate() {
        for access in block
            .instructions
            .iter()
            .filter_map(|inst| GlobalAccess::of_instruction(inst, pointers))
        {
            let origin = resolver.resolve(node, access.addr, access.lane_predicate);
            match (origin, access.kind) {
                (Provenance::Unvisited | Provenance::Foreign, _) => {}
                (Provenance::Ambiguous, _) => {
                    return Err(invalid_access(
                        block.id,
                        CodeDataErrorKind::AmbiguousAddress,
                    ));
                }
                (Provenance::Code { .. }, AccessKind::Write) => {
                    return Err(invalid_access(block.id, CodeDataErrorKind::Write));
                }
                (Provenance::Code { lowest_byte }, AccessKind::Load { result }) => {
                    let loads = found.get_or_insert_with(|| CodeDataLoads {
                        lowest_byte,
                        results: FxHashSet::default(),
                    });
                    loads.lowest_byte = loads.lowest_byte.min(lowest_byte);
                    loads.results.extend([result]);
                }
            }
        }
    }
    Ok(found)
}

fn zero_loads(blocks: &mut [IrBlock], results: &FxHashSet<ValueId>) {
    for block in blocks {
        for inst in &mut block.instructions {
            if matches!(inst.op, IrOp::GlobalLoad { .. })
                && inst.result.is_some_and(|result| results.contains(&result))
            {
                inst.op = IrOp::Const { bits: 0 };
            }
        }
    }
}

fn redirect_loads(blocks: &mut [IrBlock], results: &FxHashSet<ValueId>) {
    let mut lowering = ByteOffsetLowering::new(blocks);
    for block in blocks {
        lowering.enter_block();
        let original = std::mem::take(&mut block.instructions);
        let mut rewritten = Vec::with_capacity(original.len());
        for mut inst in original {
            if let IrOp::GlobalLoad { addr, .. } = inst.op
                && inst.result.is_some_and(|result| results.contains(&result))
            {
                inst.op = IrOp::LoadCodeData {
                    byte_offset: lowering.byte_offset(addr, &mut rewritten),
                };
            }
            rewritten.push(inst);
        }
        block.instructions = rewritten;
    }
}

pub(crate) fn embed_code_data(
    blocks: &mut [IrBlock],
    pointers: &CodePointers,
    bytecode: &[u8],
) -> Result<Option<CodeDataTable>, ShaderError> {
    if pointers.byte_by_base.is_empty() {
        return Ok(None);
    }
    let Some(loads) = find_code_data_loads(blocks, pointers)? else {
        return Ok(None);
    };
    let table = CodeDataTable::from_bytecode(bytecode, loads.lowest_byte);
    if table.is_some() {
        redirect_loads(blocks, &loads.results);
    } else {
        zero_loads(blocks, &loads.results);
    }
    Ok(table)
}
