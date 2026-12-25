// SPDX-License-Identifier: MIT

use rustc_hash::FxHashMap;
use uvr_shader_core::{BlockId, IrOp, IrType, ScalarType, ShaderError, ValueId};

use crate::decoder::DecodedInst;
use crate::lift::LiftContext;
use crate::operand::ScalarDst;

const SOP1_INSTRUCTION_BYTES: u32 = 4;

#[derive(Default)]
pub(crate) struct CodePointers {
    pub(crate) program_reads_pc: bool,
    pub(crate) byte_by_base: FxHashMap<ValueId, u32>,
    pub(crate) lane_predicate_by_access: FxHashMap<ValueId, ValueId>,
    pub(crate) data_starts: Vec<u32>,
}

impl CodePointers {
    pub(crate) fn set_instruction_extents(&mut self, instructions: &[DecodedInst]) {
        if !self.program_reads_pc {
            return;
        }
        let mut spans: Vec<(u32, u32)> = instructions
            .iter()
            .filter_map(|inst| {
                let start = u32::try_from(inst.pc).ok()?;
                let len = u32::try_from(inst.byte_len).ok()?;
                let end = start.checked_add(len)?;
                (end > start).then_some((start, end))
            })
            .collect();
        spans.sort_unstable();
        self.data_starts.clear();
        let mut cursor = 0u32;
        for (start, end) in spans {
            if start > cursor {
                self.data_starts.push(cursor);
            }
            cursor = cursor.max(end);
        }
        self.data_starts.push(cursor);
    }

    pub(crate) fn data_floor(&self, byte: u32) -> u32 {
        let after = self.data_starts.partition_point(|&start| start <= byte);
        after.checked_sub(1).map_or(0, |idx| self.data_starts[idx])
    }
}

impl LiftContext<'_> {
    pub(crate) fn write_next_instruction_address(
        &mut self,
        block: BlockId,
        op: u8,
        sdst: ScalarDst,
        pc: usize,
    ) -> Result<(), ShaderError> {
        let next_byte = u32::try_from(pc)
            .ok()
            .and_then(|byte| byte.checked_add(SOP1_INSTRUCTION_BYTES))
            .ok_or(ShaderError::UnsupportedInstruction {
                opcode: u32::from(op),
                offset: pc,
            })?;
        let low = self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::Const {
                bits: u64::from(next_byte),
            },
        );
        self.code_pointers.byte_by_base.extend([(low, next_byte)]);
        let high = self.ssa.emit_const(ScalarType::U32, 0);
        let address = self.concat_u64(block, low, high);
        self.write_sdst_pair64(block, sdst, address);
        Ok(())
    }

    pub(crate) fn record_access_lanes(&mut self, access: ValueId, predicate: ValueId) {
        self.code_pointers
            .lane_predicate_by_access
            .extend([(access, predicate)]);
    }

    pub(crate) fn emit_scalar_global_load(
        &mut self,
        block: BlockId,
        addr: ValueId,
        coherent: bool,
    ) -> ValueId {
        self.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::GlobalLoad { addr, coherent },
        )
    }

    pub(crate) fn emit_lane_global_load(
        &mut self,
        block: BlockId,
        addr: ValueId,
        coherent: bool,
    ) -> ValueId {
        let predicate = if self.code_pointers.program_reads_pc {
            self.active_lane_predicate(block)
        } else {
            None
        };
        let loaded = self.emit_scalar_global_load(block, addr, coherent);
        if let Some(predicate) = predicate {
            self.record_access_lanes(loaded, predicate);
        }
        loaded
    }
}
