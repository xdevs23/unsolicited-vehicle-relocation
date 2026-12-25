// SPDX-License-Identifier: MIT

use rspirv::dr::{InsertPoint, Instruction};
use spirv::{MemorySemantics, Op, Scope};
use uvr_shader_core::{EmissionErrorKind, MemoryScope, ShaderError, ValueId};

use crate::emit_ops::Emitter;

impl Emitter<'_> {
    pub fn emit_barrier(
        &mut self,
        execution: Option<MemoryScope>,
        memory: MemoryScope,
    ) -> Result<(), ShaderError> {
        let (mem_scope, semantics) = match memory {
            MemoryScope::Workgroup => (
                Scope::Workgroup,
                MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY,
            ),
            MemoryScope::Device => (
                Scope::Device,
                MemorySemantics::ACQUIRE_RELEASE
                    | MemorySemantics::UNIFORM_MEMORY
                    | self.plan.usage.coherent.storage_classes(),
            ),
        };
        let mem_scope_id = self.types.scope_const(&mut self.builder, mem_scope);
        let sem_id = self
            .types
            .memory_semantics_const(&mut self.builder, semantics);
        if let Some(exec) = execution {
            let exec_scope = match exec {
                MemoryScope::Workgroup => Scope::Workgroup,
                MemoryScope::Device => {
                    return Err(self.err(EmissionErrorKind::UnsupportedOperation));
                }
            };
            let exec_scope_id = self.types.scope_const(&mut self.builder, exec_scope);
            self.builder
                .control_barrier(exec_scope_id, mem_scope_id, sem_id)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
        } else {
            self.builder
                .memory_barrier(mem_scope_id, sem_id)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
        }
    }

    pub fn emit_demote(&mut self, predicate: Option<ValueId>) -> Result<(), ShaderError> {
        let pred_w = match predicate {
            Some(p) => Some(self.lookup(p)?.1.lo()),
            None => None,
        };
        if self.plan.use_demote_ext() {
            return self.emit_predicated(pred_w, |this| {
                this.builder
                    .insert_into_block(
                        InsertPoint::End,
                        Instruction::new(Op::DemoteToHelperInvocation, None, None, Vec::new()),
                    )
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
            });
        }
        let cond = pred_w.unwrap_or_else(|| self.types.const_bool(&mut self.builder, true));
        let kill_label = self.builder.id();
        let merge_label = self.builder.id();
        self.builder
            .selection_merge(merge_label, self.plan.guarded_selection_control)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch_conditional(cond, kill_label, merge_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.begin_labeled_block(kill_label)?;
        self.builder
            .kill()
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.begin_labeled_block(merge_label)?;
        Ok(())
    }
}
