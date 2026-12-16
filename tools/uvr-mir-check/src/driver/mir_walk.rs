// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashSet};

use rustc_hir::def_id::DefId;
use rustc_middle::mir::interpret::{AllocId, ConstAllocation, GlobalAlloc, Scalar};
use rustc_middle::mir::{
    AggregateKind, Body, CastKind, Const, ConstValue, Operand, Rvalue, StatementKind,
    TerminatorKind,
};
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::{self, InstanceKind, ShimKind, Ty, TyCtxt, TypingEnv, elaborate};
use rustc_span::{ErrorGuaranteed, sym};
use uvr_mir_check::facts::{
    CallEdge, StaticCoercion, SymbolKey, TraitImplBinding, UnsizeCoercion, VirtualCall,
};

use super::symbols::{collect_supertraits, concrete_type_key, peel_unsize_target, symbol_key};

pub struct MirCollector<'tcx> {
    tcx: TyCtxt<'tcx>,
    pub call_edges: BTreeSet<CallEdge>,
    pub unsize_coercions: BTreeSet<UnsizeCoercion>,
    pub virtual_calls: BTreeSet<VirtualCall>,
    pub trait_bindings: BTreeSet<TraitImplBinding>,
    pub static_root_functions: BTreeSet<SymbolKey>,
    pub static_root_coercions: BTreeSet<StaticCoercion>,
    pub resolution_error: Option<ErrorGuaranteed>,
}

impl<'tcx> MirCollector<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>) -> Self {
        Self {
            tcx,
            call_edges: BTreeSet::new(),
            unsize_coercions: BTreeSet::new(),
            virtual_calls: BTreeSet::new(),
            trait_bindings: BTreeSet::new(),
            static_root_functions: BTreeSet::new(),
            static_root_coercions: BTreeSet::new(),
            resolution_error: None,
        }
    }

    fn record_unsize_for_caller(
        &mut self,
        caller: &SymbolKey,
        concrete_ty: Ty<'tcx>,
        principal_trait: DefId,
    ) {
        let Some(concrete_key) = concrete_type_key(self.tcx, concrete_ty) else {
            return;
        };
        for trait_did in collect_supertraits(self.tcx, principal_trait) {
            self.unsize_coercions.extend([UnsizeCoercion {
                caller: caller.clone(),
                concrete_type: concrete_key.clone(),
                trait_key: symbol_key(self.tcx, trait_did),
            }]);
        }
    }

    fn record_static_coercion(&mut self, concrete_ty: Ty<'tcx>, principal_trait: DefId) {
        let Some(concrete_key) = concrete_type_key(self.tcx, concrete_ty) else {
            return;
        };
        for trait_did in collect_supertraits(self.tcx, principal_trait) {
            self.static_root_coercions.extend([StaticCoercion {
                concrete_type: concrete_key.clone(),
                trait_key: symbol_key(self.tcx, trait_did),
            }]);
        }
    }

    fn record_blanket_conversion_binding(
        &mut self,
        caller: &SymbolKey,
        trait_did: DefId,
        trait_ref: ty::TraitRef<'tcx>,
    ) {
        let target_trait_sym = if self.tcx.is_diagnostic_item(sym::Into, trait_did) {
            sym::From
        } else if self.tcx.is_diagnostic_item(sym::TryInto, trait_did) {
            sym::TryFrom
        } else {
            return;
        };
        let Some(target_ty) = trait_ref.args.get(1).and_then(|arg| arg.as_type()) else {
            return;
        };
        let Some(target_key) = concrete_type_key(self.tcx, target_ty) else {
            return;
        };
        let Some(target_trait_did) = self.tcx.get_diagnostic_item(target_trait_sym) else {
            return;
        };
        self.trait_bindings.extend([TraitImplBinding {
            caller: caller.clone(),
            concrete_type: target_key,
            trait_key: symbol_key(self.tcx, target_trait_did),
        }]);
    }

    fn record_predicate_bindings(
        &mut self,
        caller: &SymbolKey,
        callee_def_id: DefId,
        generic_args: ty::GenericArgsRef<'tcx>,
    ) {
        if generic_args.is_empty() {
            return;
        }
        let instantiated = self
            .tcx
            .clauses_of(callee_def_id)
            .instantiate(self.tcx, generic_args);
        let clauses = instantiated
            .clauses
            .into_iter()
            .map(ty::Unnormalized::skip_normalization);
        for clause in elaborate::elaborate(self.tcx, clauses) {
            let ty::ClauseKind::Trait(trait_pred) = clause.kind().skip_binder() else {
                continue;
            };
            let trait_did = trait_pred.trait_ref.def_id;
            if let Some(concrete_key) = concrete_type_key(self.tcx, trait_pred.trait_ref.self_ty())
            {
                for super_did in collect_supertraits(self.tcx, trait_did) {
                    self.trait_bindings.extend([TraitImplBinding {
                        caller: caller.clone(),
                        concrete_type: concrete_key.clone(),
                        trait_key: symbol_key(self.tcx, super_did),
                    }]);
                }
            }
            self.record_blanket_conversion_binding(caller, trait_did, trait_pred.trait_ref);
        }
    }

    fn record_fn_def_call(
        &mut self,
        caller: &SymbolKey,
        typing_env: TypingEnv<'tcx>,
        callee_def_id: DefId,
        generic_args: ty::GenericArgsRef<'tcx>,
    ) {
        self.record_predicate_bindings(caller, callee_def_id, generic_args);
        if !callee_def_id.is_local() {
            let mut visited = HashSet::new();
            for arg_ty in generic_args.types() {
                self.record_drop_calls(caller, arg_ty, &mut visited);
            }
        }

        match ty::Instance::try_resolve(self.tcx, typing_env, callee_def_id, generic_args) {
            Ok(Some(instance)) => match instance.def {
                InstanceKind::Item(resolved_did) => {
                    self.call_edges.extend([CallEdge {
                        caller: caller.clone(),
                        callee: symbol_key(self.tcx, resolved_did),
                    }]);
                }
                InstanceKind::Virtual(method_did, _) => {
                    if let Some(trait_did) = self.tcx.trait_of_assoc(method_did) {
                        self.virtual_calls.extend([VirtualCall {
                            caller: caller.clone(),
                            trait_key: symbol_key(self.tcx, trait_did),
                            method_name: self.tcx.item_name(method_did).to_string(),
                        }]);
                    }
                }
                InstanceKind::Shim(shim) => match shim {
                    ShimKind::VTable(resolved_did)
                    | ShimKind::Reify(resolved_did, _)
                    | ShimKind::FnPtr(resolved_did, _)
                    | ShimKind::ThreadLocal(resolved_did)
                    | ShimKind::Clone(resolved_did, _) => {
                        self.call_edges.extend([CallEdge {
                            caller: caller.clone(),
                            callee: symbol_key(self.tcx, resolved_did),
                        }]);
                    }
                    ShimKind::ClosureOnce { closure, .. } => {
                        self.call_edges.extend([CallEdge {
                            caller: caller.clone(),
                            callee: symbol_key(self.tcx, closure),
                        }]);
                    }
                    ShimKind::DropGlue(did, dropped_ty) => {
                        self.call_edges.extend([CallEdge {
                            caller: caller.clone(),
                            callee: symbol_key(self.tcx, did),
                        }]);
                        if let Some(ty) = dropped_ty {
                            self.record_drop_calls(caller, ty, &mut HashSet::new());
                        }
                    }
                    ShimKind::ConstructCoroutineInClosure { .. }
                    | ShimKind::FutureDropPoll(..)
                    | ShimKind::FnPtrAddr(..)
                    | ShimKind::AsyncDropGlueCtor(..)
                    | ShimKind::AsyncDropGlue(..) => {}
                },
                InstanceKind::Intrinsic(_) | InstanceKind::LlvmIntrinsic(_) => {}
            },
            Ok(None) => {
                self.call_edges.extend([CallEdge {
                    caller: caller.clone(),
                    callee: symbol_key(self.tcx, callee_def_id),
                }]);
                if let Some(trait_did) = self.tcx.trait_of_assoc(callee_def_id) {
                    self.virtual_calls.extend([VirtualCall {
                        caller: caller.clone(),
                        trait_key: symbol_key(self.tcx, trait_did),
                        method_name: self.tcx.item_name(callee_def_id).to_string(),
                    }]);
                }
            }
            Err(guar) => {
                self.resolution_error = Some(guar);
            }
        }
    }

    fn record_drop_calls(
        &mut self,
        caller: &SymbolKey,
        ty: Ty<'tcx>,
        visited: &mut HashSet<Ty<'tcx>>,
    ) {
        if !visited.insert(ty) {
            return;
        }
        match ty.kind() {
            ty::Adt(adt_def, args) => {
                if let Some(dtor) = adt_def.destructor(self.tcx) {
                    self.call_edges.extend([CallEdge {
                        caller: caller.clone(),
                        callee: symbol_key(self.tcx, dtor.did),
                    }]);
                }
                for arg_ty in args.types() {
                    self.record_drop_calls(caller, arg_ty, visited);
                }
                for variant in adt_def.variants() {
                    for field in &variant.fields {
                        let field_ty = field.ty(self.tcx, args).skip_normalization();
                        self.record_drop_calls(caller, field_ty, visited);
                    }
                }
            }
            ty::Tuple(elems) => {
                for elem in *elems {
                    self.record_drop_calls(caller, elem, visited);
                }
            }
            ty::Array(elem, _) | ty::Slice(elem) => {
                self.record_drop_calls(caller, *elem, visited);
            }
            _ => {}
        }
    }

    fn inspect_alloc_id(
        &mut self,
        caller: Option<&SymbolKey>,
        alloc_id: AllocId,
        visited: &mut BTreeSet<AllocId>,
    ) {
        if !visited.insert(alloc_id) {
            return;
        }
        match self.tcx.global_alloc(alloc_id) {
            GlobalAlloc::Function { instance } => {
                let fn_key = symbol_key(self.tcx, instance.def_id());
                if let Some(caller_key) = caller {
                    self.call_edges.extend([CallEdge {
                        caller: caller_key.clone(),
                        callee: fn_key,
                    }]);
                } else {
                    self.static_root_functions.extend([fn_key]);
                }
            }
            GlobalAlloc::VTable(concrete_ty, dyn_pred) => {
                if let Some(principal) = dyn_pred.principal_def_id() {
                    if let Some(caller_key) = caller {
                        self.record_unsize_for_caller(caller_key, concrete_ty, principal);
                    } else {
                        self.record_static_coercion(concrete_ty, principal);
                    }
                }
            }
            GlobalAlloc::Memory(alloc) => {
                self.inspect_const_allocation(caller, alloc, visited);
            }
            GlobalAlloc::Static(static_did) => {
                if let Ok(alloc) = self.tcx.eval_static_initializer(static_did) {
                    self.inspect_const_allocation(caller, alloc, visited);
                }
            }
            GlobalAlloc::TypeId { .. } => {}
        }
    }

    pub fn inspect_const_allocation(
        &mut self,
        caller: Option<&SymbolKey>,
        alloc: ConstAllocation<'tcx>,
        visited: &mut BTreeSet<AllocId>,
    ) {
        for provenance in alloc.inner().provenance().ptrs().values() {
            self.inspect_alloc_id(caller, provenance.alloc_id(), visited);
        }
    }

    fn inspect_operand(
        &mut self,
        caller: &SymbolKey,
        typing_env: TypingEnv<'tcx>,
        operand: &Operand<'tcx>,
    ) {
        let Operand::Constant(const_op) = operand else {
            return;
        };
        match *const_op.const_.ty().kind() {
            ty::FnDef(def_id, args) => {
                self.record_fn_def_call(caller, typing_env, def_id, args.skip_binder());
            }
            ty::Closure(def_id, _) | ty::Coroutine(def_id, _) => {
                self.call_edges.extend([CallEdge {
                    caller: caller.clone(),
                    callee: symbol_key(self.tcx, def_id),
                }]);
            }
            _ => {}
        }
        match const_op.const_ {
            Const::Val(val, _) => {
                let mut visited = BTreeSet::new();
                match val {
                    ConstValue::Scalar(Scalar::Ptr(ptr, _)) => {
                        self.inspect_alloc_id(
                            Some(caller),
                            ptr.provenance.alloc_id(),
                            &mut visited,
                        );
                    }
                    ConstValue::Indirect { alloc_id, .. } | ConstValue::Slice { alloc_id, .. } => {
                        self.inspect_alloc_id(Some(caller), alloc_id, &mut visited);
                    }
                    ConstValue::ZeroSized | ConstValue::Scalar(Scalar::Int(_)) => {}
                }
            }
            Const::Unevaluated(uneval, _) => {
                self.call_edges.extend([CallEdge {
                    caller: caller.clone(),
                    callee: symbol_key(self.tcx, uneval.def),
                }]);
            }
            Const::Ty(..) => {}
        }
    }

    pub fn visit_body(&mut self, owner_def_id: DefId, body: &Body<'tcx>) {
        let caller = symbol_key(self.tcx, owner_def_id);
        let typing_env = TypingEnv::post_analysis(self.tcx, owner_def_id);

        for bb_data in body.basic_blocks.iter() {
            for stmt in &bb_data.statements {
                if let StatementKind::Assign(assign) = &stmt.kind {
                    self.visit_rvalue(&caller, typing_env, body, &assign.1);
                }
            }
            if let Some(terminator) = &bb_data.terminator {
                match &terminator.kind {
                    TerminatorKind::Call { func, args, .. }
                    | TerminatorKind::TailCall { func, args, .. } => {
                        let func_ty = func.ty(body, self.tcx);
                        if let ty::FnDef(callee_did, generic_args) = *func_ty.kind() {
                            self.record_fn_def_call(
                                &caller,
                                typing_env,
                                callee_did,
                                generic_args.skip_binder(),
                            );
                        }
                        self.inspect_operand(&caller, typing_env, func);
                        for arg in args {
                            self.inspect_operand(&caller, typing_env, &arg.node);
                        }
                    }
                    TerminatorKind::Drop { place, .. } => {
                        let dropped_ty = place.ty(body, self.tcx).ty;
                        self.record_drop_calls(&caller, dropped_ty, &mut HashSet::new());
                    }
                    TerminatorKind::SwitchInt { discr, .. } => {
                        self.inspect_operand(&caller, typing_env, discr);
                    }
                    TerminatorKind::Assert { cond, .. } => {
                        self.inspect_operand(&caller, typing_env, cond);
                    }
                    TerminatorKind::Goto { .. }
                    | TerminatorKind::UnwindResume
                    | TerminatorKind::UnwindTerminate(_)
                    | TerminatorKind::Return
                    | TerminatorKind::Unreachable
                    | TerminatorKind::Yield { .. }
                    | TerminatorKind::CoroutineDrop
                    | TerminatorKind::FalseEdge { .. }
                    | TerminatorKind::FalseUnwind { .. }
                    | TerminatorKind::InlineAsm { .. } => {}
                }
            }
        }
    }

    fn visit_rvalue(
        &mut self,
        caller: &SymbolKey,
        typing_env: TypingEnv<'tcx>,
        body: &Body<'tcx>,
        rvalue: &Rvalue<'tcx>,
    ) {
        match rvalue {
            Rvalue::Use(op, _) | Rvalue::Repeat(op, _) | Rvalue::UnaryOp(_, op) => {
                self.inspect_operand(caller, typing_env, op);
            }
            Rvalue::BinaryOp(_, pair) => {
                self.inspect_operand(caller, typing_env, &pair.0);
                self.inspect_operand(caller, typing_env, &pair.1);
            }
            Rvalue::Cast(cast_kind, op, dst_ty) => {
                self.inspect_operand(caller, typing_env, op);
                let src_ty = op.ty(body, self.tcx);
                match cast_kind {
                    CastKind::PointerCoercion(
                        PointerCoercion::ReifyFnPointer(_) | PointerCoercion::ClosureFnPointer(_),
                        _,
                    ) => match *src_ty.kind() {
                        ty::FnDef(def_id, args) => {
                            self.record_fn_def_call(caller, typing_env, def_id, args.skip_binder());
                        }
                        ty::Closure(def_id, _) => {
                            self.call_edges.extend([CallEdge {
                                caller: caller.clone(),
                                callee: symbol_key(self.tcx, def_id),
                            }]);
                        }
                        _ => {}
                    },
                    CastKind::PointerCoercion(PointerCoercion::Unsize, _) => {
                        if let Some((concrete_ty, trait_did)) = peel_unsize_target(src_ty, *dst_ty)
                        {
                            self.record_unsize_for_caller(caller, concrete_ty, trait_did);
                        }
                    }
                    _ => {}
                }
            }
            Rvalue::Aggregate(agg_kind, ops) => {
                if let AggregateKind::Closure(def_id, _) | AggregateKind::Coroutine(def_id, _) =
                    agg_kind.as_ref()
                {
                    self.call_edges.extend([CallEdge {
                        caller: caller.clone(),
                        callee: symbol_key(self.tcx, *def_id),
                    }]);
                }
                for op in ops {
                    self.inspect_operand(caller, typing_env, op);
                }
            }
            Rvalue::Ref(..)
            | Rvalue::RawPtr(..)
            | Rvalue::Reborrow(..)
            | Rvalue::ThreadLocalRef(_)
            | Rvalue::Discriminant(_)
            | Rvalue::CopyForDeref(_)
            | Rvalue::WrapUnsafeBinder(..) => {}
        }
    }
}
