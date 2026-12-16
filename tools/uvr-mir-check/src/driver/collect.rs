// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::ty::TyCtxt;
use uvr_mir_check::facts::{ExportRoot, FunctionFact, FunctionKind};

use super::mir_walk::MirCollector;
use super::symbols::{
    format_span, has_test_marker_attr, is_def_automatically_derived,
    is_function_effectively_public, symbol_key,
};

fn collect_const_or_static<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    def_kind: DefKind,
    is_test: bool,
    collector: &mut MirCollector<'tcx>,
) {
    if matches!(def_kind, DefKind::AssocConst { .. })
        && tcx.trait_of_assoc(def_id).is_some()
        && !tcx.defaultness(def_id).has_value()
    {
        return;
    }
    if tcx.is_mir_available(def_id) {
        let body = tcx.mir_for_ctfe(def_id);
        collector.visit_body(def_id, body);
        for promoted in tcx.promoted_mir(def_id) {
            collector.visit_body(def_id, promoted);
        }
    }
    let is_test_marker = is_test && has_test_marker_attr(tcx, def_id);
    if is_test_marker {
        collector
            .static_root_functions
            .extend([symbol_key(tcx, def_id)]);
    }
    if matches!(def_kind, DefKind::Static { .. }) {
        let flags = tcx.codegen_fn_attrs(def_id).flags;
        let is_used_or_exported = flags
            .intersects(CodegenFnAttrFlags::USED_COMPILER | CodegenFnAttrFlags::USED_LINKER)
            || flags.contains(CodegenFnAttrFlags::NO_MANGLE)
            || tcx.codegen_fn_attrs(def_id).symbol_name.is_some();
        if ((is_used_or_exported && !is_test) || is_test_marker)
            && let Ok(alloc) = tcx.eval_static_initializer(def_id)
        {
            let mut visited = BTreeSet::new();
            collector.inspect_const_allocation(None, alloc, &mut visited);
        }
        if is_used_or_exported && !is_test {
            collector
                .static_root_functions
                .extend([symbol_key(tcx, def_id)]);
        }
    }
}

pub fn collect_bodies_and_functions<'tcx>(
    tcx: TyCtxt<'tcx>,
    is_test: bool,
    collector: &mut MirCollector<'tcx>,
) -> Vec<FunctionFact> {
    let entry_def_id = tcx.entry_fn(()).map(|(def_id, _)| def_id);
    let mut functions = Vec::new();

    for local_def_id in tcx.hir_body_owners() {
        let def_id = local_def_id.to_def_id();
        let def_kind = tcx.def_kind(def_id);

        if matches!(
            def_kind,
            DefKind::Static { .. } | DefKind::Const { .. } | DefKind::AssocConst { .. }
        ) {
            collect_const_or_static(tcx, def_id, def_kind, is_test, collector);
            continue;
        }

        if !matches!(def_kind, DefKind::Fn | DefKind::AssocFn | DefKind::Closure) {
            continue;
        }
        if is_def_automatically_derived(tcx, def_id) {
            continue;
        }
        if matches!(def_kind, DefKind::AssocFn)
            && tcx.trait_of_assoc(def_id).is_some()
            && !tcx.defaultness(def_id).has_value()
        {
            continue;
        }

        if tcx.is_mir_available(def_id) {
            let body = tcx.optimized_mir(def_id);
            collector.visit_body(def_id, body);
            for promoted in tcx.promoted_mir(def_id) {
                collector.visit_body(def_id, promoted);
            }
        }

        let def_span = tcx.def_span(def_id);
        if def_span.in_external_macro(tcx.sess.source_map()) {
            continue;
        }

        let is_closure = matches!(def_kind, DefKind::Closure);
        let is_entry = entry_def_id == Some(def_id);
        let codegen_attrs = tcx.codegen_fn_attrs(def_id);
        let is_ffi_export = !is_closure
            && (codegen_attrs.flags.contains(CodegenFnAttrFlags::NO_MANGLE)
                || codegen_attrs.symbol_name.is_some());

        let root = if is_test {
            if is_entry || has_test_marker_attr(tcx, def_id) {
                Some(ExportRoot::Test)
            } else {
                None
            }
        } else if is_entry || is_ffi_export {
            Some(ExportRoot::Exported)
        } else {
            None
        };
        let kind = if is_closure {
            FunctionKind::Closure
        } else if is_function_effectively_public(tcx, local_def_id) {
            FunctionKind::PublicFn
        } else {
            FunctionKind::PrivateFn
        };
        let span = format_span(tcx, def_span);

        functions.push(FunctionFact {
            key: symbol_key(tcx, def_id),
            kind,
            root,
            span,
        });
    }

    functions
}
