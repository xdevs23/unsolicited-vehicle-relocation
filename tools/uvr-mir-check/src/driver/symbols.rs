// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, HashSet};

use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_session::config::CrateType;
use rustc_span::{Span, sym};
use uvr_mir_check::facts::{CrateKind, SymbolKey, TraitImplFact, TraitImplMethod};

pub fn symbol_key(tcx: TyCtxt<'_>, def_id: DefId) -> SymbolKey {
    SymbolKey {
        crate_name: tcx.crate_name(def_id.krate).to_string(),
        def_path: tcx.def_path(def_id).to_string_no_crate_verbose(),
    }
}

pub fn format_span(tcx: TyCtxt<'_>, span: Span) -> String {
    let loc = tcx.sess.source_map().lookup_char_pos(span.lo());
    let file = loc.file.name.prefer_remapped_unconditionally().to_string();
    format!("{file}:{}", loc.line)
}

pub fn map_crate_type(crate_type: CrateType) -> CrateKind {
    match crate_type {
        CrateType::Executable => CrateKind::Bin,
        CrateType::Cdylib => CrateKind::Cdylib,
        CrateType::ProcMacro => CrateKind::ProcMacro,
        CrateType::Rlib | CrateType::Dylib | CrateType::StaticLib => CrateKind::Lib,
        CrateType::Sdylib => CrateKind::Other,
    }
}

pub fn is_def_automatically_derived(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    if tcx.is_automatically_derived(def_id) {
        return true;
    }
    if let Some(parent) = tcx.opt_parent(def_id) {
        return tcx.is_automatically_derived(parent);
    }
    false
}

fn is_test_desc_const(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    let ty = tcx
        .type_of(def_id)
        .instantiate_identity()
        .skip_normalization();
    match ty.peel_refs().kind() {
        ty::Adt(adt_def, _) => {
            tcx.crate_name(adt_def.did().krate).as_str() == "test"
                && tcx.item_name(adt_def.did()).as_str() == "TestDescAndFn"
        }
        _ => false,
    }
}

pub fn has_test_marker_attr(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    tcx.get_attrs_by_path(def_id, &[sym::rustc_test_marker])
        .next()
        .is_some()
        || is_test_desc_const(tcx, def_id)
}

fn is_type_effectively_public(tcx: TyCtxt<'_>, ty: Ty<'_>) -> bool {
    match ty.peel_refs().kind() {
        ty::Adt(adt_def, args) => {
            let adt_pub = match adt_def.did().as_local() {
                Some(local) => tcx.effective_visibilities(()).is_reachable(local),
                None => true,
            };
            adt_pub
                && args
                    .types()
                    .all(|arg_ty| is_type_effectively_public(tcx, arg_ty))
        }
        ty::Tuple(elems) => elems
            .iter()
            .all(|elem| is_type_effectively_public(tcx, elem)),
        ty::Slice(elem) | ty::Array(elem, _) | ty::RawPtr(elem, _) => {
            is_type_effectively_public(tcx, *elem)
        }
        ty::Closure(def_id, _) | ty::Coroutine(def_id, _) => match def_id.as_local() {
            Some(local) => tcx.effective_visibilities(()).is_reachable(local),
            None => true,
        },
        _ => true,
    }
}

pub fn is_function_effectively_public(tcx: TyCtxt<'_>, local_def_id: LocalDefId) -> bool {
    let def_id = local_def_id.to_def_id();
    if let Some(impl_def_id) = tcx.impl_of_assoc(def_id) {
        if let Some(trait_ref) = tcx.impl_opt_trait_ref(impl_def_id) {
            let trait_ref = trait_ref.skip_binder();
            let trait_pub = match trait_ref.def_id.as_local() {
                Some(local) => tcx.effective_visibilities(()).is_reachable(local),
                None => true,
            };
            return trait_pub && is_type_effectively_public(tcx, trait_ref.self_ty());
        }
        let self_ty = tcx
            .type_of(impl_def_id)
            .instantiate_identity()
            .skip_normalization();
        return tcx.effective_visibilities(()).is_reachable(local_def_id)
            && is_type_effectively_public(tcx, self_ty);
    }
    tcx.effective_visibilities(()).is_reachable(local_def_id)
}

pub fn concrete_type_key<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<SymbolKey> {
    match ty.peel_refs().kind() {
        ty::Adt(adt_def, _) => Some(symbol_key(tcx, adt_def.did())),
        ty::Closure(def_id, _) | ty::Coroutine(def_id, _) => Some(symbol_key(tcx, *def_id)),
        ty::RawPtr(inner, _) => concrete_type_key(tcx, *inner),
        _ => None,
    }
}

pub fn collect_supertraits(tcx: TyCtxt<'_>, trait_def_id: DefId) -> Vec<DefId> {
    let mut traits = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![trait_def_id];

    while let Some(current) = stack.pop() {
        if !visited.insert(current) {
            continue;
        }
        traits.push(current);
        for (clause, _) in tcx.explicit_super_clauses_of(current).skip_binder() {
            if let ty::ClauseKind::Trait(pred) = clause.kind().skip_binder() {
                stack.push(pred.trait_ref.def_id);
            }
        }
    }
    traits
}

pub fn peel_unsize_target<'tcx>(src_ty: Ty<'tcx>, dst_ty: Ty<'tcx>) -> Option<(Ty<'tcx>, DefId)> {
    match (src_ty.kind(), dst_ty.kind()) {
        (_, ty::Dynamic(preds, _)) => preds
            .principal_def_id()
            .map(|trait_did| (src_ty, trait_did)),
        (ty::Ref(_, s, _), ty::Ref(_, d, _)) | (ty::RawPtr(s, _), ty::RawPtr(d, _)) => {
            peel_unsize_target(*s, *d)
        }
        (ty::Adt(s_adt, s_args), ty::Adt(d_adt, d_args)) if s_adt.did() == d_adt.did() => {
            for (s_arg, d_arg) in s_args.iter().zip(d_args.iter()) {
                if let (Some(s_ty), Some(d_ty)) = (s_arg.as_type(), d_arg.as_type())
                    && s_ty != d_ty
                {
                    return peel_unsize_target(s_ty, d_ty);
                }
            }
            None
        }
        _ => None,
    }
}

pub fn collect_trait_impls(tcx: TyCtxt<'_>) -> Vec<TraitImplFact> {
    let mut trait_impl_map: BTreeMap<(SymbolKey, SymbolKey), BTreeSet<TraitImplMethod>> =
        BTreeMap::new();

    for local_def_id in tcx.hir_crate_items(()).free_items() {
        let def_id = local_def_id.owner_id.to_def_id();
        if tcx.def_kind(def_id) != (DefKind::Impl { of_trait: true }) {
            continue;
        }
        if tcx.is_automatically_derived(def_id) {
            continue;
        }
        let Some(trait_ref) = tcx.impl_opt_trait_ref(def_id) else {
            continue;
        };
        let trait_ref = trait_ref.skip_binder();
        let Some(concrete_key) = concrete_type_key(tcx, trait_ref.self_ty()) else {
            continue;
        };
        let trait_key = symbol_key(tcx, trait_ref.def_id);
        let entry = trait_impl_map.entry((concrete_key, trait_key)).or_default();

        let mut overridden = BTreeSet::new();
        for assoc_item in tcx.associated_items(def_id).in_definition_order() {
            if assoc_item.is_fn() {
                let method_name = assoc_item.name().to_string();
                overridden.extend([method_name.clone()]);
                entry.extend([TraitImplMethod {
                    method_name,
                    function: symbol_key(tcx, assoc_item.def_id),
                }]);
            }
        }
        for trait_item in tcx.associated_items(trait_ref.def_id).in_definition_order() {
            if trait_item.is_fn() && tcx.defaultness(trait_item.def_id).has_value() {
                let method_name = trait_item.name().to_string();
                if !overridden.contains(&method_name) {
                    entry.extend([TraitImplMethod {
                        method_name,
                        function: symbol_key(tcx, trait_item.def_id),
                    }]);
                }
            }
        }
    }

    trait_impl_map
        .into_iter()
        .map(|((concrete_type, trait_key), methods)| TraitImplFact {
            concrete_type,
            trait_key,
            methods: methods.into_iter().collect(),
        })
        .collect()
}
