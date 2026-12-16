// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use crate::error::MirCheckError;
use crate::facts::{
    CfgTestViolation, CrateFacts, CrateKind, ExpectedTarget, ExportRoot, FunctionKind, SymbolKey,
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirViolation {
    TestOnlyFunction {
        package_name: String,
        function: SymbolKey,
        span: String,
    },
    InvalidCfgTestPlacement(CfgTestViolation),
}

impl fmt::Display for MirViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TestOnlyFunction {
                package_name,
                function,
                span,
            } => write!(
                f,
                "test-only production function `{function}` in package `{package_name}` ({span}) is reachable from tests but not from production roots"
            ),
            Self::InvalidCfgTestPlacement(cfg) => match &cfg.item_name {
                Some(name) => write!(
                    f,
                    "invalid cfg(test) placement on {} `{name}` at {}:{}",
                    cfg.item_kind, cfg.file, cfg.line
                ),
                None => write!(
                    f,
                    "invalid cfg(test) placement on {} at {}:{}",
                    cfg.item_kind, cfg.file, cfg.line
                ),
            },
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ReachabilityVerdict {
    Pass,
    Violations(Vec<MirViolation>),
}

struct RtaGraph {
    calls: BTreeMap<SymbolKey, BTreeSet<SymbolKey>>,
    coercions: BTreeMap<SymbolKey, BTreeSet<(SymbolKey, SymbolKey)>>,
    virtual_calls: BTreeMap<SymbolKey, BTreeSet<(SymbolKey, String)>>,
    trait_bindings: BTreeMap<SymbolKey, BTreeSet<(SymbolKey, SymbolKey)>>,
    trait_impls: BTreeMap<(SymbolKey, SymbolKey), BTreeMap<String, BTreeSet<SymbolKey>>>,
}

impl RtaGraph {
    fn from_facts<'a>(facts: impl IntoIterator<Item = &'a CrateFacts>) -> Self {
        let mut calls: BTreeMap<SymbolKey, BTreeSet<SymbolKey>> = BTreeMap::new();
        let mut coercions: BTreeMap<SymbolKey, BTreeSet<(SymbolKey, SymbolKey)>> = BTreeMap::new();
        let mut virtual_calls: BTreeMap<SymbolKey, BTreeSet<(SymbolKey, String)>> = BTreeMap::new();
        let mut trait_bindings: BTreeMap<SymbolKey, BTreeSet<(SymbolKey, SymbolKey)>> =
            BTreeMap::new();
        let mut trait_impls: BTreeMap<
            (SymbolKey, SymbolKey),
            BTreeMap<String, BTreeSet<SymbolKey>>,
        > = BTreeMap::new();

        for crate_facts in facts {
            for edge in &crate_facts.call_edges {
                calls
                    .entry(edge.caller.clone())
                    .or_default()
                    .extend([edge.callee.clone()]);
            }
            for coercion in &crate_facts.unsize_coercions {
                coercions
                    .entry(coercion.caller.clone())
                    .or_default()
                    .extend([(coercion.concrete_type.clone(), coercion.trait_key.clone())]);
            }
            for vcall in &crate_facts.virtual_calls {
                virtual_calls
                    .entry(vcall.caller.clone())
                    .or_default()
                    .extend([(vcall.trait_key.clone(), vcall.method_name.clone())]);
            }
            for binding in &crate_facts.trait_bindings {
                trait_bindings
                    .entry(binding.caller.clone())
                    .or_default()
                    .extend([(binding.concrete_type.clone(), binding.trait_key.clone())]);
            }
            for impl_fact in &crate_facts.trait_impls {
                let method_map = trait_impls
                    .entry((impl_fact.concrete_type.clone(), impl_fact.trait_key.clone()))
                    .or_default();
                for method in &impl_fact.methods {
                    method_map
                        .entry(method.method_name.clone())
                        .or_default()
                        .extend([method.function.clone()]);
                }
            }
        }

        Self {
            calls,
            coercions,
            virtual_calls,
            trait_bindings,
            trait_impls,
        }
    }

    fn compute_reachable(
        &self,
        initial_roots: BTreeSet<SymbolKey>,
        initial_coercions: BTreeSet<(SymbolKey, SymbolKey)>,
    ) -> BTreeSet<SymbolKey> {
        let mut reachable = BTreeSet::new();
        let mut queue = VecDeque::new();
        let mut coerced_types_by_trait: BTreeMap<SymbolKey, BTreeSet<SymbolKey>> = BTreeMap::new();
        let mut called_virtual_methods: BTreeMap<SymbolKey, BTreeSet<String>> = BTreeMap::new();

        for root in initial_roots {
            if reachable.insert(root.clone()) {
                queue.push_back(root);
            }
        }
        for (concrete_type, trait_key) in initial_coercions {
            coerced_types_by_trait
                .entry(trait_key)
                .or_default()
                .extend([concrete_type]);
        }

        loop {
            while let Some(current) = queue.pop_front() {
                if let Some(callees) = self.calls.get(&current) {
                    for callee in callees {
                        if reachable.insert(callee.clone()) {
                            queue.push_back(callee.clone());
                        }
                    }
                }
                if let Some(bindings) = self.trait_bindings.get(&current) {
                    for (concrete_type, trait_key) in bindings {
                        if let Some(methods) = self
                            .trait_impls
                            .get(&(concrete_type.clone(), trait_key.clone()))
                        {
                            for fns in methods.values() {
                                for fn_key in fns {
                                    if reachable.insert(fn_key.clone()) {
                                        queue.push_back(fn_key.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(new_coercions) = self.coercions.get(&current) {
                    for (concrete_type, trait_key) in new_coercions {
                        coerced_types_by_trait
                            .entry(trait_key.clone())
                            .or_default()
                            .extend([concrete_type.clone()]);
                    }
                }
                if let Some(new_vcalls) = self.virtual_calls.get(&current) {
                    for (trait_key, method_name) in new_vcalls {
                        called_virtual_methods
                            .entry(trait_key.clone())
                            .or_default()
                            .extend([method_name.clone()]);
                    }
                }
            }

            let mut discovered_virtual = false;
            for (trait_key, methods) in &called_virtual_methods {
                let Some(concrete_types) = coerced_types_by_trait.get(trait_key) else {
                    continue;
                };
                for concrete_type in concrete_types {
                    let Some(impl_methods) = self
                        .trait_impls
                        .get(&(concrete_type.clone(), trait_key.clone()))
                    else {
                        continue;
                    };
                    for method_name in methods {
                        let Some(fns) = impl_methods.get(method_name) else {
                            continue;
                        };
                        for fn_key in fns {
                            if reachable.insert(fn_key.clone()) {
                                queue.push_back(fn_key.clone());
                                discovered_virtual = true;
                            }
                        }
                    }
                }
            }

            if !discovered_virtual {
                break;
            }
        }

        reachable
    }
}

fn is_composition_crate(facts: &CrateFacts) -> bool {
    facts
        .crate_types
        .iter()
        .any(|kind| matches!(kind, CrateKind::Bin | CrateKind::Cdylib))
}

fn find_composition_closed_crates(prod_facts: &[&CrateFacts]) -> BTreeSet<String> {
    let mut workspace_crates = BTreeSet::new();
    let mut linked_into_composition = BTreeSet::new();

    for facts in prod_facts {
        if !facts.is_build_script {
            workspace_crates.extend([facts.crate_name.clone()]);
        }
        if is_composition_crate(facts) {
            if !facts.is_build_script {
                linked_into_composition.extend([facts.crate_name.clone()]);
            }
            for linked in &facts.linked_crates {
                linked_into_composition.extend([linked.clone()]);
            }
        }
    }

    let standalone_libraries: BTreeSet<String> = workspace_crates
        .difference(&linked_into_composition)
        .cloned()
        .collect();

    let mut used_by_standalone_library = standalone_libraries.clone();
    for facts in prod_facts {
        if !facts.is_build_script && standalone_libraries.contains(&facts.crate_name) {
            for linked in &facts.linked_crates {
                if workspace_crates.contains(linked) {
                    used_by_standalone_library.extend([linked.clone()]);
                }
            }
        }
    }

    linked_into_composition
        .into_iter()
        .filter(|crate_name| {
            workspace_crates.contains(crate_name)
                && !used_by_standalone_library.contains(crate_name)
        })
        .collect()
}

pub fn verify_fact_coverage(
    expected_targets: &BTreeSet<ExpectedTarget>,
    all_facts: &[CrateFacts],
) -> Result<(), MirCheckError> {
    let observed: BTreeSet<ExpectedTarget> = all_facts
        .iter()
        .map(|facts| ExpectedTarget {
            package_name: facts.package_name.clone(),
            crate_name: facts.crate_name.clone(),
            is_test: facts.is_test,
        })
        .collect();
    let missing: Vec<ExpectedTarget> = expected_targets.difference(&observed).cloned().collect();
    if !missing.is_empty() {
        return Err(MirCheckError::MissingCrateFacts { missing });
    }
    Ok(())
}

pub fn analyze_reachability(
    all_facts: &[CrateFacts],
) -> Result<ReachabilityVerdict, MirCheckError> {
    let prod_facts: Vec<&CrateFacts> = all_facts.iter().filter(|f| !f.is_test).collect();
    let test_facts: Vec<&CrateFacts> = all_facts.iter().filter(|f| f.is_test).collect();

    if prod_facts.is_empty() {
        return Err(MirCheckError::NoFactsCollected);
    }

    let mut violations: BTreeSet<MirViolation> = BTreeSet::new();
    for facts in all_facts {
        for cfg_violation in &facts.cfg_test_violations {
            violations.extend([MirViolation::InvalidCfgTestPlacement(cfg_violation.clone())]);
        }
    }

    let composition_closed = find_composition_closed_crates(&prod_facts);

    let mut prod_roots = BTreeSet::new();
    let mut prod_static_coercions = BTreeSet::new();
    for facts in &prod_facts {
        let is_closed = facts.is_build_script || composition_closed.contains(&facts.crate_name);
        for func in &facts.functions {
            if func.root == Some(ExportRoot::Exported)
                || (!is_closed && func.kind == FunctionKind::PublicFn)
            {
                prod_roots.extend([func.key.clone()]);
            }
        }
        for root_fn in &facts.static_root_functions {
            prod_roots.extend([root_fn.clone()]);
        }
        for coercion in &facts.static_root_coercions {
            prod_static_coercions
                .extend([(coercion.concrete_type.clone(), coercion.trait_key.clone())]);
        }
    }

    let prod_graph = RtaGraph::from_facts(prod_facts.iter().copied());
    let prod_reachable = prod_graph.compute_reachable(prod_roots, prod_static_coercions);

    let mut test_roots = BTreeSet::new();
    let mut test_static_coercions = BTreeSet::new();
    for facts in &test_facts {
        for func in &facts.functions {
            if func.root == Some(ExportRoot::Test) {
                test_roots.extend([func.key.clone()]);
            }
        }
        for root_fn in &facts.static_root_functions {
            test_roots.extend([root_fn.clone()]);
        }
        for coercion in &facts.static_root_coercions {
            test_static_coercions
                .extend([(coercion.concrete_type.clone(), coercion.trait_key.clone())]);
        }
    }

    let combined_graph = RtaGraph::from_facts(all_facts.iter());
    let test_reachable = combined_graph.compute_reachable(test_roots, test_static_coercions);

    for facts in &prod_facts {
        if facts.is_build_script {
            continue;
        }
        for func in &facts.functions {
            if func.kind == FunctionKind::Closure {
                continue;
            }
            if !prod_reachable.contains(&func.key) && test_reachable.contains(&func.key) {
                violations.extend([MirViolation::TestOnlyFunction {
                    package_name: facts.package_name.clone(),
                    function: func.key.clone(),
                    span: func.span.clone(),
                }]);
            }
        }
    }

    if violations.is_empty() {
        Ok(ReachabilityVerdict::Pass)
    } else {
        Ok(ReachabilityVerdict::Violations(
            violations.into_iter().collect(),
        ))
    }
}
