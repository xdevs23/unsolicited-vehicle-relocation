// SPDX-License-Identifier: MIT

use uvr_registry_gen::CrateRole;

use super::graph::{ExpansionPolicy, WorkspaceGraph, find_forbidden_dependency_paths};
use super::violations::{NonDevDepKind, Violation};

fn is_forbidden_for_core_or_impl(role: CrateRole) -> bool {
    matches!(
        role,
        CrateRole::Implementation | CrateRole::Registry | CrateRole::Composition
    )
}

fn is_implementation_role(role: CrateRole) -> bool {
    role == CrateRole::Implementation
}

pub fn check_core_boundaries(graph: &WorkspaceGraph, violations: &mut Vec<Violation>) {
    for core_id in &graph.ordered_ids {
        let Some(core_member) = graph.members_by_id.get(core_id) else {
            continue;
        };
        let Some(core_meta) = core_member.uvr else {
            continue;
        };
        if core_meta.role != CrateRole::Core {
            continue;
        }

        for hit in find_forbidden_dependency_paths(
            graph,
            core_id,
            &core_member.name,
            is_forbidden_for_core_or_impl,
            ExpansionPolicy::AllNonForbidden,
        ) {
            violations.push(Violation::CoreDependsOnForbiddenRole {
                core_crate: core_member.name.clone(),
                forbidden_crate: hit.target_name,
                forbidden_role: hit.target_role,
                path: hit.path,
            });
        }
    }
}

pub fn check_implementation_boundaries(graph: &WorkspaceGraph, violations: &mut Vec<Violation>) {
    for impl_id in &graph.ordered_ids {
        let Some(impl_member) = graph.members_by_id.get(impl_id) else {
            continue;
        };
        let Some(impl_meta) = impl_member.uvr else {
            continue;
        };
        if impl_meta.role != CrateRole::Implementation {
            continue;
        }

        for hit in find_forbidden_dependency_paths(
            graph,
            impl_id,
            &impl_member.name,
            is_forbidden_for_core_or_impl,
            ExpansionPolicy::AllNonForbidden,
        ) {
            violations.push(Violation::ImplementationDependsOnForbiddenRole {
                implementation_crate: impl_member.name.clone(),
                dependency_crate: hit.target_name,
                dependency_role: hit.target_role,
                path: hit.path,
            });
        }

        let mut matching_registries = Vec::new();
        for reg_id in &graph.ordered_ids {
            let Some(reg_member) = graph.members_by_id.get(reg_id) else {
                continue;
            };
            let Some(reg_meta) = reg_member.uvr else {
                continue;
            };
            if reg_meta.role != CrateRole::Registry {
                continue;
            }
            let depends_directly = graph
                .direct_normal
                .get(reg_id)
                .is_some_and(|deps| deps.contains(impl_id));
            if !depends_directly {
                continue;
            }
            if reg_meta.layer == impl_meta.layer {
                matching_registries.push(reg_member.name.clone());
            } else {
                violations.push(Violation::ImplementationRegistryLayerMismatch {
                    implementation_crate: impl_member.name.clone(),
                    implementation_layer: impl_meta.layer,
                    registry_crate: reg_member.name.clone(),
                    registry_layer: reg_meta.layer,
                });
            }
        }

        if matching_registries.len() != 1 {
            violations.push(Violation::ImplementationRegistryCount {
                implementation_crate: impl_member.name.clone(),
                layer: impl_meta.layer,
                matching_registries,
            });
        }
    }
}

pub fn check_registry_boundaries(graph: &WorkspaceGraph, violations: &mut Vec<Violation>) {
    for reg_id in &graph.ordered_ids {
        let Some(reg_member) = graph.members_by_id.get(reg_id) else {
            continue;
        };
        let Some(reg_meta) = reg_member.uvr else {
            continue;
        };
        if reg_meta.role != CrateRole::Registry {
            continue;
        }
        let Some(deps) = graph.direct_non_dev.get(reg_id) else {
            continue;
        };

        for (dep_id, kinds) in deps {
            let Some(dep_member) = graph.members_by_id.get(dep_id) else {
                continue;
            };
            let Some(dep_meta) = dep_member.uvr else {
                continue;
            };
            for &kind in kinds {
                let allowed = match (dep_meta.role, kind) {
                    (
                        CrateRole::Core | CrateRole::TestSupport,
                        NonDevDepKind::Normal | NonDevDepKind::Build,
                    )
                    | (CrateRole::Implementation, NonDevDepKind::Normal)
                    | (CrateRole::Tool, NonDevDepKind::Build) => true,
                    (CrateRole::Implementation, NonDevDepKind::Build)
                    | (CrateRole::Tool, NonDevDepKind::Normal)
                    | (
                        CrateRole::Registry | CrateRole::Composition,
                        NonDevDepKind::Normal | NonDevDepKind::Build,
                    ) => false,
                };
                if !allowed {
                    violations.push(Violation::RegistryDependsOnForbiddenRole {
                        registry_crate: reg_member.name.clone(),
                        dependency_crate: dep_member.name.clone(),
                        dependency_role: dep_meta.role,
                        kind,
                    });
                }
            }
        }
    }
}

pub fn check_composition_and_test_support(graph: &WorkspaceGraph, violations: &mut Vec<Violation>) {
    for member_id in &graph.ordered_ids {
        let Some(member) = graph.members_by_id.get(member_id) else {
            continue;
        };
        if member
            .uvr
            .is_some_and(|meta| meta.role == CrateRole::Composition)
        {
            for hit in find_forbidden_dependency_paths(
                graph,
                member_id,
                &member.name,
                is_implementation_role,
                ExpansionPolicy::StopAtRegistry,
            ) {
                violations.push(Violation::CompositionDependsOnImplementation {
                    composition_crate: member.name.clone(),
                    implementation_crate: hit.target_name,
                    path: hit.path,
                });
            }
        }

        let Some(deps) = graph.direct_non_dev.get(member_id) else {
            continue;
        };
        for (dep_id, kinds) in deps {
            let Some(dep_member) = graph.members_by_id.get(dep_id) else {
                continue;
            };
            let Some(dep_meta) = dep_member.uvr else {
                continue;
            };
            if dep_meta.role == CrateRole::TestSupport {
                for &kind in kinds {
                    violations.push(Violation::TestSupportInNonDevDependency {
                        crate_name: member.name.clone(),
                        test_support_crate: dep_member.name.clone(),
                        kind,
                    });
                }
            }
        }
    }
}
