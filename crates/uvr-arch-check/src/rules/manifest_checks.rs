// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use cargo_metadata::Package;
use serde::Deserialize;
use uvr_registry_gen::UvrMetadata;

use crate::error::ArchCheckError;
use crate::manifest::{
    InheritableField, MemberDependencySpec, MemberManifest, WorkspaceDependencySpec,
    WorkspaceSection, is_exact_version_req, read_toml,
};

use super::graph::MemberInfo;
use super::violations::{
    DependencySection, InheritedField, UvrMetadataViolation, VersionPinViolation, Violation,
};

fn is_exact_git_rev(rev: &str) -> bool {
    rev.len() == 40
        && rev
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

pub fn validate_dependency_pin(spec: &WorkspaceDependencySpec) -> Option<VersionPinViolation> {
    match spec {
        WorkspaceDependencySpec::Simple(requirement) => {
            if is_exact_version_req(requirement) {
                None
            } else {
                Some(VersionPinViolation::NonExactVersion {
                    requirement: requirement.clone(),
                })
            }
        }
        WorkspaceDependencySpec::Detailed(detail) => {
            if detail.git.is_some() {
                let pinned_rev = detail.rev.as_deref().is_some_and(is_exact_git_rev)
                    && detail.branch.is_none()
                    && detail.tag.is_none();
                if pinned_rev {
                    None
                } else {
                    Some(VersionPinViolation::GitDependency)
                }
            } else if let Some(requirement) = &detail.version {
                if is_exact_version_req(requirement) {
                    None
                } else {
                    Some(VersionPinViolation::NonExactVersion {
                        requirement: requirement.clone(),
                    })
                }
            } else if detail.path.is_none() {
                Some(VersionPinViolation::MissingVersion)
            } else {
                None
            }
        }
    }
}

pub fn check_workspace_dependencies(workspace: &WorkspaceSection, violations: &mut Vec<Violation>) {
    for (dependency, spec) in &workspace.dependencies {
        if let Some(reason) = validate_dependency_pin(spec) {
            violations.push(Violation::NonExactWorkspaceDependency {
                dependency: dependency.clone(),
                reason,
            });
        }
    }
}

fn is_field_workspace_inherited(field: Option<&InheritableField>) -> bool {
    field.is_some_and(InheritableField::is_workspace_inherited)
}

fn check_member_dep_table(
    crate_name: &str,
    section: &DependencySection,
    deps: &BTreeMap<String, MemberDependencySpec>,
    violations: &mut Vec<Violation>,
) {
    for (dependency, spec) in deps {
        if !spec.is_workspace_inherited() {
            violations.push(Violation::NonWorkspaceMemberDependency {
                crate_name: crate_name.to_owned(),
                dependency: dependency.clone(),
                section: section.clone(),
            });
        }
    }
}

fn check_member_dependencies(
    crate_name: &str,
    manifest: &MemberManifest,
    violations: &mut Vec<Violation>,
) {
    check_member_dep_table(
        crate_name,
        &DependencySection::Dependencies,
        &manifest.dependencies,
        violations,
    );
    check_member_dep_table(
        crate_name,
        &DependencySection::BuildDependencies,
        &manifest.build_dependencies,
        violations,
    );
    check_member_dep_table(
        crate_name,
        &DependencySection::DevDependencies,
        &manifest.dev_dependencies,
        violations,
    );
    for (target, section) in &manifest.target {
        check_member_dep_table(
            crate_name,
            &DependencySection::TargetDependencies {
                target: target.clone(),
            },
            &section.dependencies,
            violations,
        );
        check_member_dep_table(
            crate_name,
            &DependencySection::TargetBuildDependencies {
                target: target.clone(),
            },
            &section.build_dependencies,
            violations,
        );
        check_member_dep_table(
            crate_name,
            &DependencySection::TargetDevDependencies {
                target: target.clone(),
            },
            &section.dev_dependencies,
            violations,
        );
    }
}

pub fn inspect_member_manifest(
    pkg: &Package,
    violations: &mut Vec<Violation>,
) -> Result<MemberInfo, ArchCheckError> {
    let manifest_path = pkg.manifest_path.as_std_path();
    let manifest: MemberManifest = read_toml(manifest_path)?;
    let crate_name = pkg.name.to_string();

    if !is_field_workspace_inherited(manifest.package.version.as_ref()) {
        violations.push(Violation::MissingWorkspaceInheritance {
            crate_name: crate_name.clone(),
            field: InheritedField::Version,
        });
    }
    if !is_field_workspace_inherited(manifest.package.edition.as_ref()) {
        violations.push(Violation::MissingWorkspaceInheritance {
            crate_name: crate_name.clone(),
            field: InheritedField::Edition,
        });
    }
    if !is_field_workspace_inherited(manifest.package.license.as_ref()) {
        violations.push(Violation::MissingWorkspaceInheritance {
            crate_name: crate_name.clone(),
            field: InheritedField::License,
        });
    }
    if !manifest.lints.as_ref().is_some_and(|lints| lints.workspace) {
        violations.push(Violation::MissingWorkspaceInheritance {
            crate_name: crate_name.clone(),
            field: InheritedField::Lints,
        });
    }

    check_member_dependencies(&crate_name, &manifest, violations);

    let uvr = match manifest.package.metadata.and_then(|meta| meta.uvr) {
        None => {
            violations.push(Violation::InvalidUvrMetadata {
                crate_name: crate_name.clone(),
                reason: UvrMetadataViolation::Missing,
            });
            None
        }
        Some(raw) => match UvrMetadata::deserialize(raw) {
            Ok(parsed) => Some(parsed),
            Err(err) => {
                violations.push(Violation::InvalidUvrMetadata {
                    crate_name: crate_name.clone(),
                    reason: UvrMetadataViolation::Invalid(err),
                });
                None
            }
        },
    };

    let manifest_dir = manifest_path
        .parent()
        .ok_or_else(|| ArchCheckError::MissingManifestParent {
            path: manifest_path.to_path_buf(),
        })?
        .to_path_buf();

    Ok(MemberInfo {
        id: pkg.id.clone(),
        name: crate_name,
        manifest_dir,
        uvr,
    })
}
