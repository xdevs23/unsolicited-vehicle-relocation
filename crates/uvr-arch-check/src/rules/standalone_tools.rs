// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::error::ArchCheckError;
use crate::manifest::{
    ExplicitLintsSection, LintConfig, StandaloneToolManifest, WorkspaceDependencySpec,
    WorkspaceSection, read_toml,
};

use super::manifest_checks::validate_dependency_pin;
use super::violations::{DependencySection, LintGroup, LintMismatchKind, Violation};

fn check_standalone_dep_table(
    tool_name: &str,
    section: &DependencySection,
    deps: &BTreeMap<String, WorkspaceDependencySpec>,
    violations: &mut Vec<Violation>,
) {
    for (dependency, spec) in deps {
        if let Some(reason) = validate_dependency_pin(spec) {
            violations.push(Violation::StandaloneToolNonExactDependency {
                tool_name: tool_name.to_owned(),
                dependency: dependency.clone(),
                section: section.clone(),
                reason,
            });
        }
    }
}

fn check_standalone_dependencies(
    tool_name: &str,
    manifest: &StandaloneToolManifest,
    violations: &mut Vec<Violation>,
) {
    check_standalone_dep_table(
        tool_name,
        &DependencySection::Dependencies,
        &manifest.dependencies,
        violations,
    );
    check_standalone_dep_table(
        tool_name,
        &DependencySection::BuildDependencies,
        &manifest.build_dependencies,
        violations,
    );
    check_standalone_dep_table(
        tool_name,
        &DependencySection::DevDependencies,
        &manifest.dev_dependencies,
        violations,
    );
    for (target, section) in &manifest.target {
        check_standalone_dep_table(
            tool_name,
            &DependencySection::TargetDependencies {
                target: target.clone(),
            },
            &section.dependencies,
            violations,
        );
        check_standalone_dep_table(
            tool_name,
            &DependencySection::TargetBuildDependencies {
                target: target.clone(),
            },
            &section.build_dependencies,
            violations,
        );
        check_standalone_dep_table(
            tool_name,
            &DependencySection::TargetDevDependencies {
                target: target.clone(),
            },
            &section.dev_dependencies,
            violations,
        );
    }
}

fn check_lint_group_parity(
    tool_name: &str,
    group: LintGroup,
    expected_lints: &BTreeMap<String, LintConfig>,
    actual_lints: &BTreeMap<String, LintConfig>,
    violations: &mut Vec<Violation>,
) {
    let mut all_names: BTreeSet<&str> = BTreeSet::new();
    for key in expected_lints.keys().chain(actual_lints.keys()) {
        all_names.extend([key.as_str()]);
    }

    for lint_name in all_names {
        let expected = expected_lints.get(lint_name).map(LintConfig::normalize);
        let actual = actual_lints.get(lint_name).map(LintConfig::normalize);
        let reason = match (expected, actual) {
            (Some(exp), Some(act)) if exp == act => continue,
            (Some(exp), Some(act)) => LintMismatchKind::Different {
                expected: exp,
                actual: act,
            },
            (Some(exp), None) => LintMismatchKind::Missing { expected: exp },
            (None, Some(act)) => LintMismatchKind::Unexpected { actual: act },
            (None, None) => continue,
        };
        violations.push(Violation::StandaloneToolLintMismatch {
            tool_name: tool_name.to_owned(),
            group,
            lint: lint_name.to_owned(),
            reason,
        });
    }
}

pub fn check_standalone_tools(
    workspace_root: &Path,
    workspace: &WorkspaceSection,
    violations: &mut Vec<Violation>,
) -> Result<(), ArchCheckError> {
    let empty_lints = ExplicitLintsSection::default();
    let expected_lints = workspace.lints.as_ref().unwrap_or(&empty_lints);

    let excluded_paths: BTreeSet<&PathBuf> = workspace.exclude.iter().collect();
    for excluded_rel in excluded_paths {
        let manifest_path = workspace_root.join(excluded_rel).join("Cargo.toml");
        if !manifest_path.is_file() {
            continue;
        }

        let manifest: StandaloneToolManifest = read_toml(&manifest_path)?;
        let tool_name = manifest.package.as_ref().map_or_else(
            || excluded_rel.display().to_string(),
            |pkg| pkg.name.clone(),
        );

        check_standalone_dependencies(&tool_name, &manifest, violations);

        let actual_lints = manifest.lints.as_ref().unwrap_or(&empty_lints);
        check_lint_group_parity(
            &tool_name,
            LintGroup::Rust,
            &expected_lints.rust,
            &actual_lints.rust,
            violations,
        );
        check_lint_group_parity(
            &tool_name,
            LintGroup::Clippy,
            &expected_lints.clippy,
            &actual_lints.clippy,
            violations,
        );
    }

    Ok(())
}
