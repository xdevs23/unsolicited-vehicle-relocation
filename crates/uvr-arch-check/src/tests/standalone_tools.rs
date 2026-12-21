// SPDX-License-Identifier: MIT

use crate::manifest::{LintLevel, NormalizedLintConfig};
use crate::rules::CheckVerdict;
use crate::rules::violations::{
    DependencySection, LintGroup, LintMismatchKind, VersionPinViolation, Violation,
};

use super::{TempWorkspace, standard_member_toml};

fn workspace_with_excluded_tool() -> String {
    String::from(
        "[workspace]\nresolver = \"2\"\nexclude = [\"tools/standalone-tool\", \"tools/no-manifest\"]\nmembers = [\"crates/alpha-core\"]\n\n[workspace.package]\nversion = \"0.1.0\"\nedition = \"2024\"\nlicense = \"MIT\"\n\n[workspace.dependencies]\n\n[workspace.lints.rust]\nunsafe_op_in_unsafe_fn = \"deny\"\nunused_results = \"deny\"\n\n[workspace.lints.clippy]\nall = { level = \"deny\", priority = -1 }\nunwrap_used = \"deny\"\ndisallowed_types = \"deny\"\ndisallowed_methods = \"deny\"\n",
    )
}

#[test]
fn clean_excluded_standalone_tool_passes() {
    let ws = TempWorkspace::new("standalone-clean");
    ws.write_file("Cargo.toml", &workspace_with_excluded_tool());
    ws.write_lib_crate(
        "crates/alpha-core",
        &standard_member_toml("alpha-core", "core", "controller", ""),
    );
    ws.write_file(
        "tools/standalone-tool/Cargo.toml",
        "[workspace]\n\n[package]\nname = \"standalone-tool\"\nversion = \"0.1.0\"\nedition = \"2024\"\nlicense = \"MIT\"\n\n[dependencies]\nserde = { version = \"=1.0.230\", features = [\"derive\"] }\nserde_json = \"=1.0.157\"\n\n[dev-dependencies]\nlocal-helper = { path = \"../local-helper\" }\n\n[lints.rust]\nunsafe_op_in_unsafe_fn = \"deny\"\nunused_results = { level = \"deny\", priority = 0 }\n\n[lints.clippy]\nall = { level = \"deny\", priority = -1 }\nunwrap_used = \"deny\"\ndisallowed_types = \"deny\"\ndisallowed_methods = \"deny\"\n",
    );

    let verdict = ws.check();
    assert!(matches!(verdict, Ok(CheckVerdict::Pass)), "{verdict:?}");
}

#[test]
fn rejects_excluded_standalone_tool_with_non_exact_dependencies() {
    let ws = TempWorkspace::new("standalone-non-exact");
    ws.write_file("Cargo.toml", &workspace_with_excluded_tool());
    ws.write_lib_crate(
        "crates/alpha-core",
        &standard_member_toml("alpha-core", "core", "controller", ""),
    );
    ws.write_file(
        "tools/standalone-tool/Cargo.toml",
        "[workspace]\n\n[package]\nname = \"standalone-tool\"\nversion = \"0.1.0\"\nedition = \"2024\"\nlicense = \"MIT\"\n\n[dependencies]\nserde = \"1.0\"\n\n[build-dependencies]\nbuild-git = { git = \"https://example.invalid/build.git\" }\n\n[dev-dependencies]\ndev-caret = { version = \"^2.0.0\" }\n\n[target.'cfg(unix)'.dependencies]\nunix-partial = \"=0.5\"\n\n[lints.rust]\nunsafe_op_in_unsafe_fn = \"deny\"\nunused_results = \"deny\"\n\n[lints.clippy]\nall = { level = \"deny\", priority = -1 }\nunwrap_used = \"deny\"\ndisallowed_types = \"deny\"\ndisallowed_methods = \"deny\"\n",
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected standalone tool dependency violations");
    };
    assert_eq!(
        violations,
        vec![
            Violation::StandaloneToolNonExactDependency {
                tool_name: String::from("standalone-tool"),
                dependency: String::from("serde"),
                section: DependencySection::Dependencies,
                reason: VersionPinViolation::NonExactVersion {
                    requirement: String::from("1.0"),
                },
            },
            Violation::StandaloneToolNonExactDependency {
                tool_name: String::from("standalone-tool"),
                dependency: String::from("build-git"),
                section: DependencySection::BuildDependencies,
                reason: VersionPinViolation::GitDependency,
            },
            Violation::StandaloneToolNonExactDependency {
                tool_name: String::from("standalone-tool"),
                dependency: String::from("dev-caret"),
                section: DependencySection::DevDependencies,
                reason: VersionPinViolation::NonExactVersion {
                    requirement: String::from("^2.0.0"),
                },
            },
            Violation::StandaloneToolNonExactDependency {
                tool_name: String::from("standalone-tool"),
                dependency: String::from("unix-partial"),
                section: DependencySection::TargetDependencies {
                    target: String::from("cfg(unix)"),
                },
                reason: VersionPinViolation::NonExactVersion {
                    requirement: String::from("=0.5"),
                },
            },
        ]
    );
}

#[test]
fn rejects_excluded_standalone_tool_with_drifted_or_missing_lints() {
    let ws = TempWorkspace::new("standalone-lint-drift");
    ws.write_file("Cargo.toml", &workspace_with_excluded_tool());
    ws.write_lib_crate(
        "crates/alpha-core",
        &standard_member_toml("alpha-core", "core", "controller", ""),
    );
    ws.write_file(
        "tools/standalone-tool/Cargo.toml",
        "[workspace]\n\n[package]\nname = \"standalone-tool\"\nversion = \"0.1.0\"\nedition = \"2024\"\nlicense = \"MIT\"\n\n[dependencies]\nserde_json = \"=1.0.157\"\n\n[lints.rust]\nunsafe_op_in_unsafe_fn = \"warn\"\n\n[lints.clippy]\nall = { level = \"deny\", priority = -1 }\nunwrap_used = \"deny\"\ndisallowed_types = \"deny\"\ndisallowed_methods = \"deny\"\nextra_silence = \"allow\"\n",
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected standalone tool lint mismatch violations");
    };
    assert_eq!(
        violations,
        vec![
            Violation::StandaloneToolLintMismatch {
                tool_name: String::from("standalone-tool"),
                group: LintGroup::Rust,
                lint: String::from("unsafe_op_in_unsafe_fn"),
                reason: LintMismatchKind::Different {
                    expected: NormalizedLintConfig {
                        level: LintLevel::Deny,
                        priority: 0,
                    },
                    actual: NormalizedLintConfig {
                        level: LintLevel::Warn,
                        priority: 0,
                    },
                },
            },
            Violation::StandaloneToolLintMismatch {
                tool_name: String::from("standalone-tool"),
                group: LintGroup::Rust,
                lint: String::from("unused_results"),
                reason: LintMismatchKind::Missing {
                    expected: NormalizedLintConfig {
                        level: LintLevel::Deny,
                        priority: 0,
                    },
                },
            },
            Violation::StandaloneToolLintMismatch {
                tool_name: String::from("standalone-tool"),
                group: LintGroup::Clippy,
                lint: String::from("extra_silence"),
                reason: LintMismatchKind::Unexpected {
                    actual: NormalizedLintConfig {
                        level: LintLevel::Allow,
                        priority: 0,
                    },
                },
            },
        ]
    );
}
