// SPDX-License-Identifier: MIT

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::error::{ArchCheckError, ArgError};
use crate::rules::lock_ban::TEMPORARY_LOCK_MIGRATION_ALLOWLIST;
use crate::rules::violations::{
    DependencySection, InheritedField, UvrMetadataViolation, VersionPinViolation, Violation,
};
use crate::rules::{CheckConfig, CheckVerdict, check_workspace};
use crate::{parse_args, run};

use super::{TempWorkspace, standard_member_toml, standard_workspace_toml};

#[test]
fn clean_workspace_passes() {
    let ws = TempWorkspace::new("clean");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/alpha-core",
                "crates/alpha-impl",
                "crates/alpha-registry",
                "crates/alpha-app",
                "crates/alpha-tool",
                "crates/alpha-test-support",
            ],
            "alpha-core = { path = \"crates/alpha-core\" }\nalpha-impl = { path = \"crates/alpha-impl\" }\nalpha-registry = { path = \"crates/alpha-registry\" }\nalpha-tool = { path = \"crates/alpha-tool\" }\nalpha-test-support = { path = \"crates/alpha-test-support\" }\nexact-ext = \"=1.2.3\"\nexact-detailed = { version = \"=0.4.5+build.1\", default-features = false }\n",
        ),
    );
    ws.write_lib_crate(
        "crates/alpha-core",
        &standard_member_toml(
            "alpha-core",
            "core",
            "controller",
            "[dev-dependencies]\nalpha-test-support.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/alpha-impl",
        &standard_member_toml(
            "alpha-impl",
            "implementation",
            "controller",
            "[dependencies]\nalpha-core.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/alpha-registry",
        &standard_member_toml(
            "alpha-registry",
            "registry",
            "controller",
            "[dependencies]\nalpha-core.workspace = true\nalpha-impl.workspace = true\n\n[build-dependencies]\nalpha-tool.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/alpha-app",
        &standard_member_toml(
            "alpha-app",
            "composition",
            "controller",
            "[dependencies]\nalpha-core.workspace = true\nalpha-registry.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/alpha-tool",
        &standard_member_toml("alpha-tool", "tool", "tooling", ""),
    );
    ws.write_lib_crate(
        "crates/alpha-test-support",
        &standard_member_toml("alpha-test-support", "test-support", "tooling", ""),
    );

    let verdict = ws.check();
    assert!(matches!(verdict, Ok(CheckVerdict::Pass)), "{verdict:?}");
    for allowlisted in TEMPORARY_LOCK_MIGRATION_ALLOWLIST {
        ws.write_file(allowlisted, "disallowed-types = []\n");
    }
    assert_eq!(
        run([
            OsString::from("--manifest-path"),
            ws.manifest_path().into_os_string(),
            OsString::from("--offline"),
        ]),
        ExitCode::SUCCESS
    );
}

#[test]
fn rejects_non_exact_workspace_dependencies() {
    let ws = TempWorkspace::new("non-exact-deps");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &["crates/alpha-core"],
            "caret-dep = \"1.2.3\"\npartial-dep = \"=1.2\"\ngit-dep = { git = \"https://example.invalid/repo.git\" }\ngit-branch = { git = \"https://example.invalid/repo.git\", branch = \"main\", rev = \"0123456789abcdef0123456789abcdef01234567\" }\ngit-short = { git = \"https://example.invalid/repo.git\", rev = \"01234567\" }\ngit-pinned = { git = \"https://example.invalid/repo.git\", rev = \"0123456789abcdef0123456789abcdef01234567\" }\nmissing-ver = { optional = false }\n",
        ),
    );
    ws.write_lib_crate(
        "crates/alpha-core",
        &standard_member_toml("alpha-core", "core", "controller", ""),
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected non-exact workspace dependency violations");
    };
    assert_eq!(
        violations,
        vec![
            Violation::NonExactWorkspaceDependency {
                dependency: String::from("caret-dep"),
                reason: VersionPinViolation::NonExactVersion {
                    requirement: String::from("1.2.3"),
                },
            },
            Violation::NonExactWorkspaceDependency {
                dependency: String::from("git-branch"),
                reason: VersionPinViolation::GitDependency,
            },
            Violation::NonExactWorkspaceDependency {
                dependency: String::from("git-dep"),
                reason: VersionPinViolation::GitDependency,
            },
            Violation::NonExactWorkspaceDependency {
                dependency: String::from("git-short"),
                reason: VersionPinViolation::GitDependency,
            },
            Violation::NonExactWorkspaceDependency {
                dependency: String::from("missing-ver"),
                reason: VersionPinViolation::MissingVersion,
            },
            Violation::NonExactWorkspaceDependency {
                dependency: String::from("partial-dep"),
                reason: VersionPinViolation::NonExactVersion {
                    requirement: String::from("=1.2"),
                },
            },
        ]
    );
}

#[test]
fn rejects_inline_non_workspace_member_dependencies() {
    let ws = TempWorkspace::new("inline-member-deps");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/core-a",
                "crates/core-b",
                "crates/tool-a",
                "crates/test-a",
                "crates/consumer",
            ],
            "core-a = { path = \"crates/core-a\" }\ncore-b = { path = \"crates/core-b\" }\ntool-a = { path = \"crates/tool-a\" }\ntest-a = { path = \"crates/test-a\" }\n",
        ),
    );
    ws.write_lib_crate(
        "crates/core-a",
        &standard_member_toml("core-a", "core", "controller", ""),
    );
    ws.write_lib_crate(
        "crates/core-b",
        &standard_member_toml("core-b", "core", "controller", ""),
    );
    ws.write_lib_crate(
        "crates/tool-a",
        &standard_member_toml("tool-a", "tool", "tooling", ""),
    );
    ws.write_lib_crate(
        "crates/test-a",
        &standard_member_toml("test-a", "test-support", "tooling", ""),
    );
    ws.write_lib_crate(
        "crates/consumer",
        &standard_member_toml(
            "consumer",
            "core",
            "controller",
            "[dependencies]\ncore-a = { path = \"../core-a\" }\n\n[build-dependencies]\ntool-a = { path = \"../tool-a\", version = \"0.1.0\" }\n\n[dev-dependencies]\ntest-a = { path = \"../test-a\" }\n\n[target.'cfg(unix)'.dependencies]\ncore-b = { path = \"../core-b\" }\n",
        ),
    );

    let verdict = ws.check();
    let Ok(CheckVerdict::Violations(violations)) = verdict else {
        panic!("expected inline non-workspace member dependency violations, got {verdict:?}");
    };
    assert_eq!(
        violations,
        vec![
            Violation::NonWorkspaceMemberDependency {
                crate_name: String::from("consumer"),
                dependency: String::from("core-a"),
                section: DependencySection::Dependencies,
            },
            Violation::NonWorkspaceMemberDependency {
                crate_name: String::from("consumer"),
                dependency: String::from("tool-a"),
                section: DependencySection::BuildDependencies,
            },
            Violation::NonWorkspaceMemberDependency {
                crate_name: String::from("consumer"),
                dependency: String::from("test-a"),
                section: DependencySection::DevDependencies,
            },
            Violation::NonWorkspaceMemberDependency {
                crate_name: String::from("consumer"),
                dependency: String::from("core-b"),
                section: DependencySection::TargetDependencies {
                    target: String::from("cfg(unix)"),
                },
            },
        ]
    );
}

#[test]
fn member_dependency_spec_requires_workspace_true() {
    let parsed: Result<crate::manifest::MemberManifest, toml::de::Error> = toml::from_str(
        "[package]\nname = \"sample\"\n\n[dependencies]\nok-plain.workspace = true\nok-features = { workspace = true, features = [\"a\"] }\nbad-str = \"=1.0.0\"\nbad-false = { workspace = false }\nbad-path = { path = \"../x\" }\nbad-mixed = { workspace = true, version = \"=1.0.0\" }\n",
    );
    let Ok(manifest) = parsed else {
        panic!("expected manifest to parse: {parsed:?}");
    };
    assert!(manifest.dependencies["ok-plain"].is_workspace_inherited());
    assert!(manifest.dependencies["ok-features"].is_workspace_inherited());
    assert!(!manifest.dependencies["bad-str"].is_workspace_inherited());
    assert!(!manifest.dependencies["bad-false"].is_workspace_inherited());
    assert!(!manifest.dependencies["bad-path"].is_workspace_inherited());
    assert!(!manifest.dependencies["bad-mixed"].is_workspace_inherited());
}

#[test]
fn rejects_missing_inheritance_and_invalid_uvr_metadata() {
    let ws = TempWorkspace::new("member-metadata");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/bad-inherit",
                "crates/bad-meta",
                "crates/extra-field",
            ],
            "",
        ),
    );
    ws.write_lib_crate(
        "crates/bad-inherit",
        "[package]\nname = \"bad-inherit\"\nversion = \"0.1.0\"\nedition = \"2024\"\nlicense = \"MIT\"\n",
    );
    ws.write_lib_crate(
        "crates/bad-meta",
        "[package]\nname = \"bad-meta\"\nversion.workspace = true\nedition.workspace = true\nlicense.workspace = true\n\n[package.metadata.uvr]\nrole = \"unknown-role\"\nlayer = \"controller\"\n\n[lints]\nworkspace = true\n",
    );
    ws.write_lib_crate(
        "crates/extra-field",
        "[package]\nname = \"extra-field\"\nversion.workspace = true\nedition.workspace = true\nlicense.workspace = true\n\n[package.metadata.uvr]\nrole = \"core\"\nlayer = \"controller\"\nextra = true\n\n[lints]\nworkspace = true\n",
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected member metadata violations");
    };
    assert_eq!(violations.len(), 7, "{violations:?}");
    assert_eq!(
        violations[0],
        Violation::MissingWorkspaceInheritance {
            crate_name: String::from("bad-inherit"),
            field: InheritedField::Version,
        }
    );
    assert_eq!(
        violations[1],
        Violation::MissingWorkspaceInheritance {
            crate_name: String::from("bad-inherit"),
            field: InheritedField::Edition,
        }
    );
    assert_eq!(
        violations[2],
        Violation::MissingWorkspaceInheritance {
            crate_name: String::from("bad-inherit"),
            field: InheritedField::License,
        }
    );
    assert_eq!(
        violations[3],
        Violation::MissingWorkspaceInheritance {
            crate_name: String::from("bad-inherit"),
            field: InheritedField::Lints,
        }
    );
    assert_eq!(
        violations[4],
        Violation::InvalidUvrMetadata {
            crate_name: String::from("bad-inherit"),
            reason: UvrMetadataViolation::Missing,
        }
    );
    assert!(matches!(
        &violations[5],
        Violation::InvalidUvrMetadata {
            crate_name,
            reason: UvrMetadataViolation::Invalid(_),
        } if crate_name == "bad-meta"
    ));
    assert!(matches!(
        &violations[6],
        Violation::InvalidUvrMetadata {
            crate_name,
            reason: UvrMetadataViolation::Invalid(_),
        } if crate_name == "extra-field"
    ));
}

#[test]
fn reports_could_not_tell_for_invalid_args_or_broken_workspace() {
    assert!(matches!(
        parse_args([OsString::from("--manifest-path")]),
        Err(ArchCheckError::InvalidArgs {
            reason: ArgError::MissingManifestPath,
        })
    ));
    assert!(matches!(
        parse_args([OsString::from("--bogus")]),
        Err(ArchCheckError::InvalidArgs {
            reason: ArgError::UnexpectedArg { ref argument },
        }) if argument == "--bogus"
    ));
    assert_eq!(run([OsString::from("--bogus")]), ExitCode::from(2));

    let missing = PathBuf::from("/nonexistent-uvr-arch-check-manifest/Cargo.toml");
    assert!(matches!(
        check_workspace(&CheckConfig {
            manifest_path: Some(missing.clone()),
            offline: true,
            locked: false,
            lock_migration_allowlist: &[],
        }),
        Err(ArchCheckError::LoadCargoMetadata { .. })
    ));
    assert_eq!(
        run([
            OsString::from("--manifest-path"),
            missing.into_os_string(),
            OsString::from("--offline"),
        ]),
        ExitCode::from(2)
    );
}
