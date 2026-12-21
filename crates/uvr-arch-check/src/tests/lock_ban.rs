// SPDX-License-Identifier: MIT

use std::path::PathBuf;

use crate::error::ArchCheckError;
use crate::manifest::LintLevel;
use crate::rules::CheckVerdict;
use crate::rules::lock_ban::{MANDATORY_DISALLOWED_METHODS, MANDATORY_DISALLOWED_TYPES};
use crate::rules::violations::{
    ClippyBanKind, ForbiddenClippyLint, SuppressionAttribute, Violation,
};

use super::{TempWorkspace, standard_member_toml, standard_workspace_toml};

fn setup_lock_ban_workspace(label: &str) -> TempWorkspace {
    let ws = TempWorkspace::new(label);
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/uvr-actor",
                "crates/legacy-crate",
                "crates/clean-crate",
            ],
            "",
        ),
    );
    ws.write_lib_crate(
        "crates/uvr-actor",
        &standard_member_toml("uvr-actor", "core", "runtime", ""),
    );
    ws.write_file("crates/uvr-actor/clippy.toml", "disallowed-types = []\n");
    ws.write_lib_crate(
        "crates/legacy-crate",
        &standard_member_toml("legacy-crate", "core", "runtime", ""),
    );
    ws.write_lib_crate(
        "crates/clean-crate",
        &standard_member_toml("clean-crate", "core", "runtime", ""),
    );
    ws
}

#[test]
fn valid_allowlisted_lock_ban_setup_passes() -> Result<(), ArchCheckError> {
    let ws = setup_lock_ban_workspace("lock-ban-valid");
    ws.write_file("crates/legacy-crate/clippy.toml", "disallowed-types = []\n");
    ws.write_file(
        "crates/clean-crate/src/lib.rs",
        "pub fn literals() -> (char, &'static str, &'static str) {\n    ('\\'', \"#[allow(clippy::all)]\", r#\"#![expect(clippy::disallowed_methods)]\"#)\n}\n",
    );

    assert_eq!(
        ws.check_with_allowlist(&["crates/legacy-crate/clippy.toml"])?,
        CheckVerdict::Pass
    );
    Ok(())
}

#[test]
fn rejects_unauthorized_clippy_toml_and_hidden_dotfile() -> Result<(), ArchCheckError> {
    let ws = setup_lock_ban_workspace("lock-ban-unauth-config");
    ws.write_file("crates/legacy-crate/clippy.toml", "disallowed-types = []\n");
    ws.write_file("crates/clean-crate/clippy.toml", "disallowed-types = []\n");
    ws.write_file("crates/clean-crate/.clippy.toml", "disallowed-types = []\n");

    assert_eq!(
        ws.check_with_allowlist(&["crates/legacy-crate/clippy.toml"])?,
        CheckVerdict::Violations(vec![
            Violation::UnauthorizedClippyConfig {
                path: PathBuf::from("crates/clean-crate/.clippy.toml"),
            },
            Violation::UnauthorizedClippyConfig {
                path: PathBuf::from("crates/clean-crate/clippy.toml"),
            },
        ])
    );
    Ok(())
}

#[test]
fn rejects_suppression_bypasses_raw_idents_escaped_quotes_and_groups() -> Result<(), ArchCheckError>
{
    let ws = setup_lock_ban_workspace("lock-ban-suppressions");
    ws.write_file(
        "crates/clean-crate/src/lib.rs",
        concat!(
            "pub const Q: char = '\\'';\n",
            "#[allow(clippy::disallowed_types)]\n",
            "pub fn one() {}\n",
            "#[r#allow(r#clippy::r#disallowed_types)]\n",
            "pub fn two() {}\n",
            "#[expect(clippy::disallowed_type, clippy::disallowed_method)]\n",
            "pub fn three() {}\n",
            "#[cfg_attr(all(), r#expect(clippy::all, clippy::style, clippy::restriction, clippy::pedantic))]\n",
            "pub fn four() {}\n",
            "#[allow(warnings, deprecated)]\n",
            "pub fn five() {}\n",
        ),
    );

    let path = PathBuf::from("crates/clean-crate/src/lib.rs");
    assert_eq!(
        ws.check_with_allowlist(&[])?,
        CheckVerdict::Violations(vec![
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 2,
                attribute: SuppressionAttribute::Allow,
                lint: ForbiddenClippyLint::DisallowedTypes,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 4,
                attribute: SuppressionAttribute::Allow,
                lint: ForbiddenClippyLint::DisallowedTypes,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 6,
                attribute: SuppressionAttribute::Expect,
                lint: ForbiddenClippyLint::DisallowedType,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 6,
                attribute: SuppressionAttribute::Expect,
                lint: ForbiddenClippyLint::DisallowedMethod,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 8,
                attribute: SuppressionAttribute::Expect,
                lint: ForbiddenClippyLint::ClippyAll,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 8,
                attribute: SuppressionAttribute::Expect,
                lint: ForbiddenClippyLint::ClippyStyle,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 8,
                attribute: SuppressionAttribute::Expect,
                lint: ForbiddenClippyLint::ClippyRestriction,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 8,
                attribute: SuppressionAttribute::Expect,
                lint: ForbiddenClippyLint::ClippyPedantic,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 10,
                attribute: SuppressionAttribute::Allow,
                lint: ForbiddenClippyLint::Warnings,
            },
            Violation::ForbiddenLockBanSuppression {
                path: path.clone(),
                line: 10,
                attribute: SuppressionAttribute::Allow,
                lint: ForbiddenClippyLint::Deprecated,
            },
        ])
    );
    Ok(())
}

#[test]
fn rejects_empty_or_missing_root_clippy_and_weak_workspace_lints() -> Result<(), ArchCheckError> {
    let ws = TempWorkspace::new("lock-ban-root-config");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/clean-crate\"]\n\n[workspace.package]\nversion = \"0.1.0\"\nedition = \"2024\"\nlicense = \"MIT\"\n\n[workspace.dependencies]\n\n[workspace.lints.rust]\nunused_results = \"deny\"\n\n[workspace.lints.clippy]\ndisallowed_types = \"warn\"\n",
    );
    ws.write_lib_crate(
        "crates/clean-crate",
        &standard_member_toml("clean-crate", "core", "runtime", ""),
    );
    ws.write_file(
        "clippy.toml",
        "disallowed-types = []\ndisallowed-methods = []\n",
    );

    let mut expected = Vec::new();
    for &item in MANDATORY_DISALLOWED_TYPES {
        expected.push(Violation::MissingMandatoryClippyBan {
            path: PathBuf::from("clippy.toml"),
            kind: ClippyBanKind::DisallowedType,
            item: item.to_owned(),
        });
    }
    for &item in MANDATORY_DISALLOWED_METHODS {
        expected.push(Violation::MissingMandatoryClippyBan {
            path: PathBuf::from("clippy.toml"),
            kind: ClippyBanKind::DisallowedMethod,
            item: item.to_owned(),
        });
    }
    expected.push(Violation::MissingOrWeakWorkspaceLockBanLint {
        lint: String::from("disallowed_types"),
        actual: Some(LintLevel::Warn),
    });
    expected.push(Violation::MissingOrWeakWorkspaceLockBanLint {
        lint: String::from("disallowed_methods"),
        actual: None,
    });

    assert_eq!(
        ws.check_with_allowlist(&[])?,
        CheckVerdict::Violations(expected)
    );

    ws.remove_file("clippy.toml");
    assert_eq!(
        ws.check_with_allowlist(&[])?,
        CheckVerdict::Violations(vec![
            Violation::MissingRequiredClippyConfig {
                path: PathBuf::from("clippy.toml"),
            },
            Violation::MissingOrWeakWorkspaceLockBanLint {
                lint: String::from("disallowed_types"),
                actual: Some(LintLevel::Warn),
            },
            Violation::MissingOrWeakWorkspaceLockBanLint {
                lint: String::from("disallowed_methods"),
                actual: None,
            },
        ])
    );
    Ok(())
}

#[test]
fn scans_member_target_subdirs_non_crates_members_and_ignores_symlink_loops()
-> Result<(), ArchCheckError> {
    let ws = TempWorkspace::new("lock-ban-traversal");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(&["crates/clean-crate", "libs/extra-member"], ""),
    );
    ws.write_lib_crate(
        "crates/clean-crate",
        &standard_member_toml("clean-crate", "core", "runtime", ""),
    );
    ws.write_file(
        "crates/clean-crate/src/target/mod.rs",
        "#[allow(clippy::disallowed_types)]\npub fn hidden_in_src_target() {}\n",
    );
    ws.write_lib_crate(
        "libs/extra-member",
        &standard_member_toml("extra-member", "core", "runtime", ""),
    );
    ws.write_file(
        "libs/extra-member/src/lib.rs",
        "#[allow(clippy::disallowed_methods)]\npub fn outside_crates_dir() {}\n",
    );
    ws.write_file(
        "target/generated.rs",
        "#[allow(clippy::disallowed_types)]\npub fn root_target_ignored() {}\n",
    );

    #[cfg(unix)]
    {
        let link_path = ws.root().join("crates/clean-crate/src/loop_link");
        let created = std::os::unix::fs::symlink(ws.root(), &link_path);
        assert!(
            created.is_ok(),
            "failed to create symlink loop: {created:?}"
        );
    }

    assert_eq!(
        ws.check_with_allowlist(&[])?,
        CheckVerdict::Violations(vec![
            Violation::ForbiddenLockBanSuppression {
                path: PathBuf::from("crates/clean-crate/src/target/mod.rs"),
                line: 1,
                attribute: SuppressionAttribute::Allow,
                lint: ForbiddenClippyLint::DisallowedTypes,
            },
            Violation::ForbiddenLockBanSuppression {
                path: PathBuf::from("libs/extra-member/src/lib.rs"),
                line: 1,
                attribute: SuppressionAttribute::Allow,
                lint: ForbiddenClippyLint::DisallowedMethods,
            },
        ])
    );
    Ok(())
}

#[test]
fn rejects_stale_allowlist_entry_when_clippy_toml_removed() -> Result<(), ArchCheckError> {
    let ws = setup_lock_ban_workspace("lock-ban-stale");

    assert_eq!(
        ws.check_with_allowlist(&["crates/legacy-crate/clippy.toml"])?,
        CheckVerdict::Violations(vec![Violation::StaleLockMigrationAllowlistEntry {
            path: PathBuf::from("crates/legacy-crate/clippy.toml"),
        }])
    );
    Ok(())
}
