// SPDX-License-Identifier: MIT

use std::ffi::OsString;
use std::process::ExitCode;

use uvr_registry_gen::{CrateLayer, CrateRole};

use crate::rules::CheckVerdict;
use crate::rules::violations::{NonDevDepKind, Violation};
use crate::run;

use super::{TempWorkspace, standard_member_toml, standard_workspace_toml};

#[test]
fn rejects_core_direct_and_transitive_forbidden_dependencies() {
    let ws = TempWorkspace::new("core-deps");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/core-top",
                "crates/core-mid",
                "crates/impl-a",
                "crates/reg-a",
                "crates/comp-a",
            ],
            "core-mid = { path = \"crates/core-mid\" }\nimpl-a = { path = \"crates/impl-a\" }\nreg-a = { path = \"crates/reg-a\" }\ncomp-a = { path = \"crates/comp-a\" }\n",
        ),
    );
    ws.write_lib_crate(
        "crates/core-top",
        &standard_member_toml(
            "core-top",
            "core",
            "hle",
            "[dependencies]\ncore-mid.workspace = true\ncomp-a.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/core-mid",
        &standard_member_toml(
            "core-mid",
            "core",
            "hle",
            "[dependencies]\nimpl-a.workspace = true\nreg-a.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/impl-a",
        &standard_member_toml("impl-a", "implementation", "hle", ""),
    );
    ws.write_lib_crate(
        "crates/reg-a",
        &standard_member_toml(
            "reg-a",
            "registry",
            "hle",
            "[dependencies]\nimpl-a.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/comp-a",
        &standard_member_toml("comp-a", "composition", "hle", ""),
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected core boundary violations");
    };
    assert_eq!(
        violations,
        vec![
            Violation::CoreDependsOnForbiddenRole {
                core_crate: String::from("core-mid"),
                forbidden_crate: String::from("impl-a"),
                forbidden_role: CrateRole::Implementation,
                path: vec![String::from("core-mid"), String::from("impl-a")],
            },
            Violation::CoreDependsOnForbiddenRole {
                core_crate: String::from("core-mid"),
                forbidden_crate: String::from("reg-a"),
                forbidden_role: CrateRole::Registry,
                path: vec![String::from("core-mid"), String::from("reg-a")],
            },
            Violation::CoreDependsOnForbiddenRole {
                core_crate: String::from("core-top"),
                forbidden_crate: String::from("comp-a"),
                forbidden_role: CrateRole::Composition,
                path: vec![String::from("core-top"), String::from("comp-a")],
            },
            Violation::CoreDependsOnForbiddenRole {
                core_crate: String::from("core-top"),
                forbidden_crate: String::from("impl-a"),
                forbidden_role: CrateRole::Implementation,
                path: vec![
                    String::from("core-top"),
                    String::from("core-mid"),
                    String::from("impl-a"),
                ],
            },
            Violation::CoreDependsOnForbiddenRole {
                core_crate: String::from("core-top"),
                forbidden_crate: String::from("reg-a"),
                forbidden_role: CrateRole::Registry,
                path: vec![
                    String::from("core-top"),
                    String::from("core-mid"),
                    String::from("reg-a"),
                ],
            },
        ]
    );
}

#[test]
fn rejects_implementation_direct_and_transitive_forbidden_dependencies() {
    let ws = TempWorkspace::new("impl-deps");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/impl-bad",
                "crates/impl-other",
                "crates/impl-transitive",
                "crates/tool-bridge",
                "crates/reg-hle",
                "crates/comp-a",
            ],
            "impl-bad = { path = \"crates/impl-bad\" }\nimpl-other = { path = \"crates/impl-other\" }\nimpl-transitive = { path = \"crates/impl-transitive\" }\ntool-bridge = { path = \"crates/tool-bridge\" }\nreg-hle = { path = \"crates/reg-hle\" }\ncomp-a = { path = \"crates/comp-a\" }\n",
        ),
    );
    ws.write_lib_crate(
        "crates/impl-bad",
        &standard_member_toml(
            "impl-bad",
            "implementation",
            "hle",
            "[dependencies]\nimpl-other.workspace = true\ntool-bridge.workspace = true\nreg-hle.workspace = true\ncomp-a.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/impl-other",
        &standard_member_toml("impl-other", "implementation", "hle", ""),
    );
    ws.write_lib_crate(
        "crates/impl-transitive",
        &standard_member_toml("impl-transitive", "implementation", "hle", ""),
    );
    ws.write_lib_crate(
        "crates/tool-bridge",
        &standard_member_toml(
            "tool-bridge",
            "tool",
            "tooling",
            "[dependencies]\nimpl-transitive.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/reg-hle",
        &standard_member_toml(
            "reg-hle",
            "registry",
            "hle",
            "[dependencies]\nimpl-other.workspace = true\nimpl-transitive.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/comp-a",
        &standard_member_toml("comp-a", "composition", "hle", ""),
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected implementation dependency violations");
    };
    assert_eq!(
        violations,
        vec![
            Violation::ImplementationDependsOnForbiddenRole {
                implementation_crate: String::from("impl-bad"),
                dependency_crate: String::from("comp-a"),
                dependency_role: CrateRole::Composition,
                path: vec![String::from("impl-bad"), String::from("comp-a")],
            },
            Violation::ImplementationDependsOnForbiddenRole {
                implementation_crate: String::from("impl-bad"),
                dependency_crate: String::from("impl-other"),
                dependency_role: CrateRole::Implementation,
                path: vec![String::from("impl-bad"), String::from("impl-other")],
            },
            Violation::ImplementationDependsOnForbiddenRole {
                implementation_crate: String::from("impl-bad"),
                dependency_crate: String::from("reg-hle"),
                dependency_role: CrateRole::Registry,
                path: vec![String::from("impl-bad"), String::from("reg-hle")],
            },
            Violation::ImplementationDependsOnForbiddenRole {
                implementation_crate: String::from("impl-bad"),
                dependency_crate: String::from("impl-transitive"),
                dependency_role: CrateRole::Implementation,
                path: vec![
                    String::from("impl-bad"),
                    String::from("tool-bridge"),
                    String::from("impl-transitive"),
                ],
            },
            Violation::ImplementationRegistryCount {
                implementation_crate: String::from("impl-bad"),
                layer: CrateLayer::Hle,
                matching_registries: vec![],
            },
        ]
    );
}

#[test]
fn rejects_implementation_registry_count_and_layer_mismatch() {
    let ws = TempWorkspace::new("impl-registry");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/impl-dup",
                "crates/impl-orphan",
                "crates/reg-hle-1",
                "crates/reg-hle-2",
                "crates/reg-gfx",
            ],
            "impl-dup = { path = \"crates/impl-dup\" }\nimpl-orphan = { path = \"crates/impl-orphan\" }\n",
        ),
    );
    ws.write_lib_crate(
        "crates/impl-dup",
        &standard_member_toml("impl-dup", "implementation", "hle", ""),
    );
    ws.write_lib_crate(
        "crates/impl-orphan",
        &standard_member_toml("impl-orphan", "implementation", "hle", ""),
    );
    ws.write_lib_crate(
        "crates/reg-hle-1",
        &standard_member_toml(
            "reg-hle-1",
            "registry",
            "hle",
            "[dependencies]\nimpl-dup.workspace = true\n\n[dev-dependencies]\nimpl-orphan.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/reg-hle-2",
        &standard_member_toml(
            "reg-hle-2",
            "registry",
            "hle",
            "[dependencies]\nimpl-dup.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/reg-gfx",
        &standard_member_toml(
            "reg-gfx",
            "registry",
            "graphics",
            "[dependencies]\nimpl-orphan.workspace = true\n",
        ),
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected implementation registry violations");
    };
    assert_eq!(
        violations,
        vec![
            Violation::ImplementationRegistryCount {
                implementation_crate: String::from("impl-dup"),
                layer: CrateLayer::Hle,
                matching_registries: vec![String::from("reg-hle-1"), String::from("reg-hle-2")],
            },
            Violation::ImplementationRegistryLayerMismatch {
                implementation_crate: String::from("impl-orphan"),
                implementation_layer: CrateLayer::Hle,
                registry_crate: String::from("reg-gfx"),
                registry_layer: CrateLayer::Graphics,
            },
            Violation::ImplementationRegistryCount {
                implementation_crate: String::from("impl-orphan"),
                layer: CrateLayer::Hle,
                matching_registries: vec![],
            },
        ]
    );
}

#[test]
fn rejects_registry_forbidden_dependencies() {
    let ws = TempWorkspace::new("registry-deps");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/reg-bad",
                "crates/reg-other",
                "crates/comp-a",
                "crates/tool-a",
                "crates/impl-a",
            ],
            "reg-other = { path = \"crates/reg-other\" }\ncomp-a = { path = \"crates/comp-a\" }\ntool-a = { path = \"crates/tool-a\" }\nimpl-a = { path = \"crates/impl-a\" }\n",
        ),
    );
    ws.write_lib_crate(
        "crates/reg-bad",
        &standard_member_toml(
            "reg-bad",
            "registry",
            "hle",
            "[dependencies]\ncomp-a.workspace = true\nreg-other.workspace = true\ntool-a.workspace = true\n\n[build-dependencies]\nimpl-a.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/reg-other",
        &standard_member_toml(
            "reg-other",
            "registry",
            "hle",
            "[dependencies]\nimpl-a.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/comp-a",
        &standard_member_toml("comp-a", "composition", "hle", ""),
    );
    ws.write_lib_crate(
        "crates/tool-a",
        &standard_member_toml("tool-a", "tool", "tooling", ""),
    );
    ws.write_lib_crate(
        "crates/impl-a",
        &standard_member_toml("impl-a", "implementation", "hle", ""),
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected registry dependency violations");
    };
    assert_eq!(
        violations,
        vec![
            Violation::RegistryDependsOnForbiddenRole {
                registry_crate: String::from("reg-bad"),
                dependency_crate: String::from("comp-a"),
                dependency_role: CrateRole::Composition,
                kind: NonDevDepKind::Normal,
            },
            Violation::RegistryDependsOnForbiddenRole {
                registry_crate: String::from("reg-bad"),
                dependency_crate: String::from("impl-a"),
                dependency_role: CrateRole::Implementation,
                kind: NonDevDepKind::Build,
            },
            Violation::RegistryDependsOnForbiddenRole {
                registry_crate: String::from("reg-bad"),
                dependency_crate: String::from("reg-other"),
                dependency_role: CrateRole::Registry,
                kind: NonDevDepKind::Normal,
            },
            Violation::RegistryDependsOnForbiddenRole {
                registry_crate: String::from("reg-bad"),
                dependency_crate: String::from("tool-a"),
                dependency_role: CrateRole::Tool,
                kind: NonDevDepKind::Normal,
            },
        ]
    );
}

#[test]
fn rejects_composition_direct_and_transitive_implementation_and_non_dev_test_support() {
    let ws = TempWorkspace::new("comp-and-test-support");
    ws.write_file(
        "Cargo.toml",
        &standard_workspace_toml(
            &[
                "crates/impl-a",
                "crates/impl-b",
                "crates/reg-a",
                "crates/comp-a",
                "crates/test-helpers",
                "crates/tool-a",
            ],
            "impl-a = { path = \"crates/impl-a\" }\nimpl-b = { path = \"crates/impl-b\" }\nreg-a = { path = \"crates/reg-a\" }\ntool-a = { path = \"crates/tool-a\" }\ntest-helpers = { path = \"crates/test-helpers\" }\n",
        ),
    );
    ws.write_lib_crate(
        "crates/impl-a",
        &standard_member_toml("impl-a", "implementation", "shader", ""),
    );
    ws.write_lib_crate(
        "crates/impl-b",
        &standard_member_toml("impl-b", "implementation", "shader", ""),
    );
    ws.write_lib_crate(
        "crates/reg-a",
        &standard_member_toml(
            "reg-a",
            "registry",
            "shader",
            "[dependencies]\nimpl-a.workspace = true\nimpl-b.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/comp-a",
        &standard_member_toml(
            "comp-a",
            "composition",
            "shader",
            "[dependencies]\nimpl-a.workspace = true\nreg-a.workspace = true\ntool-a.workspace = true\ntest-helpers.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/tool-a",
        &standard_member_toml(
            "tool-a",
            "tool",
            "tooling",
            "[dependencies]\nimpl-b.workspace = true\n\n[build-dependencies]\ntest-helpers.workspace = true\n",
        ),
    );
    ws.write_lib_crate(
        "crates/test-helpers",
        &standard_member_toml("test-helpers", "test-support", "tooling", ""),
    );

    let Ok(CheckVerdict::Violations(violations)) = ws.check() else {
        panic!("expected composition and test-support violations");
    };
    assert_eq!(
        violations,
        vec![
            Violation::CompositionDependsOnImplementation {
                composition_crate: String::from("comp-a"),
                implementation_crate: String::from("impl-a"),
                path: vec![String::from("comp-a"), String::from("impl-a")],
            },
            Violation::CompositionDependsOnImplementation {
                composition_crate: String::from("comp-a"),
                implementation_crate: String::from("impl-b"),
                path: vec![
                    String::from("comp-a"),
                    String::from("tool-a"),
                    String::from("impl-b"),
                ],
            },
            Violation::TestSupportInNonDevDependency {
                crate_name: String::from("comp-a"),
                test_support_crate: String::from("test-helpers"),
                kind: NonDevDepKind::Normal,
            },
            Violation::TestSupportInNonDevDependency {
                crate_name: String::from("tool-a"),
                test_support_crate: String::from("test-helpers"),
                kind: NonDevDepKind::Build,
            },
        ]
    );
    assert_eq!(
        run([
            OsString::from("--manifest-path"),
            ws.manifest_path().into_os_string(),
            OsString::from("--offline"),
        ]),
        ExitCode::from(1)
    );
}
