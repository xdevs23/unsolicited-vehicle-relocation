// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod common;

use common::FixtureWorkspace;
use uvr_mir_check::facts::CfgTestItemKind;
use uvr_mir_check::reachability::{MirViolation, ReachabilityVerdict};

#[test]
fn fixture_invalid_cfg_test_in_out_of_line_module_and_subnodes_caught() {
    let ws = FixtureWorkspace::new("out-of-line-cfg-test");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/sample\"]\n",
    );
    ws.write_file(
        "crates/sample/Cargo.toml",
        "[package]\nname = \"sample\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    ws.write_file(
        "crates/sample/src/main.rs",
        "mod sub;\n\n#[cfg(test)]\nfn illegal_root_fn() {}\n\nfn main() {\n    sub::live();\n}\n",
    );
    ws.write_file(
        "crates/sample/src/sub.rs",
        "#[cfg(test)]\nfn illegal_sub_fn() {}\n\nstruct Pair {\n    a: u32,\n    #[cfg(test)]\n    b: u32,\n}\n\nfn with_generics<#[cfg(test)] T>(value: u32) -> u32 {\n    value\n}\n\nfn with_param(\n    #[cfg(test)] extra: u32,\n    base: u32,\n) -> u32 {\n    let pair = Pair {\n        a: base,\n        #[cfg(test)]\n        b: extra,\n    };\n    let Pair {\n        a,\n        #[cfg(test)]\n        b: _,\n    } = pair;\n    a\n}\n\npub fn live() {}\n",
    );

    let verdict = ws.run();
    let Ok(ReachabilityVerdict::Violations(violations)) = verdict else {
        panic!("expected InvalidCfgTestPlacement violations, got: {verdict:?}");
    };
    assert_eq!(violations.len(), 7, "{violations:?}");
    assert!(matches!(
        &violations[0],
        MirViolation::InvalidCfgTestPlacement(cfg)
            if cfg.file.ends_with("src/main.rs")
                && cfg.item_kind == CfgTestItemKind::Fn
                && cfg.item_name.as_deref() == Some("illegal_root_fn")
    ));
    assert!(matches!(
        &violations[1],
        MirViolation::InvalidCfgTestPlacement(cfg)
            if cfg.file.ends_with("src/sub.rs")
                && cfg.item_kind == CfgTestItemKind::Fn
                && cfg.item_name.as_deref() == Some("illegal_sub_fn")
    ));
    assert!(matches!(
        &violations[2],
        MirViolation::InvalidCfgTestPlacement(cfg)
            if cfg.file.ends_with("src/sub.rs")
                && cfg.item_kind == CfgTestItemKind::Field
                && cfg.item_name.as_deref() == Some("b")
    ));
    assert!(matches!(
        &violations[3],
        MirViolation::InvalidCfgTestPlacement(cfg)
            if cfg.file.ends_with("src/sub.rs")
                && cfg.item_kind == CfgTestItemKind::GenericParam
                && cfg.item_name.as_deref() == Some("T")
    ));
    assert!(matches!(
        &violations[4],
        MirViolation::InvalidCfgTestPlacement(cfg)
            if cfg.file.ends_with("src/sub.rs")
                && cfg.item_kind == CfgTestItemKind::Param
                && cfg.item_name.as_deref() == Some("extra")
    ));
    assert!(matches!(
        &violations[5],
        MirViolation::InvalidCfgTestPlacement(cfg)
            if cfg.file.ends_with("src/sub.rs")
                && cfg.item_kind == CfgTestItemKind::StructExprField
                && cfg.item_name.as_deref() == Some("b")
    ));
    assert!(matches!(
        &violations[6],
        MirViolation::InvalidCfgTestPlacement(cfg)
            if cfg.file.ends_with("src/sub.rs")
                && cfg.item_kind == CfgTestItemKind::PatternField
                && cfg.item_name.as_deref() == Some("b")
    ));
}
