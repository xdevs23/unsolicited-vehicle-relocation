// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod common;

use std::ffi::OsString;
use std::process::ExitCode;

use common::FixtureWorkspace;
use uvr_mir_check::cli::run;
use uvr_mir_check::facts::SymbolKey;
use uvr_mir_check::reachability::{MirViolation, ReachabilityVerdict};

#[test]
fn fixture_test_only_helper_fails_with_exact_violation() {
    let ws = FixtureWorkspace::new("test-only");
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
        "fn production_work() -> u32 {\n    42\n}\n\nfn test_only_helper() -> u32 {\n    7\n}\n\nfn main() {\n    assert_eq!(production_work(), 42);\n}\n\n#[cfg(test)]\nmod tests {\n    use crate::{production_work, test_only_helper};\n\n    #[test]\n    fn calls_test_only() {\n        assert_eq!(production_work() + test_only_helper(), 49);\n    }\n}\n",
    );

    let verdict = ws.run();
    let Ok(ReachabilityVerdict::Violations(violations)) = verdict else {
        panic!("expected TestOnly violation, got: {verdict:?}");
    };
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(matches!(
        &violations[0],
        MirViolation::TestOnlyFunction {
            package_name,
            function,
            ..
        } if package_name == "sample"
            && *function == SymbolKey {
                crate_name: String::from("sample"),
                def_path: String::from("::test_only_helper"),
            }
    ));
    assert_eq!(
        run([
            OsString::from("--manifest-path"),
            ws.manifest_path().into_os_string(),
            OsString::from("--offline"),
        ]),
        ExitCode::from(1)
    );
}

#[test]
fn fixture_private_extern_c_fn_is_caught_as_test_only() {
    let ws = FixtureWorkspace::new("private-extern-c");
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
        "extern \"C\" fn sneaked() -> u32 {\n    77\n}\n\nfn main() {}\n\n#[cfg(test)]\nmod tests {\n    use crate::sneaked;\n\n    #[test]\n    fn calls_sneaked() {\n        assert_eq!(sneaked(), 77);\n    }\n}\n",
    );

    let verdict = ws.run();
    let Ok(ReachabilityVerdict::Violations(violations)) = verdict else {
        panic!("expected private extern C violation, got: {verdict:?}");
    };
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(matches!(
        &violations[0],
        MirViolation::TestOnlyFunction {
            package_name,
            function,
            ..
        } if package_name == "sample"
            && *function == SymbolKey {
                crate_name: String::from("sample"),
                def_path: String::from("::sneaked"),
            }
    ));
}

#[test]
fn fixture_dyn_trait_dispatch_and_default_method_count_as_reachable() {
    let ws = FixtureWorkspace::new("dyn-dispatch");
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
        "trait Greeter {\n    fn greet(&self) -> u32;\n    fn greet_default(&self) -> u32 {\n        self.greet() + 1\n    }\n}\n\nstruct RealGreeter;\n\nimpl Greeter for RealGreeter {\n    fn greet(&self) -> u32 {\n        123\n    }\n}\n\nfn make_greeter() -> Box<dyn Greeter> {\n    Box::new(RealGreeter)\n}\n\nfn main() {\n    let greeter = make_greeter();\n    assert_eq!(greeter.greet_default(), 124);\n}\n\n#[cfg(test)]\nmod tests {\n    use crate::{Greeter, RealGreeter};\n\n    #[test]\n    fn calls_greet_and_default_directly() {\n        assert_eq!(RealGreeter.greet(), 123);\n        assert_eq!(RealGreeter.greet_default(), 124);\n    }\n}\n",
    );

    let verdict = ws.run();
    assert_eq!(verdict.ok(), Some(ReachabilityVerdict::Pass));
}

#[test]
fn fixture_generic_trait_call_and_ffi_root_count_as_reachable() {
    let ws = FixtureWorkspace::new("generic-ffi");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/sample\"]\n",
    );
    ws.write_file(
        "crates/sample/Cargo.toml",
        "[package]\nname = \"sample\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[lib]\ncrate-type = [\"cdylib\", \"rlib\"]\n",
    );
    ws.write_file(
        "crates/sample/src/lib.rs",
        "trait Worker {\n    fn work(&self) -> u32;\n}\n\nstruct ConcreteWorker;\n\nimpl Worker for ConcreteWorker {\n    fn work(&self) -> u32 {\n        99\n    }\n}\n\nfn run<T: Worker>(worker: T) -> u32 {\n    worker.work()\n}\n\n#[unsafe(no_mangle)]\npub extern \"C\" fn abi_entry() -> u32 {\n    run(ConcreteWorker)\n}\n\n#[cfg(test)]\nmod tests {\n    use crate::{ConcreteWorker, Worker, abi_entry, run};\n\n    #[test]\n    fn exercises_worker_and_abi_entry() {\n        assert_eq!(ConcreteWorker.work(), 99);\n        assert_eq!(run(ConcreteWorker), 99);\n        assert_eq!(abi_entry(), 99);\n    }\n}\n",
    );

    let verdict = ws.run();
    assert_eq!(verdict.ok(), Some(ReachabilityVerdict::Pass));
}

#[test]
fn fixture_standalone_lib_flags_private_test_only_and_allows_pub_contract() {
    let ws = FixtureWorkspace::new("standalone-lib");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/contract\"]\n",
    );
    ws.write_file(
        "crates/contract/Cargo.toml",
        "[package]\nname = \"contract\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    ws.write_file(
        "crates/contract/src/lib.rs",
        "pub fn public_contract_api() -> u32 {\n    1\n}\n\nfn private_test_only() -> u32 {\n    2\n}\n\n#[cfg(test)]\nmod tests {\n    use crate::{private_test_only, public_contract_api};\n\n    #[test]\n    fn calls_both() {\n        assert_eq!(public_contract_api() + private_test_only(), 3);\n    }\n}\n",
    );

    let verdict = ws.run();
    let Ok(ReachabilityVerdict::Violations(violations)) = verdict else {
        panic!("expected private TestOnly violation, got: {verdict:?}");
    };
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(matches!(
        &violations[0],
        MirViolation::TestOnlyFunction {
            package_name,
            function,
            ..
        } if package_name == "contract"
            && *function == SymbolKey {
                crate_name: String::from("contract"),
                def_path: String::from("::private_test_only"),
            }
    ));
}

#[test]
fn fixture_composition_linked_lib_flags_pub_test_only_and_tracks_drop_and_used_static() {
    let ws = FixtureWorkspace::new("comp-linked");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/corelib\", \"crates/app\"]\n",
    );
    ws.write_file(
        "crates/corelib/Cargo.toml",
        "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    ws.write_file(
        "crates/corelib/src/lib.rs",
        "pub struct Guard;\n\nimpl Drop for Guard {\n    fn drop(&mut self) {\n        on_drop();\n    }\n}\n\nfn on_drop() {}\n\nfn static_target() -> u32 {\n    5\n}\n\n#[used]\nstatic ENTRY: fn() -> u32 = static_target;\n\npub fn live_api() -> u32 {\n    drop(Guard);\n    Some(1u32).map(|x| x + 1).unwrap_or(0)\n}\n\npub fn pub_test_only() -> u32 {\n    99\n}\n\n#[cfg(test)]\nmod tests {\n    use crate::{Guard, live_api, on_drop, pub_test_only, static_target};\n\n    #[test]\n    fn calls_everything() {\n        drop(Guard);\n        on_drop();\n        assert_eq!(live_api() + static_target() + pub_test_only(), 106);\n    }\n}\n",
    );
    ws.write_file(
        "crates/app/Cargo.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\ncorelib = { path = \"../corelib\" }\n",
    );
    ws.write_file(
        "crates/app/src/main.rs",
        "fn main() {\n    assert_eq!(corelib::live_api(), 2);\n}\n",
    );

    let verdict = ws.run();
    let Ok(ReachabilityVerdict::Violations(violations)) = verdict else {
        panic!("expected pub_test_only violation, got: {verdict:?}");
    };
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(matches!(
        &violations[0],
        MirViolation::TestOnlyFunction {
            package_name,
            function,
            ..
        } if package_name == "corelib"
            && *function == SymbolKey {
                crate_name: String::from("corelib"),
                def_path: String::from("::pub_test_only"),
            }
    ));
}
