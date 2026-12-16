// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::cli::{parse_args, run};
use crate::error::{ArgError, MirCheckError};
use crate::facts::ExpectedTarget;
use crate::reachability::verify_fact_coverage;
use crate::runner::{TempWorkDir, load_facts_from_dir};

#[test]
fn reports_could_not_tell_for_empty_corrupt_or_incomplete_facts() {
    let Ok(ws) = TempWorkDir::new("fixture-corrupt-facts") else {
        panic!("failed to create fixture dir");
    };
    assert!(matches!(
        load_facts_from_dir(ws.path()),
        Err(MirCheckError::NoFactsCollected)
    ));
    let bad_path = ws.path().join("bad.json");
    let written = fs::write(&bad_path, "{ not valid json");
    let Ok(()) = written else {
        panic!("failed to write {}: {written:?}", bad_path.display());
    };
    assert!(matches!(
        load_facts_from_dir(ws.path()),
        Err(MirCheckError::ParseFactJson { .. })
    ));
    let expected = BTreeSet::from([ExpectedTarget {
        package_name: String::from("missing-pkg"),
        crate_name: String::from("missing_pkg"),
        is_test: false,
    }]);
    assert!(matches!(
        verify_fact_coverage(&expected, &[]),
        Err(MirCheckError::MissingCrateFacts { missing })
            if missing == vec![ExpectedTarget {
                package_name: String::from("missing-pkg"),
                crate_name: String::from("missing_pkg"),
                is_test: false,
            }]
    ));
    assert!(matches!(
        parse_args([OsString::from("--bogus")]),
        Err(MirCheckError::InvalidArgs {
            reason: ArgError::UnexpectedArg { ref argument },
        }) if argument == "--bogus"
    ));
    assert_eq!(
        run([
            OsString::from("--manifest-path"),
            PathBuf::from("/nonexistent-uvr-mir-check/Cargo.toml").into_os_string(),
            OsString::from("--offline"),
        ]),
        ExitCode::from(2)
    );
}
