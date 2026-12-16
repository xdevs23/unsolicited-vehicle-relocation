// SPDX-License-Identifier: MIT

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::error::{ArgError, MirCheckError};
use crate::reachability::ReachabilityVerdict;
use crate::runner::check_workspace;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckConfig {
    pub manifest_path: Option<PathBuf>,
    pub offline: bool,
    pub locked: bool,
    pub driver_path: Option<PathBuf>,
    pub target_dir: Option<PathBuf>,
}

pub fn parse_args<I>(args: I) -> Result<CheckConfig, MirCheckError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter();
    let mut manifest_path = None;
    let mut offline = false;
    let mut locked = false;
    let mut driver_path = None;
    let mut target_dir = None;

    while let Some(arg) = iter.next() {
        if arg == "--offline" {
            offline = true;
        } else if arg == "--locked" {
            locked = true;
        } else if arg == "--manifest-path" {
            let value = iter.next().ok_or(MirCheckError::InvalidArgs {
                reason: ArgError::MissingValue {
                    flag: "--manifest-path",
                },
            })?;
            manifest_path = Some(PathBuf::from(value));
        } else if arg == "--driver" {
            let value = iter.next().ok_or(MirCheckError::InvalidArgs {
                reason: ArgError::MissingValue { flag: "--driver" },
            })?;
            driver_path = Some(PathBuf::from(value));
        } else if arg == "--target-dir" {
            let value = iter.next().ok_or(MirCheckError::InvalidArgs {
                reason: ArgError::MissingValue {
                    flag: "--target-dir",
                },
            })?;
            target_dir = Some(PathBuf::from(value));
        } else {
            return Err(MirCheckError::InvalidArgs {
                reason: ArgError::UnexpectedArg {
                    argument: arg.to_string_lossy().into_owned(),
                },
            });
        }
    }

    Ok(CheckConfig {
        manifest_path,
        offline,
        locked,
        driver_path,
        target_dir,
    })
}

#[must_use]
pub fn run<I>(args: I) -> ExitCode
where
    I: IntoIterator<Item = OsString>,
{
    let config = match parse_args(args) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("uvr-mir-check: {err}");
            return ExitCode::from(2);
        }
    };

    match check_workspace(&config) {
        Ok(ReachabilityVerdict::Pass) => ExitCode::SUCCESS,
        Ok(ReachabilityVerdict::Violations(violations)) => {
            for violation in &violations {
                eprintln!("violation: {violation}");
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("uvr-mir-check: {err}");
            ExitCode::from(2)
        }
    }
}
