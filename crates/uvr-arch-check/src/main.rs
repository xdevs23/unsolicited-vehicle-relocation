// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod error;
mod manifest;
mod rules;
#[cfg(test)]
mod tests;

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use error::{ArchCheckError, ArgError};
use rules::lock_ban::TEMPORARY_LOCK_MIGRATION_ALLOWLIST;
use rules::{CheckConfig, CheckVerdict, check_workspace};

fn parse_args<I>(args: I) -> Result<CheckConfig, ArchCheckError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter();
    let mut manifest_path = None;
    let mut offline = false;
    let mut locked = false;

    while let Some(arg) = iter.next() {
        if arg == "--offline" {
            offline = true;
        } else if arg == "--locked" {
            locked = true;
        } else if arg == "--manifest-path" {
            let value = iter.next().ok_or(ArchCheckError::InvalidArgs {
                reason: ArgError::MissingManifestPath,
            })?;
            manifest_path = Some(PathBuf::from(value));
        } else {
            return Err(ArchCheckError::InvalidArgs {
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
        lock_migration_allowlist: TEMPORARY_LOCK_MIGRATION_ALLOWLIST,
    })
}

fn run<I>(args: I) -> ExitCode
where
    I: IntoIterator<Item = OsString>,
{
    let config = match parse_args(args) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("uvr-arch-check: {err}");
            return ExitCode::from(2);
        }
    };

    match check_workspace(&config) {
        Ok(CheckVerdict::Pass) => ExitCode::SUCCESS,
        Ok(CheckVerdict::Violations(violations)) => {
            for violation in &violations {
                eprintln!("violation: {violation}");
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("uvr-arch-check: {err}");
            ExitCode::from(2)
        }
    }
}

fn main() -> ExitCode {
    run(env::args_os().skip(1))
}
