// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::process::ExitCode;

use uvr_carrier_tools::generate_shim_sources;

enum ShimGenArgError {
    MissingOutDirValue,
    UnexpectedArg(String),
    MissingOutDir,
}

impl fmt::Display for ShimGenArgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOutDirValue => f.write_str("missing value for --out-dir"),
            Self::UnexpectedArg(arg) => write!(f, "unexpected argument: {arg}"),
            Self::MissingOutDir => f.write_str("missing required argument --out-dir <path>"),
        }
    }
}

fn parse_out_dir<I>(args: I) -> Result<PathBuf, ShimGenArgError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter();
    let mut out_dir = None;

    while let Some(arg) = iter.next() {
        if arg == "--out-dir" {
            let Some(value) = iter.next() else {
                return Err(ShimGenArgError::MissingOutDirValue);
            };
            out_dir = Some(PathBuf::from(value));
        } else {
            return Err(ShimGenArgError::UnexpectedArg(
                arg.to_string_lossy().into_owned(),
            ));
        }
    }

    out_dir.ok_or(ShimGenArgError::MissingOutDir)
}

fn main() -> ExitCode {
    let out_dir = match parse_out_dir(env::args_os().skip(1)) {
        Ok(dir) => dir,
        Err(msg) => {
            eprintln!("uvr-shim-gen: {msg}");
            return ExitCode::from(2);
        }
    };

    match generate_shim_sources(&out_dir) {
        Ok(generated) => {
            println!("generated_files={}", generated.files.len());
            println!("winedlloverrides={}", generated.wine_dll_overrides);
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("uvr-shim-gen: {err}");
            ExitCode::FAILURE
        }
    }
}
