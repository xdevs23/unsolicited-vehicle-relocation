// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    uvr_mir_check::cli::run(env::args_os().skip(1))
}
