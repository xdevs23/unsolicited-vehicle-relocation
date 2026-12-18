// SPDX-License-Identifier: MIT

#![forbid(unsafe_code)]

mod cli;
mod error;
mod serve;
mod server;
mod supervisor;

use std::process::ExitCode;

const FAILURE_EXIT_CODE: u8 = 125;

fn main() -> ExitCode {
    let arguments: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let invocation = match cli::parse(&arguments) {
        Ok(invocation) => invocation,
        Err(err) => {
            eprintln!("uvr-wine-wayland: {err}");
            eprintln!("{}", cli::USAGE);
            return ExitCode::from(FAILURE_EXIT_CODE);
        }
    };
    match supervisor::run(&invocation) {
        Ok(status) => ExitCode::from(supervisor::exit_code(status)),
        Err(err) => {
            eprintln!("uvr-wine-wayland: {err}");
            ExitCode::from(FAILURE_EXIT_CODE)
        }
    }
}
