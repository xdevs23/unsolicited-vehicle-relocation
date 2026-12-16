// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use controller_core::cli::{CliError, next_value, split_flag};
use controller_core::sys::{VMADDR_CID_HOST, is_disconnect_error, vsock_connect};
use controller_core::{
    CoreError, GuestConfig, MAX_OUTBOUND_BYTES, SignalWatcher, read_token_file, serve_guest_session,
};

const PROGRAM_NAME: &str = "uvr-gamepad-guest";

struct GuestArgs {
    port: u32,
    cid: u32,
    token_file: PathBuf,
}

fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<GuestArgs, CliError> {
    let mut iter = args.into_iter().skip(1);

    let mut port: Option<u32> = None;
    let mut cid: u32 = VMADDR_CID_HOST;
    let mut token_file: Option<PathBuf> = None;

    while let Some(arg) = iter.next() {
        let Some((flag, inline)) = split_flag(&arg) else {
            return Err(CliError::UnexpectedArgument(arg));
        };
        match flag.as_str() {
            "--port" => {
                let val = next_value(inline, &mut iter, "--port")?;
                let text = val.to_str().ok_or(CliError::InvalidUtf8("--port"))?;
                port = Some(text.parse::<u32>().map_err(|_| CliError::InvalidValue {
                    flag: "--port",
                    detail: "must be an unsigned 32-bit integer",
                })?);
            }
            "--cid" => {
                let val = next_value(inline, &mut iter, "--cid")?;
                let text = val.to_str().ok_or(CliError::InvalidUtf8("--cid"))?;
                cid = text.parse::<u32>().map_err(|_| CliError::InvalidValue {
                    flag: "--cid",
                    detail: "must be an unsigned 32-bit integer",
                })?;
            }
            "--token-file" => {
                let val = next_value(inline, &mut iter, "--token-file")?;
                token_file = Some(PathBuf::from(val));
            }
            _ => {
                return Err(CliError::UnknownOption(flag));
            }
        }
    }

    let Some(port) = port else {
        return Err(CliError::MissingRequired("--port"));
    };
    let Some(token_file) = token_file else {
        return Err(CliError::MissingRequired("--token-file"));
    };

    Ok(GuestArgs {
        port,
        cid,
        token_file,
    })
}

fn main() -> ExitCode {
    let args = match parse_args(env::args_os()) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let token = match read_token_file(&args.token_file) {
        Ok(tok) => tok,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let stop_signal = match SignalWatcher::new() {
        Ok(sig) => sig,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: signal setup failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let conn = match vsock_connect(args.cid, args.port, Some(&stop_signal)) {
        Ok(Some(fd)) => fd,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: vsock connect failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut modules = match controller_registry::guest_modules(&GuestConfig::default()) {
        Ok(modules) => modules,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: {err}");
            return ExitCode::FAILURE;
        }
    };
    match serve_guest_session(
        &conn,
        &token,
        &mut modules,
        Some(&stop_signal),
        MAX_OUTBOUND_BYTES,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(CoreError::Io { ref source, .. }) if is_disconnect_error(source) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use controller_core::sys::VMADDR_CID_HOST;

    use crate::parse_args;

    fn os(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn guest_cli_parsing() {
        let ok = parse_args(os(&[
            "uvr-gamepad-guest",
            "--port",
            "4242",
            "--token-file",
            "/run/token",
        ]));
        assert!(ok.is_ok());
        if let Ok(parsed) = ok {
            assert_eq!(parsed.port, 4242);
            assert_eq!(parsed.cid, VMADDR_CID_HOST);
            assert_eq!(parsed.token_file, PathBuf::from("/run/token"));
        }

        let with_cid = parse_args(os(&[
            "uvr-gamepad-guest",
            "--port=7",
            "--cid=9",
            "--token-file=/run/token",
        ]));
        assert!(with_cid.is_ok());
        if let Ok(parsed) = with_cid {
            assert_eq!(parsed.port, 7);
            assert_eq!(parsed.cid, 9);
        }

        assert!(parse_args(os(&["uvr-gamepad-guest", "--port", "4242"])).is_err());
        assert!(parse_args(os(&["uvr-gamepad-guest", "--token-file", "/run/token"])).is_err());
        assert!(
            parse_args(os(&[
                "uvr-gamepad-guest",
                "--port=7",
                "--token-file=/run/token",
                "--dev-root=/tmp/dev",
            ]))
            .is_err()
        );
    }
}
