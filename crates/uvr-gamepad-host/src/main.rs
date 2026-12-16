// SPDX-License-Identifier: MIT
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::PathBuf;
use std::process::ExitCode;

use controller_core::cli::{CliError, next_value, split_flag};
use controller_core::sys::{is_open_fd, vsock_listen, write_and_close_fd};
use controller_core::{
    HostConfig, InotifyWatcher, MAX_OUTBOUND_BYTES, MAX_PENDING_CLIENTS, SignalWatcher,
    accept_authenticated_client, create_token_file, open_vm_dir_watch, read_token_file,
    serve_host_session,
};

const PROGRAM_NAME: &str = "uvr-gamepad-host";

enum TokenSource {
    Read(PathBuf),
    Create(PathBuf),
}

struct HostArgs {
    token_source: TokenSource,
    vm_dir: Option<PathBuf>,
    port_fd: Option<RawFd>,
}

fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<HostArgs, CliError> {
    let mut iter = args.into_iter().skip(1);

    let mut token_file: Option<PathBuf> = None;
    let mut create_token: Option<PathBuf> = None;
    let mut vm_dir: Option<PathBuf> = None;
    let mut port_fd: Option<RawFd> = None;

    while let Some(arg) = iter.next() {
        let Some((flag, inline)) = split_flag(&arg) else {
            return Err(CliError::UnexpectedArgument(arg));
        };
        match flag.as_str() {
            "--token-file" => {
                let val = next_value(inline, &mut iter, "--token-file")?;
                token_file = Some(PathBuf::from(val));
            }
            "--create-token-file" => {
                let val = next_value(inline, &mut iter, "--create-token-file")?;
                create_token = Some(PathBuf::from(val));
            }
            "--vm-dir" => {
                let val = next_value(inline, &mut iter, "--vm-dir")?;
                vm_dir = Some(PathBuf::from(val));
            }
            "--port-fd" => {
                let val = next_value(inline, &mut iter, "--port-fd")?;
                let text = val.to_str().ok_or(CliError::InvalidUtf8("--port-fd"))?;
                let parsed = text.parse::<RawFd>().map_err(|_| CliError::InvalidValue {
                    flag: "--port-fd",
                    detail: "must be an integer descriptor",
                })?;
                if parsed < 3 {
                    return Err(CliError::ReservedDescriptor {
                        flag: "--port-fd",
                        fd: parsed,
                    });
                }
                port_fd = Some(parsed);
            }
            _ => {
                return Err(CliError::UnknownOption(flag));
            }
        }
    }

    let token_source = match (token_file, create_token) {
        (Some(path), None) => TokenSource::Read(path),
        (None, Some(path)) => TokenSource::Create(path),
        (Some(_), Some(_)) => {
            return Err(CliError::ConflictingOptions(
                "--token-file",
                "--create-token-file",
            ));
        }
        (None, None) => {
            return Err(CliError::MissingOneOf(
                "--token-file",
                "--create-token-file",
            ));
        }
    };

    Ok(HostArgs {
        token_source,
        vm_dir,
        port_fd,
    })
}

fn claim_inherited_port_fd(raw: RawFd) -> Result<OwnedFd, CliError> {
    if raw < 3 {
        return Err(CliError::ReservedDescriptor {
            flag: "--port-fd",
            fd: raw,
        });
    }
    if !is_open_fd(raw) {
        return Err(CliError::ClosedDescriptor {
            flag: "--port-fd",
            fd: raw,
        });
    }
    // SAFETY: Claimed once at process startup before opening internal descriptors; raw >= 3 excludes stdin/stdout/stderr, caller transfers exclusive ownership of the inherited --port-fd via CLI, and is_open_fd verified it is valid.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

fn run_host(args: &HostArgs, port_fd: Option<OwnedFd>) -> ExitCode {
    let mut created_token: Option<PathBuf> = None;
    let token = match &args.token_source {
        TokenSource::Create(path) => match create_token_file(path) {
            Ok(tok) => {
                created_token = Some(path.clone());
                tok
            }
            Err(err) => {
                eprintln!("{PROGRAM_NAME}: {err}");
                return ExitCode::FAILURE;
            }
        },
        TokenSource::Read(path) => match read_token_file(path) {
            Ok(tok) => tok,
            Err(err) => {
                eprintln!("{PROGRAM_NAME}: {err}");
                return ExitCode::FAILURE;
            }
        },
    };

    let mut port_announced = false;
    let exit_code = run_with_token(args, &token, port_fd, &mut port_announced);

    if !port_announced
        && let Some(path) = created_token
        && let Err(err) = fs::remove_file(&path)
        && err.kind() != io::ErrorKind::NotFound
    {
        eprintln!(
            "{PROGRAM_NAME}: failed to remove token file {}: {err}",
            path.display()
        );
    }

    exit_code
}

fn run_with_token(
    args: &HostArgs,
    token: &[u8; controller_core::TOKEN_LENGTH],
    port_fd: Option<OwnedFd>,
    port_announced: &mut bool,
) -> ExitCode {
    let stop_signal = match SignalWatcher::new() {
        Ok(sig) => sig,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: signal setup failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vm_dir_watch = if let Some(ref vm_dir) = args.vm_dir {
        match open_vm_dir_watch(vm_dir) {
            Ok(Some(watch)) => Some(watch),
            Ok(None) => return ExitCode::SUCCESS,
            Err(err) => {
                eprintln!(
                    "{PROGRAM_NAME}: unable to watch {}: {err}",
                    vm_dir.display()
                );
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let (server_fd, port) = match vsock_listen() {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: vsock listen failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let port_line = format!("{port}\n");
    if let Some(fd) = port_fd {
        if let Err(err) = write_and_close_fd(fd, port_line.as_bytes()) {
            eprintln!("{PROGRAM_NAME}: failed to write port to --port-fd: {err}");
            return ExitCode::FAILURE;
        }
    } else {
        let mut stdout = io::stdout().lock();
        if let Err(err) = stdout
            .write_all(port_line.as_bytes())
            .and_then(|()| stdout.flush())
        {
            eprintln!("{PROGRAM_NAME}: failed to write port to stdout: {err}");
            return ExitCode::FAILURE;
        }
    }
    *port_announced = true;

    let accepted = match accept_authenticated_client(
        server_fd.as_raw_fd(),
        token,
        vm_dir_watch.as_ref(),
        Some(&stop_signal),
        MAX_PENDING_CLIENTS,
    ) {
        Ok(Some(conn)) => conn,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: {err}");
            return ExitCode::FAILURE;
        }
    };
    drop(server_fd);

    let device_watcher = match InotifyWatcher::new() {
        Ok(w) => w,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: inotify setup failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut modules = match controller_registry::host_modules(&HostConfig::default()) {
        Ok(modules) => modules,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: {err}");
            return ExitCode::FAILURE;
        }
    };
    match serve_host_session(
        accepted,
        &mut modules,
        Some(&device_watcher),
        vm_dir_watch.as_ref(),
        Some(&stop_signal),
        MAX_OUTBOUND_BYTES,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: {err}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args = match parse_args(env::args_os()) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("{PROGRAM_NAME}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let port_fd = match args.port_fd {
        Some(raw) => match claim_inherited_port_fd(raw) {
            Ok(owned) => Some(owned),
            Err(err) => {
                eprintln!("{PROGRAM_NAME}: {err}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    run_host(&args, port_fd)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use crate::{TokenSource, parse_args};

    fn os(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn host_cli_parsing() {
        let ok = parse_args(os(&[
            "uvr-gamepad-host",
            "--create-token-file",
            "/tmp/tok",
            "--vm-dir",
            "/tmp/vm",
            "--port-fd",
            "3",
        ]));
        assert!(ok.is_ok());
        if let Ok(parsed) = ok {
            assert!(matches!(parsed.token_source, TokenSource::Create(_)));
            assert_eq!(parsed.vm_dir, Some(PathBuf::from("/tmp/vm")));
            assert_eq!(parsed.port_fd, Some(3));
        }

        assert!(parse_args(os(&["uvr-gamepad-host"])).is_err());
        assert!(
            parse_args(os(&[
                "uvr-gamepad-host",
                "--token-file",
                "/tmp/a",
                "--create-token-file",
                "/tmp/b",
            ]))
            .is_err()
        );
        for bad_fd in ["-1", "0", "1", "2"] {
            assert!(
                parse_args(os(&[
                    "uvr-gamepad-host",
                    "--token-file",
                    "/tmp/a",
                    "--port-fd",
                    bad_fd,
                ]))
                .is_err()
            );
        }
        assert!(
            parse_args(os(&[
                "uvr-gamepad-host",
                "--token-file",
                "/tmp/a",
                "--dev-root=/tmp/dev",
            ]))
            .is_err()
        );
        assert!(
            parse_args(os(&[
                "uvr-gamepad-host",
                "--token-file",
                "/tmp/a",
                "--sys-root=/tmp/sys",
            ]))
            .is_err()
        );
    }
}
