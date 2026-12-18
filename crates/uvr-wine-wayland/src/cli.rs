// SPDX-License-Identifier: MIT

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

pub const USAGE: &str = "usage: uvr-wine-wayland --socket-dir <dir> -- <command> [args...]";

const SOCKET_DIR_FLAG: &str = "--socket-dir";
const COMMAND_SEPARATOR: &str = "--";

#[derive(Debug)]
pub struct Invocation {
    pub socket_dir: PathBuf,
    pub command: OsString,
    pub arguments: Vec<OsString>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CliError {
    MissingSocketDirFlag,
    MissingSocketDirValue,
    EmptySocketDir,
    RelativeSocketDir,
    MissingCommandSeparator,
    MissingCommand,
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::MissingSocketDirFlag => "expected --socket-dir <dir> before the command",
            Self::MissingSocketDirValue => "--socket-dir requires a directory",
            Self::EmptySocketDir => "--socket-dir requires a non-empty directory",
            Self::RelativeSocketDir => "--socket-dir requires an absolute directory",
            Self::MissingCommandSeparator => "expected -- before the command",
            Self::MissingCommand => "expected a command to run after --",
        })
    }
}

impl std::error::Error for CliError {}

pub fn parse(arguments: &[OsString]) -> Result<Invocation, CliError> {
    let mut remaining = arguments.iter();
    if remaining
        .next()
        .is_none_or(|argument| argument.as_os_str() != OsStr::new(SOCKET_DIR_FLAG))
    {
        return Err(CliError::MissingSocketDirFlag);
    }
    let socket_dir = remaining.next().ok_or(CliError::MissingSocketDirValue)?;
    if socket_dir.is_empty() {
        return Err(CliError::EmptySocketDir);
    }
    let socket_dir = PathBuf::from(socket_dir);
    if !socket_dir.is_absolute() {
        return Err(CliError::RelativeSocketDir);
    }
    if remaining
        .next()
        .is_none_or(|argument| argument.as_os_str() != OsStr::new(COMMAND_SEPARATOR))
    {
        return Err(CliError::MissingCommandSeparator);
    }
    let command = remaining.next().ok_or(CliError::MissingCommand)?;
    Ok(Invocation {
        socket_dir,
        command: command.clone(),
        arguments: remaining.cloned().collect(),
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{CliError, parse};

    fn os_args(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn rejects_relative_socket_dir() {
        let args = os_args(&["--socket-dir", "relative/wayland", "--", "true"]);
        assert_eq!(parse(&args).err(), Some(CliError::RelativeSocketDir));
    }

    #[test]
    fn accepts_absolute_socket_dir() {
        let args = os_args(&["--socket-dir", "/tmp/uvr-wayland", "--", "true", "arg1"]);
        let invocation = parse(&args);
        assert!(invocation.is_ok());
        if let Ok(invocation) = invocation {
            assert_eq!(invocation.socket_dir, PathBuf::from("/tmp/uvr-wayland"));
            assert_eq!(invocation.command, OsString::from("true"));
            assert_eq!(invocation.arguments, vec![OsString::from("arg1")]);
        }
    }
}
