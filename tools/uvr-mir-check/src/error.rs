// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;
use std::path::PathBuf;
use std::process::ExitStatus;

use crate::facts::ExpectedTarget;

#[derive(Debug, PartialEq, Eq)]
pub enum ArgError {
    MissingValue { flag: &'static str },
    UnexpectedArg { argument: String },
}

impl fmt::Display for ArgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingValue { flag } => write!(f, "expected a value after {flag}"),
            Self::UnexpectedArg { argument } => {
                write!(f, "unexpected command-line argument {argument}")
            }
        }
    }
}

impl Error for ArgError {}

#[derive(Debug)]
pub enum MirCheckError {
    InvalidArgs {
        reason: ArgError,
    },
    CreateDir {
        path: PathBuf,
        source: io::Error,
    },
    ReadDir {
        path: PathBuf,
        source: io::Error,
    },
    ReadFile {
        path: PathBuf,
        source: io::Error,
    },
    LocateCurrentExe {
        source: io::Error,
    },
    DriverNotFound {
        path: PathBuf,
    },
    SpawnCargo {
        command: &'static str,
        source: io::Error,
    },
    CargoCommandFailed {
        command: &'static str,
        status: ExitStatus,
    },
    ParseCargoMetadata {
        source: serde_json::Error,
    },
    ParseFactJson {
        path: PathBuf,
        source: serde_json::Error,
    },
    NoFactsCollected,
    MissingCrateFacts {
        missing: Vec<ExpectedTarget>,
    },
}

impl fmt::Display for MirCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgs { reason } => write!(f, "invalid arguments: {reason}"),
            Self::CreateDir { path, source } => {
                write!(f, "failed to create directory {}: {source}", path.display())
            }
            Self::ReadDir { path, source } => {
                write!(f, "failed to read directory {}: {source}", path.display())
            }
            Self::ReadFile { path, source } => {
                write!(f, "failed to read file {}: {source}", path.display())
            }
            Self::LocateCurrentExe { source } => {
                write!(f, "failed to locate current executable: {source}")
            }
            Self::DriverNotFound { path } => {
                write!(f, "uvr-mir-driver binary not found at {}", path.display())
            }
            Self::SpawnCargo { command, source } => {
                write!(f, "failed to spawn cargo {command}: {source}")
            }
            Self::CargoCommandFailed { command, status } => {
                write!(f, "cargo {command} exited with {status}")
            }
            Self::ParseCargoMetadata { source } => {
                write!(f, "failed to parse cargo metadata JSON: {source}")
            }
            Self::ParseFactJson { path, source } => {
                write!(f, "corrupt MIR fact file {}: {source}", path.display())
            }
            Self::NoFactsCollected => {
                f.write_str("no MIR fact files were emitted during cargo check")
            }
            Self::MissingCrateFacts { missing } => {
                let labels: Vec<String> = missing.iter().map(ToString::to_string).collect();
                write!(
                    f,
                    "missing MIR fact files for workspace targets: {}",
                    labels.join(", ")
                )
            }
        }
    }
}

impl Error for MirCheckError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidArgs { reason } => Some(reason),
            Self::CreateDir { source, .. }
            | Self::ReadDir { source, .. }
            | Self::ReadFile { source, .. }
            | Self::LocateCurrentExe { source }
            | Self::SpawnCargo { source, .. } => Some(source),
            Self::ParseCargoMetadata { source } | Self::ParseFactJson { source, .. } => {
                Some(source)
            }
            Self::DriverNotFound { .. }
            | Self::CargoCommandFailed { .. }
            | Self::NoFactsCollected
            | Self::MissingCrateFacts { .. } => None,
        }
    }
}
