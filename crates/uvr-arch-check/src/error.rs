// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;
use std::path::PathBuf;

#[derive(Debug, PartialEq, Eq)]
pub enum ArgError {
    MissingManifestPath,
    UnexpectedArg { argument: String },
}

impl fmt::Display for ArgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingManifestPath => f.write_str("expected a path after --manifest-path"),
            Self::UnexpectedArg { argument } => {
                write!(f, "unexpected command-line argument {argument}")
            }
        }
    }
}

impl Error for ArgError {}

#[derive(Debug)]
pub enum ArchCheckError {
    InvalidArgs {
        reason: ArgError,
    },
    ReadManifest {
        path: PathBuf,
        source: io::Error,
    },
    ReadDirectory {
        path: PathBuf,
        source: io::Error,
    },
    ReadSource {
        path: PathBuf,
        source: io::Error,
    },
    ParseManifest {
        path: PathBuf,
        source: toml::de::Error,
    },
    LoadCargoMetadata {
        source: cargo_metadata::Error,
    },
    MissingWorkspaceSection {
        path: PathBuf,
    },
    MissingManifestParent {
        path: PathBuf,
    },
    NonUtf8Path {
        path: PathBuf,
    },
    MissingResolveGraph,
}

impl fmt::Display for ArchCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgs { reason } => write!(f, "invalid arguments: {reason}"),
            Self::ReadManifest { path, source } => {
                write!(f, "failed to read manifest {}: {source}", path.display())
            }
            Self::ReadDirectory { path, source } => {
                write!(f, "failed to read directory {}: {source}", path.display())
            }
            Self::ReadSource { path, source } => {
                write!(f, "failed to read source file {}: {source}", path.display())
            }
            Self::ParseManifest { path, source } => {
                write!(f, "failed to parse manifest {}: {source}", path.display())
            }
            Self::LoadCargoMetadata { source } => {
                write!(f, "failed to load cargo metadata: {source}")
            }
            Self::MissingWorkspaceSection { path } => {
                write!(f, "manifest {} is missing [workspace]", path.display())
            }
            Self::MissingManifestParent { path } => {
                write!(
                    f,
                    "manifest path {} has no parent directory",
                    path.display()
                )
            }
            Self::NonUtf8Path { path } => {
                write!(f, "non-UTF-8 path encountered: {}", path.display())
            }
            Self::MissingResolveGraph => {
                f.write_str("cargo metadata output did not include a dependency resolve graph")
            }
        }
    }
}

impl Error for ArchCheckError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidArgs { reason } => Some(reason),
            Self::ReadManifest { source, .. }
            | Self::ReadDirectory { source, .. }
            | Self::ReadSource { source, .. } => Some(source),
            Self::ParseManifest { source, .. } => Some(source),
            Self::LoadCargoMetadata { source } => Some(source),
            Self::MissingWorkspaceSection { .. }
            | Self::MissingManifestParent { .. }
            | Self::NonUtf8Path { .. }
            | Self::MissingResolveGraph => None,
        }
    }
}
