// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;
use std::path::PathBuf;

use crate::metadata::{CrateLayer, CrateRole};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataErrorKind {
    MissingUvrMetadata,
    ExpectedRegistryRole { actual: CrateRole },
    MissingWorkspaceSection,
}

#[derive(Debug)]
pub enum RegistryGenError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Toml {
        path: PathBuf,
        source: toml::de::Error,
    },
    InvalidManifestPath {
        path: PathBuf,
    },
    NonUtf8Path {
        path: PathBuf,
    },
    InvalidIdent {
        dependency: String,
    },
    DuplicateCrateIdent {
        dependency: String,
    },
    OptionalImplementationNotSupported {
        dependency: String,
    },
    TargetImplementationNotSupported {
        target: String,
        dependency: String,
    },
    MissingEnv {
        var: &'static str,
    },
    InvalidMetadata {
        path: PathBuf,
        reason: MetadataErrorKind,
    },
    LayerMismatch {
        dependency: String,
        expected: CrateLayer,
        actual: CrateLayer,
    },
}

impl fmt::Display for RegistryGenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "failed to access {}: {source}", path.display())
            }
            Self::Toml { path, source } => {
                write!(f, "failed to parse {}: {source}", path.display())
            }
            Self::InvalidManifestPath { path } => {
                write!(
                    f,
                    "manifest path {} has no parent directory",
                    path.display()
                )
            }
            Self::NonUtf8Path { path } => {
                write!(
                    f,
                    "watched manifest path {} is not valid UTF-8",
                    path.display()
                )
            }
            Self::InvalidIdent { dependency } => {
                write!(
                    f,
                    "dependency {dependency} does not map to a valid Rust crate identifier"
                )
            }
            Self::DuplicateCrateIdent { dependency } => {
                write!(
                    f,
                    "dependency {dependency} collides with an existing Rust crate identifier"
                )
            }
            Self::OptionalImplementationNotSupported { dependency } => {
                write!(
                    f,
                    "optional implementation dependency {dependency} is not supported in layer registries"
                )
            }
            Self::TargetImplementationNotSupported { target, dependency } => {
                write!(
                    f,
                    "target-scoped implementation dependency {dependency} under target \"{target}\" is not supported in layer registries"
                )
            }
            Self::MissingEnv { var } => {
                write!(f, "required build environment variable {var} is not set")
            }
            Self::InvalidMetadata { path, reason } => match reason {
                MetadataErrorKind::MissingUvrMetadata => {
                    write!(
                        f,
                        "manifest {} is missing [package.metadata.uvr]",
                        path.display()
                    )
                }
                MetadataErrorKind::ExpectedRegistryRole { actual } => {
                    write!(
                        f,
                        "manifest {} must declare role = \"registry\", found role = \"{actual}\"",
                        path.display()
                    )
                }
                MetadataErrorKind::MissingWorkspaceSection => {
                    write!(
                        f,
                        "could not locate workspace [workspace] manifest for {}",
                        path.display()
                    )
                }
            },
            Self::LayerMismatch {
                dependency,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "implementation dependency {dependency} belongs to layer \"{actual}\", expected \"{expected}\""
                )
            }
        }
    }
}

impl Error for RegistryGenError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Toml { source, .. } => Some(source),
            Self::InvalidManifestPath { .. }
            | Self::NonUtf8Path { .. }
            | Self::InvalidIdent { .. }
            | Self::DuplicateCrateIdent { .. }
            | Self::OptionalImplementationNotSupported { .. }
            | Self::TargetImplementationNotSupported { .. }
            | Self::MissingEnv { .. }
            | Self::InvalidMetadata { .. }
            | Self::LayerMismatch { .. } => None,
        }
    }
}
