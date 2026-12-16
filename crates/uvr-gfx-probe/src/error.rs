// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;
use std::num::ParseIntError;
use std::path::PathBuf;

use uvr_gfx_core::GfxError;
use uvr_registry_core::RegistryError;
use wayland_client::globals::{BindError, GlobalError};
use wayland_client::{ConnectError, DispatchError};

#[derive(Debug)]
pub enum ArgErrorKind {
    UnknownFlag {
        flag: String,
    },
    MissingValue {
        flag: &'static str,
    },
    InvalidNumber {
        flag: &'static str,
        source: ParseIntError,
    },
    InvalidUuid {
        value: String,
    },
    MissingPairedFlag {
        present: &'static str,
        missing: &'static str,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GplProbeInvariantKind {
    UnexpectedCacheHit,
    MissingCacheHit,
    LibraryNotReused,
    HandleMismatch,
    Tier2NotPromoted,
}

impl fmt::Display for GplProbeInvariantKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::UnexpectedCacheHit => "first shader resolution unexpectedly reported cache hit",
            Self::MissingCacheHit => "repeat shader resolution failed to hit pipeline cache",
            Self::LibraryNotReused => {
                "second GPL permutation did not reuse pre-raster and fragment-shader libraries"
            }
            Self::HandleMismatch => {
                "repeat resolution returned a different pipeline handle than the cached entry"
            }
            Self::Tier2NotPromoted => {
                "hot graphics pipeline was not promoted to tier 2 after flush"
            }
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaylandHandleKind {
    Display,
    Surface,
}

impl fmt::Display for WaylandHandleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Display => f.write_str("wl_display"),
            Self::Surface => f.write_str("wl_surface"),
        }
    }
}

#[derive(Debug)]
pub enum WaylandError {
    Connect(ConnectError),
    Global(GlobalError),
    Bind(BindError),
    Dispatch(DispatchError),
    ConfigureNotReceived,
    MissingHandle(WaylandHandleKind),
}

#[derive(Debug)]
pub enum ProbeCliError {
    Args(ArgErrorKind),
    ReadFile { path: PathBuf, source: io::Error },
    Registry(RegistryError),
    Graphics(GfxError),
    Wayland(WaylandError),
    GplInvariant(GplProbeInvariantKind),
    BackendUnavailable { name: &'static str },
}

impl From<GfxError> for ProbeCliError {
    fn from(err: GfxError) -> Self {
        Self::Graphics(err)
    }
}

impl From<WaylandError> for ProbeCliError {
    fn from(err: WaylandError) -> Self {
        Self::Wayland(err)
    }
}

impl fmt::Display for ArgErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFlag { flag } => write!(f, "unknown argument: {flag}"),
            Self::MissingValue { flag } => write!(f, "missing value for {flag}"),
            Self::InvalidNumber { flag, source } => {
                write!(f, "invalid integer for {flag}: {source}")
            }
            Self::InvalidUuid { value } => {
                write!(
                    f,
                    "invalid device UUID `{value}`: expected 36-character canonical hex UUID"
                )
            }
            Self::MissingPairedFlag { present, missing } => {
                write!(f, "{present} requires {missing} to be specified as well")
            }
        }
    }
}

impl fmt::Display for WaylandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Connect(err) => write!(f, "failed to connect to wayland display: {err}"),
            Self::Global(err) => write!(f, "failed to enumerate wayland globals: {err}"),
            Self::Bind(err) => write!(f, "failed to bind wayland global: {err}"),
            Self::Dispatch(err) => write!(f, "wayland dispatch failed: {err}"),
            Self::ConfigureNotReceived => {
                f.write_str("wayland compositor closed before configuring surface")
            }
            Self::MissingHandle(kind) => {
                write!(f, "wayland backend returned null {kind} pointer")
            }
        }
    }
}

impl fmt::Display for ProbeCliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Args(err) => fmt::Display::fmt(err, f),
            Self::ReadFile { path, source } => {
                write!(f, "failed to read {}: {source}", path.display())
            }
            Self::Registry(err) => write!(f, "graphics backend registry error: {err}"),
            Self::Graphics(err) => fmt::Display::fmt(err, f),
            Self::Wayland(err) => fmt::Display::fmt(err, f),
            Self::GplInvariant(kind) => write!(f, "GPL probe invariant failed: {kind}"),
            Self::BackendUnavailable { name } => {
                write!(f, "graphics backend `{name}` reports loader unavailable")
            }
        }
    }
}

impl Error for ProbeCliError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Args(ArgErrorKind::InvalidNumber { source, .. }) => Some(source),
            Self::ReadFile { source, .. } => Some(source),
            Self::Args(_)
            | Self::BackendUnavailable { .. }
            | Self::GplInvariant(_)
            | Self::Wayland(WaylandError::ConfigureNotReceived | WaylandError::MissingHandle(_)) => {
                None
            }
            Self::Registry(err) => Some(err),
            Self::Graphics(err) => Some(err),
            Self::Wayland(WaylandError::Connect(err)) => Some(err),
            Self::Wayland(WaylandError::Global(err)) => Some(err),
            Self::Wayland(WaylandError::Bind(err)) => Some(err),
            Self::Wayland(WaylandError::Dispatch(err)) => Some(err),
        }
    }
}
