// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;
use std::path::PathBuf;

#[derive(Debug)]
pub enum PeError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    ParseObject {
        context: &'static str,
        source: object::read::Error,
    },
    UnsupportedMachine {
        found: u16,
    },
    InvalidUtf8 {
        context: &'static str,
    },
    InvalidExceptionTableSize {
        size: u32,
    },
    InvalidTlsCallback {
        va: u64,
        image_base: u64,
    },
    UnmappedRva {
        context: &'static str,
        rva: u32,
    },
    InvalidExecutableName {
        name: String,
    },
    MissingEntryExecutable {
        path: PathBuf,
    },
    NonUtf8FileName {
        path: PathBuf,
    },
    StagingInsideGameDir {
        game_dir: PathBuf,
        staging_dir: PathBuf,
    },
}

impl fmt::Display for PeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "I/O error for {}: {source}", path.display())
            }
            Self::ParseObject { context, source } => {
                write!(f, "failed to parse PE {context}: {source}")
            }
            Self::UnsupportedMachine { found } => {
                write!(f, "unsupported PE machine 0x{found:04x} (expected AMD64)")
            }
            Self::InvalidUtf8 { context } => {
                write!(f, "invalid UTF-8 string in PE {context}")
            }
            Self::InvalidExceptionTableSize { size } => {
                write!(
                    f,
                    "invalid PE exception table size {size} (must be a multiple of 12)"
                )
            }
            Self::InvalidTlsCallback { va, image_base } => {
                write!(
                    f,
                    "invalid PE TLS callback VA 0x{va:016x} for image base 0x{image_base:016x}"
                )
            }
            Self::UnmappedRva { context, rva } => {
                write!(f, "unmapped PE RVA 0x{rva:08x} while reading {context}")
            }
            Self::InvalidExecutableName { name } => {
                write!(f, "executable name must be a plain file name, got {name:?}")
            }
            Self::MissingEntryExecutable { path } => {
                write!(f, "entry executable not found at {}", path.display())
            }
            Self::NonUtf8FileName { path } => {
                write!(f, "non-UTF-8 file name encountered at {}", path.display())
            }
            Self::StagingInsideGameDir {
                game_dir,
                staging_dir,
            } => write!(
                f,
                "staging directory {} must not overlap with game directory {}",
                staging_dir.display(),
                game_dir.display()
            ),
        }
    }
}

impl Error for PeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::ParseObject { source, .. } => Some(source),
            Self::UnsupportedMachine { .. }
            | Self::InvalidUtf8 { .. }
            | Self::InvalidExceptionTableSize { .. }
            | Self::InvalidTlsCallback { .. }
            | Self::UnmappedRva { .. }
            | Self::InvalidExecutableName { .. }
            | Self::MissingEntryExecutable { .. }
            | Self::NonUtf8FileName { .. }
            | Self::StagingInsideGameDir { .. } => None,
        }
    }
}
