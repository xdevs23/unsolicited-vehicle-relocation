// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

pub mod closure;
pub mod error;
pub mod parser;
pub mod staging;
mod tables;

#[cfg(test)]
mod tests;

pub use closure::{
    AnalyzedImage, ImportClosureReport, ImportResolution, ResolvedImport, analyze_title_directory,
};
pub use error::PeError;
pub use parser::{
    DataDirectory, ExceptionDirectoryInfo, ExportSymbol, ImportDescriptor, ImportSymbol, PeHeader,
    PeImage, RelocationBlock, RelocationEntry, SectionHeader, TlsDirectoryInfo,
};
pub use staging::{PreparedExecutionRoot, prepare_execution_root};
