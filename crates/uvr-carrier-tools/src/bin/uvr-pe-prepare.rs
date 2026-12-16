// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::process::ExitCode;

use uvr_bridge_abi::{CONSOLE_SHIM_MANIFEST, wine_dll_overrides};
use uvr_pe::{PeError, analyze_title_directory, prepare_execution_root};

fn report_pe_error(err: &PeError) {
    if let Some(source) = err.source() {
        eprintln!("uvr-pe-prepare: {err} (cause: {source})");
    } else {
        eprintln!("uvr-pe-prepare: {err}");
    }
}

struct PrepareArgs {
    game_dir: PathBuf,
    exe_name: String,
    shim_dir: Option<PathBuf>,
    staging_dir: Option<PathBuf>,
}

enum CliParseError {
    MissingValue(&'static str),
    InvalidUtf8(&'static str),
    UnexpectedArg(String),
    MissingRequired(&'static str),
    IncompleteStagingArgs,
}

impl fmt::Display for CliParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingValue(flag) => write!(f, "missing value for {flag}"),
            Self::InvalidUtf8(flag) => write!(f, "non-UTF-8 value for {flag}"),
            Self::UnexpectedArg(arg) => write!(f, "unexpected argument {arg}"),
            Self::MissingRequired(flag) => write!(f, "missing required argument {flag}"),
            Self::IncompleteStagingArgs => {
                f.write_str("--shim-dir and --staging-dir must be provided together")
            }
        }
    }
}

fn parse_args<I>(args: I) -> Result<PrepareArgs, CliParseError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter();
    let mut game_dir = None;
    let mut exe_name = None;
    let mut shim_dir = None;
    let mut staging_dir = None;

    while let Some(arg) = iter.next() {
        if arg == "--game-dir" {
            let val = iter
                .next()
                .ok_or(CliParseError::MissingValue("--game-dir"))?;
            game_dir = Some(PathBuf::from(val));
        } else if arg == "--exe" {
            let val = iter.next().ok_or(CliParseError::MissingValue("--exe"))?;
            let text = val
                .into_string()
                .map_err(|_| CliParseError::InvalidUtf8("--exe"))?;
            exe_name = Some(text);
        } else if arg == "--shim-dir" {
            let val = iter
                .next()
                .ok_or(CliParseError::MissingValue("--shim-dir"))?;
            shim_dir = Some(PathBuf::from(val));
        } else if arg == "--staging-dir" {
            let val = iter
                .next()
                .ok_or(CliParseError::MissingValue("--staging-dir"))?;
            staging_dir = Some(PathBuf::from(val));
        } else {
            return Err(CliParseError::UnexpectedArg(
                arg.to_string_lossy().into_owned(),
            ));
        }
    }

    if shim_dir.is_some() != staging_dir.is_some() {
        return Err(CliParseError::IncompleteStagingArgs);
    }

    let game_dir = game_dir.ok_or(CliParseError::MissingRequired("--game-dir"))?;
    let exe_name = exe_name.ok_or(CliParseError::MissingRequired("--exe"))?;

    Ok(PrepareArgs {
        game_dir,
        exe_name,
        shim_dir,
        staging_dir,
    })
}

fn main() -> ExitCode {
    let args = match parse_args(env::args_os().skip(1)) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("uvr-pe-prepare: {err}");
            return ExitCode::from(2);
        }
    };

    let report =
        match analyze_title_directory(&args.game_dir, &args.exe_name, CONSOLE_SHIM_MANIFEST) {
            Ok(report) => report,
            Err(err) => {
                report_pe_error(&err);
                return ExitCode::FAILURE;
            }
        };

    for image in &report.images {
        let entry_offset = image
            .entry_file_offset
            .map_or_else(|| String::from("unmapped"), |off| format!("0x{off:x}"));
        println!(
            "image={} machine=0x{:04x} entry_rva=0x{:08x} entry_offset={entry_offset} sections={} reloc_blocks={} reloc_entries={} pdata_fns={} tls_callbacks={} exports={} imports={} delay_imports={}",
            image.file_name,
            image.header.machine,
            image.header.entry_point_rva,
            image.section_count,
            image.relocation_block_count,
            image.relocation_entry_count,
            image.exception_function_count,
            image.tls_callback_count,
            image.export_count,
            image.import_count,
            image.delay_import_count,
        );
    }

    let unresolved = report.unresolved_imports();
    println!(
        "closure entry={} images={} total_imports={} bundled={} redirected={} carrier_os={} unresolved={}",
        report.entry_exe,
        report.images.len(),
        report.imports.len(),
        report.bundled_count(),
        report.redirected_count(),
        report.carrier_os_count(),
        unresolved.len(),
    );
    for item in &unresolved {
        let mode = if item.is_delay_load { "delay" } else { "eager" };
        println!(
            "unresolved mode={mode} importer={} target={}!{}",
            item.importer, item.dll_name, item.symbol
        );
    }
    println!("winedlloverrides={}", wine_dll_overrides());

    if let (Some(shim_dir), Some(staging_dir)) = (&args.shim_dir, &args.staging_dir) {
        match prepare_execution_root(&args.game_dir, shim_dir, staging_dir) {
            Ok(prepared) => {
                println!(
                    "staged dir={} game_entries={} overlaid_shims={}",
                    prepared.staging_dir.display(),
                    prepared.linked_game_entries.len(),
                    prepared.overlaid_shims.len(),
                );
            }
            Err(err) => {
                report_pe_error(&err);
                return ExitCode::FAILURE;
            }
        }
    }

    if unresolved.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
