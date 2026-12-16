// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt::{self, Write as _};
use std::fs;
use std::io;
use std::num::TryFromIntError;
use std::path::{Path, PathBuf};

use uvr_bridge_abi::{
    CARRIER_DLL_NAME, CONSOLE_SHIM_MANIFEST, ConsoleDllSpec, ConsoleExportSpec,
    INVOKE_FLAG_HAS_ORDINAL, strip_dll_suffix, wine_dll_overrides,
};

use crate::carrier_gen::{render_carrier_c, render_carrier_def, render_carrier_h};

#[derive(Debug)]
pub enum ShimGenError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Format {
        source: fmt::Error,
    },
    SlotIndexOverflow {
        interface: &'static str,
        slot_index: usize,
        source: TryFromIntError,
    },
}

impl fmt::Display for ShimGenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(
                    f,
                    "failed to write shim artifact {}: {source}",
                    path.display()
                )
            }
            Self::Format { source } => write!(f, "failed to format shim source: {source}"),
            Self::SlotIndexOverflow {
                interface,
                slot_index,
                source,
            } => write!(
                f,
                "COM interface {interface} slot index {slot_index} exceeds u16: {source}"
            ),
        }
    }
}

impl Error for ShimGenError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Format { source } => Some(source),
            Self::SlotIndexOverflow { source, .. } => Some(source),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedShims {
    pub files: Vec<PathBuf>,
    pub wine_dll_overrides: String,
}

fn append_export_thunk(
    out: &mut String,
    dll_index: usize,
    export: &ConsoleExportSpec,
) -> Result<(), ShimGenError> {
    let sym = export.name;
    let sym_len = sym.len();
    let (ordinal, flags) = match export.ordinal {
        Some(ord) => (ord, INVOKE_FLAG_HAS_ORDINAL),
        None => (0, 0),
    };
    let arg_count = usize::from(export.arg_count);
    let unimpl = export.unimplemented_return;

    write!(out, "\nuint64_t __stdcall {sym}(").map_err(|source| ShimGenError::Format { source })?;
    if arg_count == 0 {
        out.push_str("void");
    } else {
        for idx in 0..arg_count {
            if idx > 0 {
                out.push_str(", ");
            }
            write!(out, "uint64_t a{idx}").map_err(|source| ShimGenError::Format { source })?;
        }
    }
    out.push_str(") {\n    int32_t status = 0;\n");

    let args_expr = if arg_count == 0 {
        "NULL"
    } else {
        writeln!(out, "    uint64_t raw_args[{arg_count}];")
            .map_err(|source| ShimGenError::Format { source })?;
        for idx in 0..arg_count {
            writeln!(out, "    raw_args[{idx}] = a{idx};")
                .map_err(|source| ShimGenError::Format { source })?;
        }
        "raw_args"
    };

    write!(
        out,
        "    uint64_t result = uvr_carrier_invoke(
        {dll_index}u,
        NULL,
        0u,
        \"{sym}\",
        {sym_len}u,
        {ordinal}u,
        {flags}u,
        {args_expr},
        {arg_count}u,
        &status
    );
    if (status != 0 && result == 0u) {{
        return 0x{unimpl:016x}ull;
    }}
    return result;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

fn render_shim_c(dll_index: usize, spec: &ConsoleDllSpec) -> Result<String, ShimGenError> {
    let mut out = String::new();
    write!(
        out,
        "/* SPDX-License-Identifier: MIT */
#include \"uvr_carrier.h\"
#include <stddef.h>
#include <stdint.h>

typedef void *HINSTANCE;
typedef int BOOL;
typedef uint32_t DWORD;

BOOL __stdcall DllMain(HINSTANCE hinst, DWORD reason, void *reserved) {{
    (void)hinst;
    (void)reason;
    (void)reserved;
    return 1;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })?;

    for export in spec.exports {
        append_export_thunk(&mut out, dll_index, export)?;
    }

    Ok(out)
}

fn render_shim_def(spec: &ConsoleDllSpec) -> Result<String, ShimGenError> {
    let mut out = String::new();
    writeln!(out, "LIBRARY \"{}\"\nEXPORTS", spec.dll_name)
        .map_err(|source| ShimGenError::Format { source })?;
    for export in spec.exports {
        if let Some(ordinal) = export.ordinal {
            writeln!(out, "    {} @{ordinal}", export.name)
                .map_err(|source| ShimGenError::Format { source })?;
        } else {
            writeln!(out, "    {}", export.name)
                .map_err(|source| ShimGenError::Format { source })?;
        }
    }
    Ok(out)
}

fn write_artifact(
    path: &Path,
    contents: &str,
    files: &mut Vec<PathBuf>,
) -> Result<(), ShimGenError> {
    fs::write(path, contents).map_err(|source| ShimGenError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    files.push(path.to_path_buf());
    Ok(())
}

pub fn generate_shim_sources(out_dir: &Path) -> Result<GeneratedShims, ShimGenError> {
    fs::create_dir_all(out_dir).map_err(|source| ShimGenError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;

    let mut files = Vec::new();
    let carrier_stem = strip_dll_suffix(CARRIER_DLL_NAME);

    write_artifact(
        &out_dir.join(format!("{carrier_stem}.h")),
        &render_carrier_h()?,
        &mut files,
    )?;
    write_artifact(
        &out_dir.join(format!("{carrier_stem}.c")),
        &render_carrier_c()?,
        &mut files,
    )?;
    write_artifact(
        &out_dir.join(format!("{carrier_stem}.def")),
        &render_carrier_def()?,
        &mut files,
    )?;

    let mut manifest_lines = String::new();
    for (dll_index, spec) in CONSOLE_SHIM_MANIFEST.iter().enumerate() {
        let stem = spec.stem();
        write_artifact(
            &out_dir.join(format!("{stem}.c")),
            &render_shim_c(dll_index, spec)?,
            &mut files,
        )?;
        write_artifact(
            &out_dir.join(format!("{stem}.def")),
            &render_shim_def(spec)?,
            &mut files,
        )?;
        writeln!(manifest_lines, "{stem}").map_err(|source| ShimGenError::Format { source })?;
    }

    write_artifact(&out_dir.join("shims.txt"), &manifest_lines, &mut files)?;

    let overrides = wine_dll_overrides();
    write_artifact(
        &out_dir.join("winedlloverrides.txt"),
        &format!("{overrides}\n"),
        &mut files,
    )?;

    Ok(GeneratedShims {
        files,
        wine_dll_overrides: overrides,
    })
}
