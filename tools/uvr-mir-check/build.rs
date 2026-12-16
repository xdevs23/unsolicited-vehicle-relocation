// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::error::Error;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, ExitStatus};
use std::string::FromUtf8Error;

#[derive(Debug)]
enum BuildError {
    MissingEnvVar {
        var: &'static str,
    },
    MissingHost {
        source: env::VarError,
    },
    InvokeCommand {
        program: &'static str,
        source: io::Error,
    },
    CommandFailed {
        program: &'static str,
        status: ExitStatus,
    },
    DecodeUtf8 {
        source: FromUtf8Error,
    },
    ReadSysrootLibDir {
        path: PathBuf,
        source: io::Error,
    },
    MissingRustcDriver {
        lib_dir: PathBuf,
    },
    AmbiguousRustcDriver {
        lib_dir: PathBuf,
        candidates: Vec<PathBuf>,
    },
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEnvVar { var } => {
                write!(f, "missing required environment variable {var}")
            }
            Self::MissingHost { source } => {
                write!(f, "missing HOST environment variable: {source}")
            }
            Self::InvokeCommand { program, source } => {
                write!(f, "failed to execute {program}: {source}")
            }
            Self::CommandFailed { program, status } => {
                write!(f, "{program} exited with {status}")
            }
            Self::DecodeUtf8 { source } => {
                write!(f, "command output is not valid UTF-8: {source}")
            }
            Self::ReadSysrootLibDir { path, source } => {
                write!(f, "failed to inspect {}: {source}", path.display())
            }
            Self::MissingRustcDriver { lib_dir } => {
                write!(
                    f,
                    "could not find librustc_driver-*.so in {}",
                    lib_dir.display()
                )
            }
            Self::AmbiguousRustcDriver {
                lib_dir,
                candidates,
            } => {
                let names: Vec<String> = candidates
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect();
                write!(
                    f,
                    "found multiple librustc_driver shared libraries in {}: {}",
                    lib_dir.display(),
                    names.join(", ")
                )
            }
        }
    }
}

impl Error for BuildError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::MissingHost { source } => Some(source),
            Self::InvokeCommand { source, .. } | Self::ReadSysrootLibDir { source, .. } => {
                Some(source)
            }
            Self::DecodeUtf8 { source } => Some(source),
            Self::MissingEnvVar { .. }
            | Self::CommandFailed { .. }
            | Self::MissingRustcDriver { .. }
            | Self::AmbiguousRustcDriver { .. } => None,
        }
    }
}

fn find_rustc_driver_so(sysroot: &Path) -> Result<PathBuf, BuildError> {
    let lib_dir = sysroot.join("lib");
    let entries = fs::read_dir(&lib_dir).map_err(|source| BuildError::ReadSysrootLibDir {
        path: lib_dir.clone(),
        source,
    })?;
    let mut candidates = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| BuildError::ReadSysrootLibDir {
            path: lib_dir.clone(),
            source,
        })?;
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name.starts_with("librustc_driver-")
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("so"))
        {
            candidates.push(path);
        }
    }
    candidates.sort();
    match candidates.as_slice() {
        [] => Err(BuildError::MissingRustcDriver { lib_dir }),
        [only] => Ok(only.clone()),
        _ => Err(BuildError::AmbiguousRustcDriver {
            lib_dir,
            candidates,
        }),
    }
}

fn discover_driver_runpath_dirs(driver_so: &Path) -> Result<Vec<String>, BuildError> {
    let output = Command::new("readelf")
        .args(["-d", "-W"])
        .arg(driver_so)
        .output()
        .map_err(|source| BuildError::InvokeCommand {
            program: "readelf",
            source,
        })?;
    if !output.status.success() {
        return Err(BuildError::CommandFailed {
            program: "readelf",
            status: output.status,
        });
    }
    let text =
        String::from_utf8(output.stdout).map_err(|source| BuildError::DecodeUtf8 { source })?;
    let mut dirs = Vec::new();
    for line in text.lines() {
        if !(line.contains("(RUNPATH)") || line.contains("(RPATH)")) {
            continue;
        }
        let Some(start) = line.find('[') else {
            continue;
        };
        let Some(end) = line.rfind(']') else {
            continue;
        };
        if end <= start {
            continue;
        }
        for entry in line[start + 1..end].split(':') {
            if !entry.is_empty() && !entry.contains("$ORIGIN") && Path::new(entry).is_dir() {
                dirs.push(entry.to_owned());
            }
        }
    }
    Ok(dirs)
}

fn run() -> Result<(), BuildError> {
    let rustc = env::var_os("RUSTC").ok_or(BuildError::MissingEnvVar { var: "RUSTC" })?;
    let host = env::var("HOST").map_err(|source| BuildError::MissingHost { source })?;
    let output = Command::new(&rustc)
        .args(["--print", "sysroot"])
        .output()
        .map_err(|source| BuildError::InvokeCommand {
            program: "rustc",
            source,
        })?;
    if !output.status.success() {
        return Err(BuildError::CommandFailed {
            program: "rustc",
            status: output.status,
        });
    }
    let sysroot = String::from_utf8(output.stdout)
        .map_err(|source| BuildError::DecodeUtf8 { source })?
        .trim()
        .to_owned();

    println!("cargo:rustc-env=UVR_MIR_SYSROOT={sysroot}");
    println!("cargo:rustc-link-arg-bin=uvr-mir-driver=-Wl,-rpath,{sysroot}/lib");
    println!("cargo:rustc-link-arg-bin=uvr-mir-driver=-Wl,-rpath,{sysroot}/lib/rustlib/{host}/lib");

    let driver_so = find_rustc_driver_so(Path::new(&sysroot))?;
    for dir in discover_driver_runpath_dirs(&driver_so)? {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-arg-bin=uvr-mir-driver=-Wl,-rpath,{dir}");
    }

    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rerun-if-env-changed=HOST");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("uvr-mir-check build.rs: {err}");
            ExitCode::FAILURE
        }
    }
}
