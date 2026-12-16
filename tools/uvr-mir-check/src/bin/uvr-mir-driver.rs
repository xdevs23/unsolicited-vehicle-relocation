// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
#![feature(rustc_private)]

extern crate rustc_ast;
extern crate rustc_driver;
extern crate rustc_hir;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_parse;
extern crate rustc_session;
extern crate rustc_span;

#[path = "../driver/mod.rs"]
mod driver;

use std::collections::BTreeSet;
use std::env;
use std::error::Error;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use rustc_ast::ast;
use rustc_driver::{Callbacks, Compilation, run_compiler};
use rustc_hir::def_id::{CrateNum, LOCAL_CRATE};
use rustc_interface::interface::Compiler;
use rustc_middle::ty::TyCtxt;
use uvr_mir_check::facts::{CfgTestViolation, CrateFacts, CrateKind};

use crate::driver::ast_cfg::check_crate_cfg_test;
use crate::driver::collect::collect_bodies_and_functions;
use crate::driver::mir_walk::MirCollector;
use crate::driver::symbols::{collect_trait_impls, map_crate_type};

#[derive(Debug)]
enum FactsWriteError {
    Serialize {
        source: serde_json::Error,
    },
    WriteTemp {
        path: PathBuf,
        source: io::Error,
    },
    Rename {
        from: PathBuf,
        to: PathBuf,
        source: io::Error,
    },
}

impl fmt::Display for FactsWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serialize { source } => write!(f, "failed to serialize facts: {source}"),
            Self::WriteTemp { path, source } => {
                write!(f, "failed to write {}: {source}", path.display())
            }
            Self::Rename { from, to, source } => write!(
                f,
                "failed to finalize {} to {}: {source}",
                from.display(),
                to.display()
            ),
        }
    }
}

impl Error for FactsWriteError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Serialize { source } => Some(source),
            Self::WriteTemp { source, .. } | Self::Rename { source, .. } => Some(source),
        }
    }
}

fn is_rustc_query_invocation(args: &[String]) -> bool {
    args.iter().skip(1).any(|arg| {
        arg == "-vV"
            || arg == "-V"
            || arg == "--version"
            || arg == "--print"
            || arg.starts_with("--print=")
    })
}

fn should_analyze_crate(is_build_script: bool) -> bool {
    env::var_os("UVR_MIR_FACTS_DIR").is_some()
        && (env::var_os("CARGO_PRIMARY_PACKAGE").is_some() || is_build_script)
}

fn detect_crate_name_from_args(args: &[String]) -> String {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--crate-name"
            && let Some(name) = iter.next()
        {
            return name.clone();
        }
        if let Some(name) = arg.strip_prefix("--crate-name=") {
            return name.to_owned();
        }
    }
    String::new()
}

fn write_facts_file(facts_dir: &Path, facts: &CrateFacts) -> Result<(), FactsWriteError> {
    let mode = if facts.is_test { "test" } else { "prod" };
    let pid = std::process::id();
    let file_name = format!(
        "{}__{}__{mode}__{pid}.json",
        facts.package_name, facts.crate_name
    );
    let tmp_path = facts_dir.join(format!("{file_name}.tmp"));
    let final_path = facts_dir.join(file_name);

    let serialized =
        serde_json::to_vec(facts).map_err(|source| FactsWriteError::Serialize { source })?;
    fs::write(&tmp_path, serialized).map_err(|source| FactsWriteError::WriteTemp {
        path: tmp_path.clone(),
        source,
    })?;
    fs::rename(&tmp_path, &final_path).map_err(|source| FactsWriteError::Rename {
        from: tmp_path,
        to: final_path,
        source,
    })
}

struct DriverCallbacks {
    package_name: String,
    is_build_script: bool,
    facts_dir: Option<PathBuf>,
    cfg_test_violations: Vec<CfgTestViolation>,
    write_error: Option<FactsWriteError>,
}

impl Callbacks for DriverCallbacks {
    fn after_crate_root_parsing(
        &mut self,
        compiler: &Compiler,
        krate: &mut ast::Crate,
    ) -> Compilation {
        if self.facts_dir.is_some() && !compiler.sess.opts.test {
            self.cfg_test_violations = check_crate_cfg_test(compiler, krate);
        }
        Compilation::Continue
    }

    fn after_analysis(&mut self, compiler: &Compiler, tcx: TyCtxt<'_>) -> Compilation {
        let Some(ref facts_dir) = self.facts_dir else {
            return Compilation::Continue;
        };

        let is_test = compiler.sess.opts.test;
        let crate_name = tcx.crate_name(LOCAL_CRATE).to_string();
        let crate_types: Vec<CrateKind> = tcx
            .crate_types()
            .iter()
            .copied()
            .map(map_crate_type)
            .collect();
        let linked_crates: BTreeSet<String> = tcx
            .crates(())
            .iter()
            .map(|cnum: &CrateNum| tcx.crate_name(*cnum).to_string())
            .collect();

        let trait_impls = collect_trait_impls(tcx);
        let mut collector = MirCollector::new(tcx);
        let functions = collect_bodies_and_functions(tcx, is_test, &mut collector);

        if collector.resolution_error.is_some() {
            return Compilation::Continue;
        }

        let facts = CrateFacts {
            package_name: self.package_name.clone(),
            crate_name,
            is_test,
            is_build_script: self.is_build_script,
            crate_types,
            linked_crates: linked_crates.into_iter().collect(),
            functions,
            static_root_functions: collector.static_root_functions.into_iter().collect(),
            static_root_coercions: collector.static_root_coercions.into_iter().collect(),
            call_edges: collector.call_edges.into_iter().collect(),
            unsize_coercions: collector.unsize_coercions.into_iter().collect(),
            virtual_calls: collector.virtual_calls.into_iter().collect(),
            trait_bindings: collector.trait_bindings.into_iter().collect(),
            trait_impls,
            cfg_test_violations: self.cfg_test_violations.clone(),
        };

        match write_facts_file(facts_dir, &facts) {
            Ok(()) => Compilation::Continue,
            Err(err) => {
                self.write_error = Some(err);
                Compilation::Stop
            }
        }
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().collect();
    if raw_args.len() < 2 {
        eprintln!("uvr-mir-driver: expected rustc executable as first argument");
        return ExitCode::from(2);
    }

    let rustc_args: Vec<String> = raw_args[1..].to_vec();
    if is_rustc_query_invocation(&rustc_args) {
        let status = Command::new(&rustc_args[0]).args(&rustc_args[1..]).status();
        return match status {
            Ok(code) if code.success() => ExitCode::SUCCESS,
            Ok(code) => ExitCode::from(u8::try_from(code.code().unwrap_or(1)).unwrap_or(1)),
            Err(err) => {
                eprintln!("uvr-mir-driver: failed to invoke {}: {err}", rustc_args[0]);
                ExitCode::from(2)
            }
        };
    }

    let package_name = env::var("CARGO_PKG_NAME").unwrap_or_default();
    let crate_name = detect_crate_name_from_args(&rustc_args);
    let is_build_script = crate_name == "build_script_build";

    let facts_dir = if should_analyze_crate(is_build_script) {
        env::var_os("UVR_MIR_FACTS_DIR").map(PathBuf::from)
    } else {
        None
    };

    let mut compiler_args = rustc_args;
    if !compiler_args
        .iter()
        .any(|arg| arg == "--sysroot" || arg.starts_with("--sysroot="))
    {
        compiler_args.push(String::from("--sysroot"));
        compiler_args.push(String::from(env!("UVR_MIR_SYSROOT")));
    }

    let mut callbacks = DriverCallbacks {
        package_name,
        is_build_script,
        facts_dir,
        cfg_test_violations: Vec::new(),
        write_error: None,
    };

    run_compiler(&compiler_args, &mut callbacks);
    if let Some(err) = callbacks.write_error {
        eprintln!("uvr-mir-driver: {err}");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}
