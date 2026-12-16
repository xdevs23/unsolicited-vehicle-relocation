// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;

use crate::cli::CheckConfig;
use crate::error::MirCheckError;
use crate::facts::{CrateFacts, ExpectedTarget};
use crate::reachability::{ReachabilityVerdict, analyze_reachability, verify_fact_coverage};

static WORK_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) struct TempWorkDir {
    root: PathBuf,
}

impl TempWorkDir {
    pub(crate) fn new(label: &str) -> Result<Self, MirCheckError> {
        Self::in_base(&env::temp_dir(), label)
    }

    pub(crate) fn in_base(base: &Path, label: &str) -> Result<Self, MirCheckError> {
        let seq = WORK_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let root = base.join(format!("uvr-mir-check-{label}-{pid}-{seq}"));
        fs::create_dir_all(&root).map_err(|source| MirCheckError::CreateDir {
            path: root.clone(),
            source,
        })?;
        Ok(Self { root })
    }

    #[must_use]
    pub(crate) fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!(
                "uvr-mir-check: failed to remove temp dir {}: {err}",
                self.root.display()
            );
        }
    }
}

#[derive(Debug, Deserialize)]
struct CargoMetadataOutput {
    packages: Vec<MetadataPackage>,
    workspace_members: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct MetadataPackage {
    id: String,
    name: String,
    targets: Vec<MetadataTarget>,
}

#[derive(Debug, Deserialize)]
struct MetadataTarget {
    name: String,
    kind: Vec<CargoTargetKind>,
    #[serde(default)]
    test: bool,
    #[serde(default, rename = "required-features")]
    required_features: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum CargoTargetKind {
    Lib,
    Rlib,
    Dylib,
    Cdylib,
    Staticlib,
    ProcMacro,
    Bin,
    Example,
    Test,
    Bench,
    CustomBuild,
    #[serde(other)]
    Other,
}

fn resolve_driver_path(override_path: Option<&Path>) -> Result<PathBuf, MirCheckError> {
    if let Some(path) = override_path {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(MirCheckError::DriverNotFound {
            path: path.to_path_buf(),
        });
    }

    let current =
        env::current_exe().map_err(|source| MirCheckError::LocateCurrentExe { source })?;
    let candidate = current.parent().map_or_else(
        || PathBuf::from("uvr-mir-driver"),
        |dir| dir.join("uvr-mir-driver"),
    );
    if candidate.is_file() {
        return Ok(candidate);
    }

    if let Some(parent_candidate) = current
        .parent()
        .and_then(Path::parent)
        .map(|dir| dir.join("uvr-mir-driver"))
        && parent_candidate.is_file()
    {
        return Ok(parent_candidate);
    }

    Err(MirCheckError::DriverNotFound { path: candidate })
}

fn append_common_cargo_flags<'a>(
    command: &'a mut Command,
    config: &CheckConfig,
) -> &'a mut Command {
    let command_ref = if let Some(manifest_path) = &config.manifest_path {
        command.arg("--manifest-path").arg(manifest_path)
    } else {
        command
    };
    let command_ref = if config.offline {
        command_ref.arg("--offline")
    } else {
        command_ref
    };
    if config.locked {
        command_ref.arg("--locked")
    } else {
        command_ref
    }
}

fn load_expected_targets(
    cargo: &OsString,
    config: &CheckConfig,
) -> Result<BTreeSet<ExpectedTarget>, MirCheckError> {
    let mut command = Command::new(cargo);
    let command_ref = command.args(["metadata", "--format-version", "1", "--no-deps"]);
    let output = append_common_cargo_flags(command_ref, config)
        .output()
        .map_err(|source| MirCheckError::SpawnCargo {
            command: "metadata",
            source,
        })?;
    if !output.status.success() {
        return Err(MirCheckError::CargoCommandFailed {
            command: "metadata",
            status: output.status,
        });
    }

    let metadata: CargoMetadataOutput = serde_json::from_slice(&output.stdout)
        .map_err(|source| MirCheckError::ParseCargoMetadata { source })?;
    let member_ids: BTreeSet<&str> = metadata
        .workspace_members
        .iter()
        .map(String::as_str)
        .collect();

    let mut expected = BTreeSet::new();
    for pkg in &metadata.packages {
        if !member_ids.contains(pkg.id.as_str()) {
            continue;
        }
        for target in &pkg.targets {
            if !target.required_features.is_empty() {
                continue;
            }
            let crate_name = target.name.replace('-', "_");
            let has_lib_or_bin = target.kind.iter().any(|kind| {
                matches!(
                    kind,
                    CargoTargetKind::Lib
                        | CargoTargetKind::Rlib
                        | CargoTargetKind::Dylib
                        | CargoTargetKind::Cdylib
                        | CargoTargetKind::Staticlib
                        | CargoTargetKind::ProcMacro
                        | CargoTargetKind::Bin
                )
            });
            let is_example = target.kind.contains(&CargoTargetKind::Example);
            let is_test_or_bench = target
                .kind
                .iter()
                .any(|kind| matches!(kind, CargoTargetKind::Test | CargoTargetKind::Bench));
            let is_custom_build = target.kind.contains(&CargoTargetKind::CustomBuild);

            if has_lib_or_bin || is_example {
                expected.extend([ExpectedTarget {
                    package_name: pkg.name.clone(),
                    crate_name: crate_name.clone(),
                    is_test: false,
                }]);
                if target.test {
                    expected.extend([ExpectedTarget {
                        package_name: pkg.name.clone(),
                        crate_name,
                        is_test: true,
                    }]);
                }
            } else if is_test_or_bench {
                expected.extend([ExpectedTarget {
                    package_name: pkg.name.clone(),
                    crate_name,
                    is_test: true,
                }]);
            } else if is_custom_build {
                expected.extend([ExpectedTarget {
                    package_name: pkg.name.clone(),
                    crate_name,
                    is_test: false,
                }]);
            }
        }
    }

    Ok(expected)
}

pub(crate) fn load_facts_from_dir(facts_dir: &Path) -> Result<Vec<CrateFacts>, MirCheckError> {
    let entries = fs::read_dir(facts_dir).map_err(|source| MirCheckError::ReadDir {
        path: facts_dir.to_path_buf(),
        source,
    })?;

    let mut json_paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| MirCheckError::ReadDir {
            path: facts_dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("json") {
            json_paths.push(path);
        }
    }
    json_paths.sort();

    if json_paths.is_empty() {
        return Err(MirCheckError::NoFactsCollected);
    }

    let mut facts = Vec::with_capacity(json_paths.len());
    for path in json_paths {
        let raw = fs::read_to_string(&path).map_err(|source| MirCheckError::ReadFile {
            path: path.clone(),
            source,
        })?;
        let parsed: CrateFacts = serde_json::from_str(&raw)
            .map_err(|source| MirCheckError::ParseFactJson { path, source })?;
        facts.push(parsed);
    }

    Ok(facts)
}

pub fn check_workspace(config: &CheckConfig) -> Result<ReachabilityVerdict, MirCheckError> {
    let driver = resolve_driver_path(config.driver_path.as_deref())?;
    let cargo = env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo"));
    let expected_targets = load_expected_targets(&cargo, config)?;

    let work_dir = TempWorkDir::new("run")?;
    let facts_dir = work_dir.path().join("facts");
    fs::create_dir_all(&facts_dir).map_err(|source| MirCheckError::CreateDir {
        path: facts_dir.clone(),
        source,
    })?;

    let clean_target_dir = match &config.target_dir {
        Some(base) => TempWorkDir::in_base(base, "target")?,
        None => TempWorkDir::in_base(work_dir.path(), "target")?,
    };

    let mut command = Command::new(&cargo);
    let command_ref = command
        .args(["check", "--workspace", "--all-targets"])
        .arg("--target-dir")
        .arg(clean_target_dir.path())
        .env("RUSTC_WORKSPACE_WRAPPER", &driver)
        .env("UVR_MIR_FACTS_DIR", &facts_dir)
        .env_remove("RUSTC_BOOTSTRAP");
    let status = append_common_cargo_flags(command_ref, config)
        .status()
        .map_err(|source| MirCheckError::SpawnCargo {
            command: "check",
            source,
        })?;
    if !status.success() {
        return Err(MirCheckError::CargoCommandFailed {
            command: "check",
            status,
        });
    }

    let facts = load_facts_from_dir(&facts_dir)?;
    verify_fact_coverage(&expected_targets, &facts)?;
    analyze_reachability(&facts)
}
