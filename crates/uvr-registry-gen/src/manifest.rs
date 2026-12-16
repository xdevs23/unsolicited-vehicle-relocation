// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{MetadataErrorKind, RegistryGenError};
use crate::metadata::UvrMetadata;

#[derive(Debug, Deserialize)]
pub(crate) struct PackageManifest {
    pub(crate) package: PackageSection,
    #[serde(default)]
    pub(crate) dependencies: BTreeMap<String, DependencySpec>,
    #[serde(default)]
    pub(crate) target: BTreeMap<String, TargetSection>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct TargetSection {
    #[serde(default)]
    pub(crate) dependencies: BTreeMap<String, DependencySpec>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct PackageSection {
    #[serde(default)]
    pub(crate) metadata: Option<PackageMetadata>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct PackageMetadata {
    #[serde(default)]
    pub(crate) uvr: Option<UvrMetadata>,
}

#[derive(Debug, Deserialize)]
struct WorkspaceProbe {
    #[serde(default)]
    package: Option<PackageWorkspaceHint>,
    #[serde(default)]
    workspace: Option<toml::Value>,
}

#[derive(Debug, Deserialize)]
struct PackageWorkspaceHint {
    #[serde(default)]
    workspace: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct WorkspaceManifest {
    #[serde(default)]
    pub(crate) workspace: Option<WorkspaceSection>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct WorkspaceSection {
    #[serde(default)]
    pub(crate) dependencies: BTreeMap<String, DependencySpec>,
}

#[derive(Debug)]
pub(crate) struct SimpleVersion;

impl<'de> Deserialize<'de> for SimpleVersion {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let version = String::deserialize(deserializer)?;
        if version.is_empty() {
            return Err(serde::de::Error::custom("empty dependency version"));
        }
        Ok(Self)
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum DependencySpec {
    Detailed(DetailedDependency),
    Simple(SimpleVersion),
}

impl DependencySpec {
    pub(crate) fn is_optional(&self) -> bool {
        matches!(self, Self::Detailed(detail) if detail.optional)
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct DetailedDependency {
    #[serde(default)]
    pub(crate) workspace: bool,
    #[serde(default)]
    pub(crate) path: Option<PathBuf>,
    #[serde(default)]
    pub(crate) optional: bool,
}

pub(crate) fn read_toml<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, RegistryGenError> {
    let content = fs::read_to_string(path).map_err(|source| RegistryGenError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    toml::from_str(&content).map_err(|source| RegistryGenError::Toml {
        path: path.to_path_buf(),
        source,
    })
}

pub(crate) fn resolve_dependency_manifest_path(
    dep_key: &str,
    spec: &DependencySpec,
    registry_dir: &Path,
    workspace_root: &Path,
    workspace_deps: &BTreeMap<String, DependencySpec>,
) -> Option<PathBuf> {
    let detail = match spec {
        DependencySpec::Detailed(detail) => detail,
        DependencySpec::Simple(SimpleVersion) => return None,
    };
    if let Some(rel_path) = &detail.path {
        return Some(registry_dir.join(rel_path).join("Cargo.toml"));
    }
    if detail.workspace
        && let Some(DependencySpec::Detailed(ws_detail)) = workspace_deps.get(dep_key)
        && let Some(ws_path) = &ws_detail.path
    {
        return Some(workspace_root.join(ws_path).join("Cargo.toml"));
    }
    None
}

fn has_workspace_table(probe: &WorkspaceProbe) -> bool {
    matches!(probe.workspace, Some(toml::Value::Table(_)))
}

pub(crate) fn find_workspace_root(manifest_dir: &Path) -> Result<PathBuf, RegistryGenError> {
    let manifest_path = manifest_dir.join("Cargo.toml");
    if manifest_path.is_file() {
        let probe: WorkspaceProbe = read_toml(&manifest_path)?;
        if let Some(ws_rel) = probe
            .package
            .as_ref()
            .and_then(|pkg| pkg.workspace.as_ref())
        {
            let ws_root = manifest_dir.join(ws_rel);
            let ws_manifest = ws_root.join("Cargo.toml");
            let ws_probe: WorkspaceProbe = read_toml(&ws_manifest)?;
            if has_workspace_table(&ws_probe) {
                return Ok(ws_root);
            }
            return Err(RegistryGenError::InvalidMetadata {
                path: ws_manifest,
                reason: MetadataErrorKind::MissingWorkspaceSection,
            });
        }
        if has_workspace_table(&probe) {
            return Ok(manifest_dir.to_path_buf());
        }
    }

    for ancestor in manifest_dir.ancestors().skip(1) {
        let candidate = ancestor.join("Cargo.toml");
        if !candidate.is_file() {
            continue;
        }
        let Ok(probe) = read_toml::<WorkspaceProbe>(&candidate) else {
            continue;
        };
        if has_workspace_table(&probe) {
            return Ok(ancestor.to_path_buf());
        }
    }

    Err(RegistryGenError::InvalidMetadata {
        path: manifest_path,
        reason: MetadataErrorKind::MissingWorkspaceSection,
    })
}
