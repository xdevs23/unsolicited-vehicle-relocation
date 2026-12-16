// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod error;
mod manifest;
mod metadata;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

pub use error::{MetadataErrorKind, RegistryGenError};
use manifest::{
    DependencySpec, PackageManifest, TargetSection, WorkspaceManifest, find_workspace_root,
    read_toml, resolve_dependency_manifest_path,
};
pub use metadata::{CrateLayer, CrateRole, UvrMetadata};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedRegistry {
    pub layer: CrateLayer,
    pub implementations: Vec<String>,
    pub source: String,
    pub watched_paths: Vec<PathBuf>,
}

fn is_valid_crate_ident(ident: &str) -> bool {
    if ident.is_empty() || ident == "_" {
        return false;
    }
    let mut chars = ident.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_lowercase() || first == '_') {
        return false;
    }
    chars.all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_')
}

fn render_registry_source(implementations: &[String]) -> String {
    let mut out = String::new();
    out.push_str(
        "pub fn register_all(store: &mut uvr_registry_core::LayerStore) -> &mut uvr_registry_core::LayerStore {\n",
    );
    for ident in implementations {
        out.push_str("    ");
        out.push_str(ident);
        out.push_str("::register(store);\n");
    }
    out.push_str("    store\n");
    out.push_str("}\n");
    out.push_str("\n#[must_use]\npub fn build_store() -> uvr_registry_core::LayerStore {\n");
    out.push_str("    let mut store = uvr_registry_core::LayerStore::new();\n");
    out.push_str("    std::mem::take(register_all(&mut store))\n");
    out.push_str("}\n");
    out
}

fn record_watched_path(paths: &mut BTreeSet<PathBuf>, path: &Path) -> Result<(), RegistryGenError> {
    let canonical = fs::canonicalize(path).map_err(|source| RegistryGenError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if canonical.to_str().is_none() {
        return Err(RegistryGenError::NonUtf8Path { path: canonical });
    }
    paths.extend([canonical]);
    Ok(())
}

fn read_dependency_metadata(
    dep_manifest_path: &Path,
    watched_paths: &mut BTreeSet<PathBuf>,
) -> Result<UvrMetadata, RegistryGenError> {
    let dep_manifest: PackageManifest = read_toml(dep_manifest_path)?;
    record_watched_path(watched_paths, dep_manifest_path)?;
    dep_manifest
        .package
        .metadata
        .and_then(|meta| meta.uvr)
        .ok_or_else(|| RegistryGenError::InvalidMetadata {
            path: dep_manifest_path.to_path_buf(),
            reason: MetadataErrorKind::MissingUvrMetadata,
        })
}

fn reject_target_implementations(
    targets: &BTreeMap<String, TargetSection>,
    registry_dir: &Path,
    workspace_root: &Path,
    workspace_deps: &BTreeMap<String, DependencySpec>,
    watched_paths: &mut BTreeSet<PathBuf>,
) -> Result<(), RegistryGenError> {
    for (target_cfg, target_section) in targets {
        for (dep_key, spec) in &target_section.dependencies {
            let Some(dep_manifest_path) = resolve_dependency_manifest_path(
                dep_key,
                spec,
                registry_dir,
                workspace_root,
                workspace_deps,
            ) else {
                continue;
            };

            let dep_meta = read_dependency_metadata(&dep_manifest_path, watched_paths)?;
            if dep_meta.role == CrateRole::Implementation {
                return Err(RegistryGenError::TargetImplementationNotSupported {
                    target: target_cfg.clone(),
                    dependency: dep_key.clone(),
                });
            }
        }
    }
    Ok(())
}

pub fn generate_from_manifest(
    registry_manifest_path: &Path,
    workspace_root: &Path,
) -> Result<GeneratedRegistry, RegistryGenError> {
    let Some(registry_dir) = registry_manifest_path.parent() else {
        return Err(RegistryGenError::InvalidManifestPath {
            path: registry_manifest_path.to_path_buf(),
        });
    };
    let workspace_manifest_path = workspace_root.join("Cargo.toml");

    let mut watched_paths = BTreeSet::new();
    let registry_manifest: PackageManifest = read_toml(registry_manifest_path)?;
    record_watched_path(&mut watched_paths, registry_manifest_path)?;

    let registry_meta = registry_manifest
        .package
        .metadata
        .and_then(|meta| meta.uvr)
        .ok_or_else(|| RegistryGenError::InvalidMetadata {
            path: registry_manifest_path.to_path_buf(),
            reason: MetadataErrorKind::MissingUvrMetadata,
        })?;
    if registry_meta.role != CrateRole::Registry {
        return Err(RegistryGenError::InvalidMetadata {
            path: registry_manifest_path.to_path_buf(),
            reason: MetadataErrorKind::ExpectedRegistryRole {
                actual: registry_meta.role,
            },
        });
    }

    let workspace_manifest: WorkspaceManifest = read_toml(&workspace_manifest_path)?;
    record_watched_path(&mut watched_paths, &workspace_manifest_path)?;
    let workspace_deps = workspace_manifest
        .workspace
        .ok_or_else(|| RegistryGenError::InvalidMetadata {
            path: workspace_manifest_path.clone(),
            reason: MetadataErrorKind::MissingWorkspaceSection,
        })?
        .dependencies;

    let mut implementations = BTreeSet::new();
    for (dep_key, spec) in &registry_manifest.dependencies {
        let Some(dep_manifest_path) = resolve_dependency_manifest_path(
            dep_key,
            spec,
            registry_dir,
            workspace_root,
            &workspace_deps,
        ) else {
            continue;
        };

        let dep_meta = read_dependency_metadata(&dep_manifest_path, &mut watched_paths)?;
        if dep_meta.role != CrateRole::Implementation {
            continue;
        }
        if spec.is_optional() {
            return Err(RegistryGenError::OptionalImplementationNotSupported {
                dependency: dep_key.clone(),
            });
        }
        if dep_meta.layer != registry_meta.layer {
            return Err(RegistryGenError::LayerMismatch {
                dependency: dep_key.clone(),
                expected: registry_meta.layer,
                actual: dep_meta.layer,
            });
        }

        let ident = dep_key.replace('-', "_");
        if !is_valid_crate_ident(&ident) {
            return Err(RegistryGenError::InvalidIdent {
                dependency: dep_key.clone(),
            });
        }
        if !implementations.insert(ident) {
            return Err(RegistryGenError::DuplicateCrateIdent {
                dependency: dep_key.clone(),
            });
        }
    }

    reject_target_implementations(
        &registry_manifest.target,
        registry_dir,
        workspace_root,
        &workspace_deps,
        &mut watched_paths,
    )?;

    let implementations: Vec<String> = implementations.into_iter().collect();
    let watched_paths: Vec<PathBuf> = watched_paths.into_iter().collect();
    let source = render_registry_source(&implementations);
    Ok(GeneratedRegistry {
        layer: registry_meta.layer,
        implementations,
        source,
        watched_paths,
    })
}

pub fn generate_layer_registry() -> Result<(), RegistryGenError> {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or(
        RegistryGenError::MissingEnv {
            var: "CARGO_MANIFEST_DIR",
        },
    )?);
    let out_dir = PathBuf::from(
        env::var_os("OUT_DIR").ok_or(RegistryGenError::MissingEnv { var: "OUT_DIR" })?,
    );

    let registry_manifest_path = manifest_dir.join("Cargo.toml");
    let workspace_root = find_workspace_root(&manifest_dir)?;
    let generated = generate_from_manifest(&registry_manifest_path, &workspace_root)?;

    for path in &generated.watched_paths {
        let utf8 = path
            .to_str()
            .ok_or_else(|| RegistryGenError::NonUtf8Path { path: path.clone() })?;
        println!("cargo:rerun-if-changed={utf8}");
    }

    let output_path = out_dir.join("registry.rs");
    fs::write(&output_path, generated.source).map_err(|source| RegistryGenError::Io {
        path: output_path,
        source,
    })
}
