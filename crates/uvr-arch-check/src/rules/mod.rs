// SPDX-License-Identifier: MIT

mod boundaries;
mod graph;
pub mod lock_ban;
mod lock_ban_scan;
mod manifest_checks;
mod standalone_tools;
pub mod violations;
mod violations_fmt;

use std::path::PathBuf;

use crate::error::ArchCheckError;
use crate::manifest::{WorkspaceManifest, read_toml};

use boundaries::{
    check_composition_and_test_support, check_core_boundaries, check_implementation_boundaries,
    check_registry_boundaries,
};
use graph::{build_workspace_graph, load_metadata};
use lock_ban::check_lock_ban;
use manifest_checks::check_workspace_dependencies;
use standalone_tools::check_standalone_tools;
pub use violations::Violation;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckConfig {
    pub manifest_path: Option<PathBuf>,
    pub offline: bool,
    pub locked: bool,
    pub lock_migration_allowlist: &'static [&'static str],
}

#[derive(Debug, PartialEq, Eq)]
pub enum CheckVerdict {
    Pass,
    Violations(Vec<Violation>),
}

pub fn check_workspace(config: &CheckConfig) -> Result<CheckVerdict, ArchCheckError> {
    let metadata = load_metadata(config)?;
    let workspace_root = metadata.workspace_root.as_std_path();
    let workspace_manifest_path = workspace_root.join("Cargo.toml");

    let workspace_manifest: WorkspaceManifest = read_toml(&workspace_manifest_path)?;
    let workspace =
        workspace_manifest
            .workspace
            .ok_or(ArchCheckError::MissingWorkspaceSection {
                path: workspace_manifest_path,
            })?;

    let mut violations = Vec::new();
    check_workspace_dependencies(&workspace, &mut violations);
    check_standalone_tools(workspace_root, &workspace, &mut violations)?;
    let graph = build_workspace_graph(&metadata, &mut violations)?;

    check_core_boundaries(&graph, &mut violations);
    check_implementation_boundaries(&graph, &mut violations);
    check_registry_boundaries(&graph, &mut violations);
    check_composition_and_test_support(&graph, &mut violations);
    check_lock_ban(
        workspace_root,
        &workspace,
        &metadata,
        config.lock_migration_allowlist,
        &mut violations,
    )?;

    if violations.is_empty() {
        Ok(CheckVerdict::Pass)
    } else {
        Ok(CheckVerdict::Violations(violations))
    }
}
