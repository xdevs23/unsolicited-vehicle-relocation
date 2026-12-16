// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;

use cargo_metadata::{DependencyKind, Metadata, MetadataCommand, Package, PackageId};
use uvr_registry_gen::{CrateRole, UvrMetadata};

use crate::error::ArchCheckError;

use super::CheckConfig;
use super::manifest_checks::inspect_member_manifest;
use super::violations::{NonDevDepKind, Violation};

pub struct MemberInfo {
    pub id: PackageId,
    pub name: String,
    pub manifest_dir: PathBuf,
    pub uvr: Option<UvrMetadata>,
}

pub struct WorkspaceGraph {
    pub members_by_id: BTreeMap<PackageId, MemberInfo>,
    pub ordered_ids: Vec<PackageId>,
    pub direct_normal: BTreeMap<PackageId, BTreeSet<PackageId>>,
    pub direct_non_dev: BTreeMap<PackageId, BTreeMap<PackageId, BTreeSet<NonDevDepKind>>>,
}

pub struct ForbiddenDependencyHit {
    pub target_name: String,
    pub target_role: CrateRole,
    pub path: Vec<String>,
}

#[derive(Clone, Copy)]
pub enum ExpansionPolicy {
    AllNonForbidden,
    StopAtRegistry,
}

pub fn load_metadata(config: &CheckConfig) -> Result<Metadata, ArchCheckError> {
    let mut command = MetadataCommand::new();
    let command_ref = if let Some(manifest_path) = &config.manifest_path {
        command.manifest_path(manifest_path)
    } else {
        &mut command
    };
    let mut extra_options = Vec::new();
    if config.offline {
        extra_options.push(String::from("--offline"));
    }
    if config.locked {
        extra_options.push(String::from("--locked"));
    }
    let command_ref = if extra_options.is_empty() {
        command_ref
    } else {
        command_ref.other_options(extra_options)
    };
    command_ref
        .exec()
        .map_err(|source| ArchCheckError::LoadCargoMetadata { source })
}

fn record_dep_edge(
    from: &PackageId,
    to: &PackageId,
    kind: DependencyKind,
    direct_normal: &mut BTreeMap<PackageId, BTreeSet<PackageId>>,
    direct_non_dev: &mut BTreeMap<PackageId, BTreeMap<PackageId, BTreeSet<NonDevDepKind>>>,
) {
    let non_dev_kind = match kind {
        DependencyKind::Normal => {
            direct_normal
                .entry(from.clone())
                .or_default()
                .extend([to.clone()]);
            NonDevDepKind::Normal
        }
        DependencyKind::Build => NonDevDepKind::Build,
        DependencyKind::Development | DependencyKind::Unknown => return,
    };

    direct_non_dev
        .entry(from.clone())
        .or_default()
        .entry(to.clone())
        .or_default()
        .extend([non_dev_kind]);
}

pub fn build_workspace_graph(
    metadata: &Metadata,
    violations: &mut Vec<Violation>,
) -> Result<WorkspaceGraph, ArchCheckError> {
    let member_id_set: BTreeSet<&PackageId> = metadata.workspace_members.iter().collect();
    let mut member_packages: Vec<&Package> = metadata
        .packages
        .iter()
        .filter(|pkg| member_id_set.contains(&pkg.id))
        .collect();
    member_packages.sort_by(|left, right| left.name.cmp(&right.name));

    let mut members_by_id = BTreeMap::new();
    let mut ordered_ids = Vec::with_capacity(member_packages.len());
    let mut id_by_dir = BTreeMap::new();
    let mut id_by_name = BTreeMap::new();

    for pkg in &member_packages {
        let info = inspect_member_manifest(pkg, violations)?;
        id_by_dir.extend([(info.manifest_dir.clone(), info.id.clone())]);
        id_by_name.extend([(info.name.clone(), info.id.clone())]);
        ordered_ids.push(info.id.clone());
        members_by_id.extend([(info.id.clone(), info)]);
    }

    let resolve = metadata
        .resolve
        .as_ref()
        .ok_or(ArchCheckError::MissingResolveGraph)?;

    let mut direct_normal: BTreeMap<PackageId, BTreeSet<PackageId>> = BTreeMap::new();
    let mut direct_non_dev: BTreeMap<PackageId, BTreeMap<PackageId, BTreeSet<NonDevDepKind>>> =
        BTreeMap::new();

    for node in &resolve.nodes {
        if !members_by_id.contains_key(&node.id) {
            continue;
        }
        for dep in &node.deps {
            if !members_by_id.contains_key(&dep.pkg) {
                continue;
            }
            if dep.dep_kinds.is_empty() {
                record_dep_edge(
                    &node.id,
                    &dep.pkg,
                    DependencyKind::Normal,
                    &mut direct_normal,
                    &mut direct_non_dev,
                );
            } else {
                for dep_kind in &dep.dep_kinds {
                    record_dep_edge(
                        &node.id,
                        &dep.pkg,
                        dep_kind.kind,
                        &mut direct_normal,
                        &mut direct_non_dev,
                    );
                }
            }
        }
    }

    for pkg in &member_packages {
        for dep in &pkg.dependencies {
            if dep.source.is_some() {
                continue;
            }
            let target_id = dep
                .path
                .as_ref()
                .and_then(|path| id_by_dir.get(path.as_std_path()))
                .or_else(|| id_by_name.get(&dep.name));
            if let Some(target_id) = target_id {
                record_dep_edge(
                    &pkg.id,
                    target_id,
                    dep.kind,
                    &mut direct_normal,
                    &mut direct_non_dev,
                );
            }
        }
    }

    Ok(WorkspaceGraph {
        members_by_id,
        ordered_ids,
        direct_normal,
        direct_non_dev,
    })
}

pub fn find_forbidden_dependency_paths(
    graph: &WorkspaceGraph,
    start_id: &PackageId,
    start_name: &str,
    is_forbidden: fn(CrateRole) -> bool,
    expansion: ExpansionPolicy,
) -> Vec<ForbiddenDependencyHit> {
    let mut hits = Vec::new();
    let mut visited: BTreeSet<PackageId> = BTreeSet::new();
    visited.extend([start_id.clone()]);
    let mut queue: VecDeque<(PackageId, Vec<String>)> = VecDeque::new();
    queue.push_back((start_id.clone(), vec![start_name.to_owned()]));

    while let Some((current_id, current_path)) = queue.pop_front() {
        let Some(neighbors) = graph.direct_non_dev.get(&current_id) else {
            continue;
        };
        for next_id in neighbors.keys() {
            if !visited.insert(next_id.clone()) {
                continue;
            }
            let Some(next_member) = graph.members_by_id.get(next_id) else {
                continue;
            };
            let mut next_path = current_path.clone();
            next_path.push(next_member.name.clone());

            if let Some(next_meta) = next_member.uvr {
                if is_forbidden(next_meta.role) {
                    hits.push(ForbiddenDependencyHit {
                        target_name: next_member.name.clone(),
                        target_role: next_meta.role,
                        path: next_path,
                    });
                    continue;
                }
                if matches!(expansion, ExpansionPolicy::StopAtRegistry)
                    && next_meta.role == CrateRole::Registry
                {
                    continue;
                }
            }

            queue.push_back((next_id.clone(), next_path));
        }
    }

    hits
}
