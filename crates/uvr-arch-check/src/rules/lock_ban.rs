// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use cargo_metadata::Metadata;
use serde::Deserialize;

use crate::error::ArchCheckError;
use crate::manifest::{LintConfig, LintLevel, WorkspaceSection, read_toml};

use super::lock_ban_scan::scan_forbidden_suppressions;
use super::violations::{ClippyBanKind, Violation};

pub const ROOT_CLIPPY_CONFIG: &str = "clippy.toml";
pub const ACTOR_CLIPPY_CONFIG: &str = "crates/uvr-actor/clippy.toml";

pub const MANDATORY_DISALLOWED_TYPES: &[&str] = &[
    "std::sync::Mutex",
    "std::sync::RwLock",
    "std::sync::Condvar",
    "std::sync::OnceLock",
    "std::sync::LazyLock",
    "std::sync::Once",
    "std::sync::Barrier",
    "std::cell::RefCell",
    "std::cell::Cell",
    "std::cell::UnsafeCell",
    "std::cell::OnceCell",
    "std::cell::LazyCell",
];

pub const MANDATORY_DISALLOWED_METHODS: &[&str] = &[
    "std::thread::sleep",
    "std::thread::sleep_ms",
    "std::thread::yield_now",
    "std::thread::park_timeout",
    "std::hint::spin_loop",
    "std::sync::atomic::spin_loop_hint",
    "std::sync::mpsc::Receiver::try_recv",
    "std::sync::mpsc::Receiver::try_iter",
    "std::sync::mpsc::Receiver::recv_timeout",
    "std::sync::Condvar::wait_timeout",
    "std::sync::Condvar::wait_timeout_while",
    "std::sync::Condvar::wait_timeout_ms",
    "std::sync::Mutex::try_lock",
    "std::sync::RwLock::try_read",
    "std::sync::RwLock::try_write",
    "std::mem::transmute",
    "std::mem::transmute_copy",
];

const MANDATORY_WORKSPACE_CLIPPY_LINTS: &[&str] = &["disallowed_types", "disallowed_methods"];

pub const TEMPORARY_LOCK_MIGRATION_ALLOWLIST: &[&str] = &[
    "crates/controller-core/clippy.toml",
    "crates/controller-hid-054c/clippy.toml",
    "crates/uvr-audio-pipewire/clippy.toml",
    "crates/uvr-gfx-probe/clippy.toml",
    "crates/uvr-gfx-vulkan/clippy.toml",
    "crates/uvr-hle-audio/clippy.toml",
    "crates/uvr-hle-d3d12x/clippy.toml",
    "crates/uvr-hle-input/clippy.toml",
    "crates/uvr-hle-user/clippy.toml",
    "crates/uvr-hle-xcrdapi/clippy.toml",
    "crates/uvr-hle-xg/clippy.toml",
    "crates/uvr-hle-xmem/clippy.toml",
    "crates/uvr-runtime/clippy.toml",
    "crates/uvr-shader-tiers/clippy.toml",
];

#[derive(Debug, Deserialize)]
struct ClippyConfigFile {
    #[serde(default, rename = "disallowed-types")]
    disallowed_types: Vec<DisallowedEntry>,
    #[serde(default, rename = "disallowed-methods")]
    disallowed_methods: Vec<DisallowedEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum DisallowedEntry {
    Path(String),
    Detailed { path: String },
}

impl DisallowedEntry {
    fn path(&self) -> &str {
        match self {
            Self::Path(path) | Self::Detailed { path } => path.as_str(),
        }
    }
}

fn normalize_rel_path(path: &Path) -> Result<String, ArchCheckError> {
    let mut parts = Vec::new();
    for component in path.components() {
        let Some(part) = component.as_os_str().to_str() else {
            return Err(ArchCheckError::NonUtf8Path {
                path: path.to_path_buf(),
            });
        };
        parts.push(part);
    }
    Ok(parts.join("/"))
}

fn should_skip_workspace_root_dir(name: &str) -> bool {
    matches!(name, ".git" | "target" | ".direnv" | ".cache")
}

fn read_sorted_entries(dir: &Path) -> Result<Vec<(PathBuf, fs::FileType, String)>, ArchCheckError> {
    let entries = fs::read_dir(dir).map_err(|source| ArchCheckError::ReadDirectory {
        path: dir.to_path_buf(),
        source,
    })?;
    let mut items = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| ArchCheckError::ReadDirectory {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|source| ArchCheckError::ReadDirectory {
                path: path.clone(),
                source,
            })?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            return Err(ArchCheckError::NonUtf8Path { path });
        };
        items.push((path, file_type, name.to_owned()));
    }
    items.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(items)
}

fn collect_clippy_configs(
    workspace_root: &Path,
    dir: &Path,
    is_workspace_root: bool,
    found: &mut Vec<String>,
) -> Result<(), ArchCheckError> {
    for (path, file_type, name) in read_sorted_entries(dir)? {
        if file_type.is_dir() {
            if is_workspace_root && should_skip_workspace_root_dir(&name) {
                continue;
            }
            collect_clippy_configs(workspace_root, &path, false, found)?;
        } else if (file_type.is_file() || (file_type.is_symlink() && path.is_file()))
            && matches!(name.as_str(), "clippy.toml" | ".clippy.toml")
            && let Ok(rel) = path.strip_prefix(workspace_root)
        {
            found.push(normalize_rel_path(rel)?);
        }
    }
    Ok(())
}

fn collect_rust_sources(
    dir: &Path,
    is_workspace_root: bool,
    found: &mut BTreeSet<PathBuf>,
) -> Result<(), ArchCheckError> {
    for (path, file_type, name) in read_sorted_entries(dir)? {
        if file_type.is_dir() {
            if is_workspace_root && should_skip_workspace_root_dir(&name) {
                continue;
            }
            collect_rust_sources(&path, false, found)?;
        } else if (file_type.is_file() || (file_type.is_symlink() && path.is_file()))
            && path.extension().and_then(|ext| ext.to_str()) == Some("rs")
        {
            found.extend([path]);
        }
    }
    Ok(())
}

fn check_root_clippy_contents(
    root_config_path: &Path,
    violations: &mut Vec<Violation>,
) -> Result<(), ArchCheckError> {
    let parsed: ClippyConfigFile = read_toml(root_config_path)?;
    let configured_types: BTreeSet<&str> = parsed
        .disallowed_types
        .iter()
        .map(DisallowedEntry::path)
        .collect();
    let configured_methods: BTreeSet<&str> = parsed
        .disallowed_methods
        .iter()
        .map(DisallowedEntry::path)
        .collect();

    for &required in MANDATORY_DISALLOWED_TYPES {
        if !configured_types.contains(required) {
            violations.push(Violation::MissingMandatoryClippyBan {
                path: PathBuf::from(ROOT_CLIPPY_CONFIG),
                kind: ClippyBanKind::DisallowedType,
                item: required.to_owned(),
            });
        }
    }
    for &required in MANDATORY_DISALLOWED_METHODS {
        if !configured_methods.contains(required) {
            violations.push(Violation::MissingMandatoryClippyBan {
                path: PathBuf::from(ROOT_CLIPPY_CONFIG),
                kind: ClippyBanKind::DisallowedMethod,
                item: required.to_owned(),
            });
        }
    }
    Ok(())
}

fn check_workspace_clippy_lints(workspace: &WorkspaceSection, violations: &mut Vec<Violation>) {
    for &lint_name in MANDATORY_WORKSPACE_CLIPPY_LINTS {
        let actual = workspace
            .lints
            .as_ref()
            .and_then(|lints| lints.clippy.get(lint_name))
            .map(LintConfig::normalize)
            .map(|cfg| cfg.level);
        if !matches!(actual, Some(LintLevel::Deny | LintLevel::Forbid)) {
            violations.push(Violation::MissingOrWeakWorkspaceLockBanLint {
                lint: lint_name.to_owned(),
                actual,
            });
        }
    }
}

pub fn check_lock_ban(
    workspace_root: &Path,
    workspace: &WorkspaceSection,
    metadata: &Metadata,
    migration_allowlist: &[&str],
    violations: &mut Vec<Violation>,
) -> Result<(), ArchCheckError> {
    let mut allowed_configs = BTreeSet::new();
    allowed_configs.extend([ROOT_CLIPPY_CONFIG, ACTOR_CLIPPY_CONFIG]);
    for &entry in migration_allowlist {
        allowed_configs.extend([entry]);
    }

    let mut found_configs = Vec::new();
    collect_clippy_configs(workspace_root, workspace_root, true, &mut found_configs)?;
    found_configs.sort();

    for rel in &found_configs {
        if !allowed_configs.contains(rel.as_str()) {
            violations.push(Violation::UnauthorizedClippyConfig {
                path: PathBuf::from(rel),
            });
        }
    }

    let root_config_path = workspace_root.join(ROOT_CLIPPY_CONFIG);
    if root_config_path.is_file() {
        check_root_clippy_contents(&root_config_path, violations)?;
    } else {
        violations.push(Violation::MissingRequiredClippyConfig {
            path: PathBuf::from(ROOT_CLIPPY_CONFIG),
        });
    }

    check_workspace_clippy_lints(workspace, violations);

    let has_actor_crate = workspace_root.join("crates/uvr-actor/Cargo.toml").is_file();
    if has_actor_crate && !workspace_root.join(ACTOR_CLIPPY_CONFIG).is_file() {
        violations.push(Violation::MissingRequiredClippyConfig {
            path: PathBuf::from(ACTOR_CLIPPY_CONFIG),
        });
    }

    let mut sorted_allowlist: Vec<&str> = migration_allowlist.to_vec();
    sorted_allowlist.sort_unstable();
    for entry in sorted_allowlist {
        if !workspace_root.join(entry).is_file() {
            violations.push(Violation::StaleLockMigrationAllowlistEntry {
                path: PathBuf::from(entry),
            });
        }
    }

    let mut member_roots = BTreeSet::new();
    for package in metadata.workspace_packages() {
        let manifest_path = package.manifest_path.as_std_path();
        let member_dir =
            manifest_path
                .parent()
                .ok_or_else(|| ArchCheckError::MissingManifestParent {
                    path: manifest_path.to_path_buf(),
                })?;
        member_roots.extend([member_dir.to_path_buf()]);
    }

    let mut rust_files = BTreeSet::new();
    for member_root in member_roots {
        collect_rust_sources(&member_root, member_root == workspace_root, &mut rust_files)?;
    }

    for path in rust_files {
        let content = fs::read_to_string(&path).map_err(|source| ArchCheckError::ReadSource {
            path: path.clone(),
            source,
        })?;
        let rel = path.strip_prefix(workspace_root).unwrap_or(&path);
        scan_forbidden_suppressions(rel, &content, violations);
    }

    Ok(())
}
