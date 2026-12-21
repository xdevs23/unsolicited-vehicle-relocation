// SPDX-License-Identifier: MIT

mod boundaries;
mod lock_ban;
mod manifest;
mod standalone_tools;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::ArchCheckError;
use crate::rules::lock_ban::{MANDATORY_DISALLOWED_METHODS, MANDATORY_DISALLOWED_TYPES};
use crate::rules::{CheckConfig, CheckVerdict, check_workspace};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempWorkspace {
    root: PathBuf,
}

impl TempWorkspace {
    pub(super) fn new(label: &str) -> Self {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let raw_root = std::env::temp_dir().join(format!("uvr-arch-check-{label}-{pid}-{seq}"));
        let created = fs::create_dir_all(&raw_root);
        let Ok(()) = created else {
            panic!(
                "failed to create temp workspace {}: {created:?}",
                raw_root.display()
            );
        };
        let canonical = fs::canonicalize(&raw_root);
        let Ok(root) = canonical else {
            panic!(
                "failed to canonicalize temp workspace {}: {canonical:?}",
                raw_root.display()
            );
        };
        let ws = Self { root };
        ws.write_file("clippy.toml", &standard_clippy_toml());
        ws
    }

    pub(super) fn root(&self) -> &std::path::Path {
        &self.root
    }

    pub(super) fn remove_file(&self, rel: &str) {
        let path = self.root.join(rel);
        let removed = fs::remove_file(&path);
        let Ok(()) = removed else {
            panic!("failed to remove {}: {removed:?}", path.display());
        };
    }

    pub(super) fn write_file(&self, rel: &str, content: &str) {
        let path = self.root.join(rel);
        if let Some(parent) = path.parent() {
            let created = fs::create_dir_all(parent);
            let Ok(()) = created else {
                panic!(
                    "failed to create parent dir {}: {created:?}",
                    parent.display()
                );
            };
        }
        let written = fs::write(&path, content);
        let Ok(()) = written else {
            panic!("failed to write {}: {written:?}", path.display());
        };
    }

    pub(super) fn write_lib_crate(&self, dir: &str, manifest: &str) {
        self.write_file(&format!("{dir}/Cargo.toml"), manifest);
        self.write_file(&format!("{dir}/src/lib.rs"), "");
    }

    pub(super) fn manifest_path(&self) -> PathBuf {
        self.root.join("Cargo.toml")
    }

    pub(super) fn check(&self) -> Result<CheckVerdict, ArchCheckError> {
        self.check_with_allowlist(&[])
    }

    pub(super) fn check_with_allowlist(
        &self,
        lock_migration_allowlist: &'static [&'static str],
    ) -> Result<CheckVerdict, ArchCheckError> {
        check_workspace(&CheckConfig {
            manifest_path: Some(self.manifest_path()),
            offline: true,
            locked: false,
            lock_migration_allowlist,
        })
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!(
                "failed to remove temp workspace {}: {err}",
                self.root.display()
            );
        }
    }
}

pub(super) fn standard_workspace_toml(members: &[&str], extra_deps: &str) -> String {
    let mut out = String::from("[workspace]\nresolver = \"2\"\nmembers = [\n");
    for member in members {
        out.push_str("    \"");
        out.push_str(member);
        out.push_str("\",\n");
    }
    out.push_str("]\n\n[workspace.package]\nversion = \"0.1.0\"\nedition = \"2024\"\nlicense = \"MIT\"\n\n[workspace.dependencies]\n");
    out.push_str(extra_deps);
    out.push_str("\n[workspace.lints.rust]\nunused_results = \"deny\"\n\n[workspace.lints.clippy]\ndisallowed_types = \"deny\"\ndisallowed_methods = \"deny\"\n");
    out
}

pub(super) fn standard_clippy_toml() -> String {
    let mut out = String::from("disallowed-types = [\n");
    for item in MANDATORY_DISALLOWED_TYPES {
        out.push_str("    \"");
        out.push_str(item);
        out.push_str("\",\n");
    }
    out.push_str("]\ndisallowed-methods = [\n");
    for item in MANDATORY_DISALLOWED_METHODS {
        out.push_str("    \"");
        out.push_str(item);
        out.push_str("\",\n");
    }
    out.push_str("]\n");
    out
}

pub(super) fn standard_member_toml(
    name: &str,
    role: &str,
    layer: &str,
    extra_sections: &str,
) -> String {
    format!(
        "[package]\nname = \"{name}\"\nversion.workspace = true\nedition.workspace = true\nlicense.workspace = true\n\n[package.metadata.uvr]\nrole = \"{role}\"\nlayer = \"{layer}\"\n\n{extra_sections}\n[lints]\nworkspace = true\n"
    )
}
