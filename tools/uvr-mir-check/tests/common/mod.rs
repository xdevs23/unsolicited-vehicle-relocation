// SPDX-License-Identifier: MIT

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_mir_check::cli::CheckConfig;
use uvr_mir_check::error::MirCheckError;
use uvr_mir_check::reachability::ReachabilityVerdict;
use uvr_mir_check::runner::check_workspace;

static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

pub struct FixtureWorkspace {
    root: PathBuf,
}

impl FixtureWorkspace {
    pub fn new(label: &str) -> Self {
        let seq = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let root = env::temp_dir().join(format!("uvr-mir-fixture-{label}-{pid}-{seq}"));
        let created = fs::create_dir_all(&root);
        let Ok(()) = created else {
            panic!(
                "failed to create fixture dir {}: {created:?}",
                root.display()
            );
        };
        Self { root }
    }

    pub fn manifest_path(&self) -> PathBuf {
        self.root.join("Cargo.toml")
    }

    pub fn write_file(&self, rel: &str, content: &str) {
        let path = self.root.join(rel);
        if let Some(parent) = path.parent() {
            let created = fs::create_dir_all(parent);
            let Ok(()) = created else {
                panic!(
                    "failed to create fixture parent dir {}: {created:?}",
                    parent.display()
                );
            };
        }
        let written = fs::write(&path, content);
        let Ok(()) = written else {
            panic!("failed to write fixture {}: {written:?}", path.display());
        };
    }

    pub fn run(&self) -> Result<ReachabilityVerdict, MirCheckError> {
        check_workspace(&CheckConfig {
            manifest_path: Some(self.manifest_path()),
            offline: true,
            locked: false,
            driver_path: None,
            target_dir: None,
        })
    }
}

impl Drop for FixtureWorkspace {
    fn drop(&mut self) {
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!(
                "uvr-mir-check: failed to remove fixture dir {}: {err}",
                self.root.display()
            );
        }
    }
}
