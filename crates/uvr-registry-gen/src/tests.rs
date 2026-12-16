// SPDX-License-Identifier: MIT

use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::manifest::find_workspace_root;
use crate::{CrateLayer, CrateRole, MetadataErrorKind, RegistryGenError, generate_from_manifest};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempWorkspace {
    root: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Self {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let raw_root = std::env::temp_dir().join(format!("uvr-reg-gen-{label}-{pid}-{seq}"));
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
        Self { root }
    }

    fn write_file(&self, rel: &str, content: &str) {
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

    fn write_manifest(&self, rel: &str, content: &str) -> PathBuf {
        self.write_file(rel, content);
        self.root.join(rel)
    }

    fn root(&self) -> &Path {
        &self.root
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

fn write_crate(ws: &TempWorkspace, rel_dir: &str, name: &str, role: &str, layer: &str) {
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"{role}\"\nlayer = \"{layer}\"\n"
    );
    ws.write_file(&format!("{rel_dir}/Cargo.toml"), &manifest);
}

#[test]
fn generates_zero_one_and_multiple_implementations_and_removes_deleted_deps() {
    let ws = TempWorkspace::new("add-remove");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nmembers = []\n\n[workspace.dependencies]\nuvr-registry-core = { path = \"crates/uvr-registry-core\" }\nhle-beta = { path = \"crates/hle-beta\" }\nhle-alpha = { path = \"crates/hle-alpha\" }\n",
    );
    write_crate(
        &ws,
        "crates/uvr-registry-core",
        "uvr-registry-core",
        "core",
        "registry",
    );
    write_crate(
        &ws,
        "crates/hle-alpha",
        "hle-alpha",
        "implementation",
        "hle",
    );
    write_crate(&ws, "crates/hle-beta", "hle-beta", "implementation", "hle");

    let reg_manifest = ws.write_manifest(
        "crates/uvr-hle-registry/Cargo.toml",
        "[package]\nname = \"uvr-hle-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n\n[dependencies]\nuvr-registry-core = { workspace = true }\n",
    );

    let empty = generate_from_manifest(&reg_manifest, ws.root());
    let Ok(gen_empty) = empty else {
        panic!("unexpected error generating empty registry: {empty:?}");
    };
    assert_eq!(gen_empty.layer, CrateLayer::Hle);
    assert_eq!(gen_empty.implementations, Vec::<String>::new());
    assert!(gen_empty.source.contains(
        "pub fn register_all(store: &mut uvr_registry_core::LayerStore) -> &mut uvr_registry_core::LayerStore {\n    store\n}"
    ));
    assert!(!gen_empty.source.contains("(_store:"));
    assert!(
        gen_empty
            .source
            .contains("pub fn build_store() -> uvr_registry_core::LayerStore")
    );

    ws.write_file(
        "crates/uvr-hle-registry/Cargo.toml",
        "[package]\nname = \"uvr-hle-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n\n[dependencies]\nuvr-registry-core = { workspace = true }\nhle-beta = { workspace = true }\nhle-alpha = { path = \"../hle-alpha\" }\n",
    );

    let two = generate_from_manifest(&reg_manifest, ws.root());
    let Ok(gen_two) = two else {
        panic!("unexpected error generating two-impl registry: {two:?}");
    };
    assert_eq!(
        gen_two.implementations,
        vec![String::from("hle_alpha"), String::from("hle_beta")]
    );
    assert!(gen_two.source.contains("hle_alpha::register(store);"));
    assert!(gen_two.source.contains("hle_beta::register(store);"));
    let alpha_pos = gen_two.source.find("hle_alpha::register(store);");
    let beta_pos = gen_two.source.find("hle_beta::register(store);");
    assert!(alpha_pos < beta_pos);
    assert!(gen_two.watched_paths.contains(&reg_manifest));
    assert!(
        gen_two
            .watched_paths
            .contains(&ws.root().join("Cargo.toml"))
    );
    assert!(
        gen_two
            .watched_paths
            .contains(&ws.root().join("crates/hle-alpha/Cargo.toml"))
    );
    assert!(
        gen_two
            .watched_paths
            .contains(&ws.root().join("crates/hle-beta/Cargo.toml"))
    );

    ws.write_file(
        "crates/uvr-hle-registry/Cargo.toml",
        "[package]\nname = \"uvr-hle-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n\n[dependencies]\nuvr-registry-core = { workspace = true }\nhle-alpha = { workspace = true }\n",
    );

    let one = generate_from_manifest(&reg_manifest, ws.root());
    let Ok(gen_one) = one else {
        panic!("unexpected error generating one-impl registry: {one:?}");
    };
    assert_eq!(gen_one.implementations, vec![String::from("hle_alpha")]);
    assert!(gen_one.source.contains("hle_alpha::register(store);"));
    assert!(!gen_one.source.contains("hle_beta::register(store);"));
}

#[test]
fn rejects_cross_layer_implementation_dependency() {
    let ws = TempWorkspace::new("layer-mismatch");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nmembers = []\n\n[workspace.dependencies]\nshader-impl = { path = \"crates/shader-impl\" }\n",
    );
    write_crate(
        &ws,
        "crates/shader-impl",
        "shader-impl",
        "implementation",
        "shader",
    );
    let reg_manifest = ws.write_manifest(
        "crates/uvr-gfx-registry/Cargo.toml",
        "[package]\nname = \"uvr-gfx-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"graphics\"\n\n[dependencies]\nshader-impl = { workspace = true }\n",
    );

    let result = generate_from_manifest(&reg_manifest, ws.root());
    assert!(matches!(
        result,
        Err(RegistryGenError::LayerMismatch {
            ref dependency,
            expected: CrateLayer::Graphics,
            actual: CrateLayer::Shader,
        }) if dependency == "shader-impl"
    ));
}

#[test]
fn rejects_invalid_ident_and_non_registry_role() {
    let ws = TempWorkspace::new("invalid-ident");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nmembers = []\n\n[workspace.dependencies]\nBadName = { path = \"crates/bad\" }\n",
    );
    write_crate(&ws, "crates/bad", "BadName", "implementation", "shader");
    let reg_manifest = ws.write_manifest(
        "crates/uvr-shader-registry/Cargo.toml",
        "[package]\nname = \"uvr-shader-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"shader\"\n\n[dependencies]\nBadName = { workspace = true }\n",
    );

    let result = generate_from_manifest(&reg_manifest, ws.root());
    assert!(matches!(
        result,
        Err(RegistryGenError::InvalidIdent { ref dependency }) if dependency == "BadName"
    ));

    let non_reg_manifest = ws.write_manifest(
        "crates/not-a-registry/Cargo.toml",
        "[package]\nname = \"not-a-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"core\"\nlayer = \"shader\"\n",
    );
    let role_err = generate_from_manifest(&non_reg_manifest, ws.root());
    assert!(matches!(
        role_err,
        Err(RegistryGenError::InvalidMetadata {
            reason: MetadataErrorKind::ExpectedRegistryRole {
                actual: CrateRole::Core,
            },
            ..
        })
    ));
}

#[test]
fn rejects_missing_uvr_metadata_and_missing_workspace() {
    let ws = TempWorkspace::new("missing-meta");
    ws.write_file(
        "Cargo.toml",
        "[package]\nname = \"not-a-ws\"\nversion = \"0.1.0\"\n",
    );

    let no_meta_reg = ws.write_manifest(
        "crates/no-meta-reg/Cargo.toml",
        "[package]\nname = \"no-meta-reg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    assert!(matches!(
        generate_from_manifest(&no_meta_reg, ws.root()),
        Err(RegistryGenError::InvalidMetadata {
            reason: MetadataErrorKind::MissingUvrMetadata,
            ..
        })
    ));

    let reg_manifest = ws.write_manifest(
        "crates/uvr-hle-registry/Cargo.toml",
        "[package]\nname = \"uvr-hle-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n",
    );
    assert!(matches!(
        generate_from_manifest(&reg_manifest, ws.root()),
        Err(RegistryGenError::InvalidMetadata {
            reason: MetadataErrorKind::MissingWorkspaceSection,
            ..
        })
    ));

    ws.write_file(
        "Cargo.toml",
        "[workspace]\nmembers = []\n\n[workspace.dependencies]\nplain-dep = { path = \"crates/plain-dep\" }\n",
    );
    ws.write_file(
        "crates/plain-dep/Cargo.toml",
        "[package]\nname = \"plain-dep\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    ws.write_file(
        "crates/uvr-hle-registry/Cargo.toml",
        "[package]\nname = \"uvr-hle-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n\n[dependencies]\nplain-dep = { workspace = true }\n",
    );
    assert!(matches!(
        generate_from_manifest(&reg_manifest, ws.root()),
        Err(RegistryGenError::InvalidMetadata {
            reason: MetadataErrorKind::MissingUvrMetadata,
            ..
        })
    ));
}

#[test]
fn rejects_duplicate_crate_ident_collision() {
    let ws = TempWorkspace::new("dup-ident");
    ws.write_file("Cargo.toml", "[workspace]\nmembers = []\n");
    write_crate(&ws, "crates/impl-a", "impl-a", "implementation", "hle");
    write_crate(&ws, "crates/impl-b", "impl-b", "implementation", "hle");

    let reg_manifest = ws.write_manifest(
        "crates/uvr-hle-registry/Cargo.toml",
        "[package]\nname = \"uvr-hle-registry\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n\n[dependencies]\nhle-dup = { package = \"impl-a\", path = \"../impl-a\" }\nhle_dup = { package = \"impl-b\", path = \"../impl-b\" }\n",
    );

    let result = generate_from_manifest(&reg_manifest, ws.root());
    assert!(matches!(
        result,
        Err(RegistryGenError::DuplicateCrateIdent { ref dependency }) if dependency == "hle_dup"
    ));
}

#[test]
fn rejects_optional_and_target_scoped_implementations() {
    let ws = TempWorkspace::new("opt-and-target");
    ws.write_file(
        "Cargo.toml",
        "[workspace]\nmembers = []\n\n[workspace.dependencies]\nhle-opt = { path = \"crates/hle-opt\" }\nhle-core = { path = \"crates/hle-core\" }\n",
    );
    write_crate(&ws, "crates/hle-opt", "hle-opt", "implementation", "hle");
    write_crate(&ws, "crates/hle-core", "hle-core", "core", "hle");

    let opt_reg = ws.write_manifest(
        "crates/opt-reg/Cargo.toml",
        "[package]\nname = \"opt-reg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n\n[dependencies]\nhle-opt = { workspace = true, optional = true }\n",
    );
    assert!(matches!(
        generate_from_manifest(&opt_reg, ws.root()),
        Err(RegistryGenError::OptionalImplementationNotSupported { ref dependency })
            if dependency == "hle-opt"
    ));

    let target_impl_reg = ws.write_manifest(
        "crates/target-impl-reg/Cargo.toml",
        "[package]\nname = \"target-impl-reg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n\n[target.'cfg(unix)'.dependencies]\nhle-opt = { workspace = true }\n",
    );
    assert!(matches!(
        generate_from_manifest(&target_impl_reg, ws.root()),
        Err(RegistryGenError::TargetImplementationNotSupported {
            ref target,
            ref dependency,
        }) if target == "cfg(unix)" && dependency == "hle-opt"
    ));

    let target_core_reg = ws.write_manifest(
        "crates/target-core-reg/Cargo.toml",
        "[package]\nname = \"target-core-reg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n\n[target.'cfg(unix)'.dependencies]\nhle-core = { workspace = true }\n",
    );
    let core_res = generate_from_manifest(&target_core_reg, ws.root());
    let Ok(gen_core) = core_res else {
        panic!("unexpected error for target-scoped core dep: {core_res:?}");
    };
    assert_eq!(gen_core.implementations, Vec::<String>::new());
    assert!(
        gen_core
            .watched_paths
            .contains(&ws.root().join("crates/hle-core/Cargo.toml"))
    );
}

#[test]
fn resolves_package_workspace_and_skips_unrelated_ancestor_manifests() {
    let ws = TempWorkspace::new("ws-discovery");
    ws.write_file("Cargo.toml", "[workspace]\nmembers = []\n");
    ws.write_file(
        "sub/Cargo.toml",
        "[package]\nname = \"unrelated\"\nversion = \"0.1.0\"\n",
    );
    ws.write_file(
        "sub/member/Cargo.toml",
        "[package]\nname = \"member\"\nversion = \"0.1.0\"\n",
    );

    let found = find_workspace_root(&ws.root().join("sub/member"));
    let Ok(found_root) = found else {
        panic!("expected workspace root above unrelated ancestor: {found:?}");
    };
    assert_eq!(found_root, ws.root());

    ws.write_file("explicit-ws/Cargo.toml", "[workspace]\nmembers = []\n");
    ws.write_file(
        "detached/member/Cargo.toml",
        "[package]\nname = \"detached\"\nversion = \"0.1.0\"\nworkspace = \"../../explicit-ws\"\n",
    );
    let explicit = find_workspace_root(&ws.root().join("detached/member"));
    let Ok(explicit_root) = explicit else {
        panic!("expected explicit package.workspace root: {explicit:?}");
    };
    let canon = fs::canonicalize(&explicit_root);
    let Ok(canon_root) = canon else {
        panic!("failed to canonicalize explicit root: {canon:?}");
    };
    assert_eq!(canon_root, ws.root().join("explicit-ws"));
}

#[test]
fn rejects_manifest_path_without_parent_and_non_utf8_watched_path() {
    let ws = TempWorkspace::new("path-validation");
    ws.write_file("Cargo.toml", "[workspace]\nmembers = []\n");

    assert!(matches!(
        generate_from_manifest(Path::new("/"), ws.root()),
        Err(RegistryGenError::InvalidManifestPath { .. })
    ));

    let bad_dir = ws.root().join(OsStr::from_bytes(b"bad-\xff-dir"));
    let created = fs::create_dir_all(&bad_dir);
    let Ok(()) = created else {
        panic!("failed to create non-utf8 dir: {created:?}");
    };
    let bad_manifest = bad_dir.join("Cargo.toml");
    let written = fs::write(
        &bad_manifest,
        "[package]\nname = \"bad-utf8\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.uvr]\nrole = \"registry\"\nlayer = \"hle\"\n",
    );
    let Ok(()) = written else {
        panic!("failed to write non-utf8 manifest: {written:?}");
    };

    assert!(matches!(
        generate_from_manifest(&bad_manifest, ws.root()),
        Err(RegistryGenError::NonUtf8Path { .. })
    ));
}
