// SPDX-License-Identifier: MIT

use std::fmt::Write as _;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use uvr_gfx_core::PipelineCacheIdentity;

pub(crate) fn cache_identity_stem(identity: &PipelineCacheIdentity) -> String {
    let mut uuid_hex = String::with_capacity(identity.cache_uuid.len() * 2);
    for byte in identity.cache_uuid {
        if let Err(err) = write!(&mut uuid_hex, "{byte:02x}") {
            eprintln!("uvr-shader-tiers: failed formatting cache uuid: {err}");
        }
    }
    format!(
        "{:04x}-{:04x}-{:08x}-{uuid_hex}",
        identity.vendor_id, identity.device_id, identity.driver_version
    )
}

pub(crate) fn remove_file_ignoring_not_found(path: &Path, label: &str) {
    if let Err(err) = fs::remove_file(path)
        && err.kind() != ErrorKind::NotFound
    {
        eprintln!(
            "uvr-shader-tiers: failed removing {label} {}: {err}",
            path.display()
        );
    }
}

pub(crate) fn cleanup_stale_temp_files(cache_dir: &Path) {
    let entries = match fs::read_dir(cache_dir) {
        Ok(iter) => iter,
        Err(err) if err.kind() == ErrorKind::NotFound => return,
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed scanning cache dir {} for stale temp files: {err}",
                cache_dir.display()
            );
            return;
        }
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        if let Some(name) = entry.file_name().to_str()
            && (name.contains(".tmp.")
                || path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp")))
        {
            remove_file_ignoring_not_found(&path, "temp cache");
        }
    }
}

fn is_managed_cache_entry(name: &str) -> Option<&str> {
    for suffix in [".vkcache", ".vkshards", ".winners", ".observed", ".stages"] {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Some(stem);
        }
    }
    None
}

pub(crate) fn prune_stale_identity_caches(cache_dir: &Path, identity: &PipelineCacheIdentity) {
    let entries = match fs::read_dir(cache_dir) {
        Ok(iter) => iter,
        Err(err) if err.kind() == ErrorKind::NotFound => return,
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed scanning cache dir {} for stale identity caches: {err}",
                cache_dir.display()
            );
            return;
        }
    };
    let device_prefix = format!("{:04x}-{:04x}-", identity.vendor_id, identity.device_id);
    let active_stem = cache_identity_stem(identity);
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some(stem) = is_managed_cache_entry(&name) else {
            continue;
        };
        if !stem.starts_with(&device_prefix) || stem == active_stem {
            continue;
        }
        let path = entry.path();
        if name.ends_with(".stages") || name.ends_with(".vkshards") {
            if let Err(err) = fs::remove_dir_all(&path)
                && err.kind() != ErrorKind::NotFound
            {
                eprintln!(
                    "uvr-shader-tiers: failed removing stale cache dir {}: {err}",
                    path.display()
                );
            }
        } else {
            remove_file_ignoring_not_found(&path, "stale cache");
        }
    }
}
