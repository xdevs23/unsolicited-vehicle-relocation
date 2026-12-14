// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::PathBuf;

fn is_valid_crate_ident(ident: &str) -> bool {
    let mut chars = ident.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_lowercase() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn parse_module_dependencies(content: &str) -> Result<Vec<String>, io::Error> {
    let mut modules = BTreeSet::new();
    let mut in_dependencies = false;

    for raw_line in content.lines() {
        let trimmed = raw_line.split('#').next().unwrap_or("").trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(header) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            let section = header.trim();
            if section == "dependencies" {
                in_dependencies = true;
                continue;
            }
            if let Some(sub) = section.strip_prefix("dependencies.") {
                in_dependencies = false;
                let dep_name = sub.trim().trim_matches('"');
                if let Some(ident) = controller_module_ident(dep_name)?
                    && !modules.insert(ident)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("duplicate controller dependency: {dep_name}"),
                    ));
                }
                continue;
            }
            in_dependencies = false;
            continue;
        }
        if !in_dependencies {
            continue;
        }
        let Some((lhs, _)) = trimmed.split_once('=') else {
            continue;
        };
        let dep_name = lhs.split('.').next().unwrap_or("").trim().trim_matches('"');
        if let Some(ident) = controller_module_ident(dep_name)?
            && !modules.insert(ident)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("duplicate controller dependency: {dep_name}"),
            ));
        }
    }

    Ok(modules.into_iter().collect())
}

fn controller_module_ident(dep_name: &str) -> Result<Option<String>, io::Error> {
    if !dep_name.starts_with("controller-") || dep_name == "controller-core" {
        return Ok(None);
    }
    let ident = dep_name.replace('-', "_");
    if !is_valid_crate_ident(&ident) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid controller dependency identifier: {dep_name}"),
        ));
    }
    Ok(Some(ident))
}

fn generate_registry_source(modules: &[String]) -> Result<String, std::fmt::Error> {
    let mut out = String::new();
    let cfg_param = if modules.is_empty() { "_cfg" } else { "cfg" };
    writeln!(
        out,
        "#[must_use]\npub fn host_modules({cfg_param}: &controller_core::HostConfig) -> Vec<Box<dyn controller_core::HostModule>> {{"
    )?;
    if modules.is_empty() {
        writeln!(out, "    Vec::new()")?;
    } else {
        writeln!(out, "    vec![")?;
        for crate_name in modules {
            writeln!(out, "        Box::new({crate_name}::host_module(cfg)),")?;
        }
        writeln!(out, "    ]")?;
    }
    writeln!(out, "}}\n")?;

    writeln!(
        out,
        "#[must_use]\npub fn guest_modules({cfg_param}: &controller_core::GuestConfig) -> Vec<Box<dyn controller_core::GuestModule>> {{"
    )?;
    if modules.is_empty() {
        writeln!(out, "    Vec::new()")?;
    } else {
        writeln!(out, "    vec![")?;
        for crate_name in modules {
            writeln!(out, "        Box::new({crate_name}::guest_module(cfg)),")?;
        }
        writeln!(out, "    ]")?;
    }
    writeln!(out, "}}")?;
    Ok(out)
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=Cargo.toml");
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("missing CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?);
    let manifest_path = manifest_dir.join("Cargo.toml");
    let content = fs::read_to_string(&manifest_path)?;
    let modules = parse_module_dependencies(&content)?;
    let generated = generate_registry_source(&modules)?;
    fs::write(out_dir.join("registry.rs"), generated)?;
    Ok(())
}
