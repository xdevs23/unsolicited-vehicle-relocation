// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::env;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use quick_xml::Reader;
use quick_xml::events::Event;

const BYTES_PER_MIB: u64 = 1024 * 1024;
pub(crate) const GAME_CONFIG_FILENAME: &str = "microsoftgame.config";
const DEFAULT_PACKAGE_IDENTIFIER: &str = "00000000";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TitleConfig {
    pub(crate) title_id: Option<u32>,
    pub(crate) store_id: Option<String>,
    pub(crate) storage_quota_bytes: Option<u64>,
    pub(crate) package_root: Option<PathBuf>,
}

impl TitleConfig {
    #[must_use]
    pub(crate) fn from_env() -> Self {
        let root = env::var_os("UVR_GAME_DIR")
            .filter(|raw| !raw.is_empty())
            .map(PathBuf::from)
            .and_then(|path| {
                if path.is_dir() {
                    Some(path)
                } else {
                    path.parent().map(Path::to_path_buf)
                }
            })
            .or_else(|| env::current_dir().ok());
        match root {
            Some(dir) => Self::from_dir(&dir),
            None => Self::default(),
        }
    }

    #[must_use]
    pub(crate) fn from_dir(dir: &Path) -> Self {
        let package_root = dir.is_dir().then(|| dir.to_path_buf());
        let mut config = Self {
            package_root,
            ..Self::default()
        };
        let Some(config_path) = find_game_config(dir) else {
            return config;
        };
        let xml = match fs::read_to_string(&config_path) {
            Ok(xml) => xml,
            Err(err) => {
                eprintln!(
                    "uvr-hle-user: failed to read title config {}: {err}",
                    config_path.display()
                );
                return config;
            }
        };
        if let Err(err) = parse_game_config_xml(&xml, &mut config) {
            eprintln!(
                "uvr-hle-user: failed to parse title config {}: {err}",
                config_path.display()
            );
        }
        config
    }

    #[must_use]
    pub(crate) fn package_identifier(&self) -> String {
        match self.title_id {
            Some(id) => format!("{id:08X}"),
            None => String::from(DEFAULT_PACKAGE_IDENTIFIER),
        }
    }
}

fn find_game_config(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case(GAME_CONFIG_FILENAME))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveField {
    TitleId,
    StoreId,
    PersistentStorageQuotaMb,
}

fn classify_stack(stack: &[String]) -> Option<ActiveField> {
    let last = stack.last()?;
    if last.eq_ignore_ascii_case("TitleId") {
        return Some(ActiveField::TitleId);
    }
    if last.eq_ignore_ascii_case("StoreId") {
        return Some(ActiveField::StoreId);
    }
    let in_persistent_storage = stack
        .len()
        .checked_sub(2)
        .and_then(|idx| stack.get(idx))
        .is_some_and(|parent| parent.eq_ignore_ascii_case("PersistentLocalStorage"));
    if in_persistent_storage
        && (last.eq_ignore_ascii_case("SizeMB") || last.eq_ignore_ascii_case("GrowableToMB"))
    {
        return Some(ActiveField::PersistentStorageQuotaMb);
    }
    None
}

fn apply_field(field: ActiveField, raw: &str, out: &mut TitleConfig) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    match field {
        ActiveField::TitleId => {
            if out.title_id.is_none()
                && let Ok(parsed) = u32::from_str_radix(trimmed, 16)
            {
                out.title_id = Some(parsed);
            }
        }
        ActiveField::StoreId => {
            if out.store_id.is_none() {
                out.store_id = Some(trimmed.to_owned());
            }
        }
        ActiveField::PersistentStorageQuotaMb => {
            if let Ok(megabytes) = trimmed.parse::<u64>()
                && let Some(bytes) = megabytes.checked_mul(BYTES_PER_MIB)
            {
                out.storage_quota_bytes = Some(
                    out.storage_quota_bytes
                        .map_or(bytes, |existing| existing.max(bytes)),
                );
            }
        }
    }
}

fn parse_game_config_xml(xml: &str, out: &mut TitleConfig) -> Result<(), quick_xml::Error> {
    let mut reader = Reader::from_str(xml);
    let mut stack: Vec<String> = Vec::new();
    let mut active: Option<ActiveField> = None;
    let mut text_buf = String::new();
    loop {
        match reader.read_event() {
            Ok(Event::Start(ev)) => {
                let name = String::from_utf8_lossy(ev.local_name().as_ref()).into_owned();
                stack.push(name);
                active = classify_stack(&stack);
                text_buf.clear();
            }
            Ok(Event::Text(ev)) => {
                if active.is_some()
                    && let Ok(chunk) = std::str::from_utf8(ev.as_ref())
                {
                    text_buf.push_str(chunk);
                }
            }
            Ok(Event::CData(ev)) => {
                if active.is_some()
                    && let Ok(chunk) = std::str::from_utf8(ev.as_ref())
                {
                    text_buf.push_str(chunk);
                }
            }
            Ok(Event::End(_)) => {
                if let Some(field) = active.take() {
                    apply_field(field, &text_buf, out);
                }
                text_buf.clear();
                if stack.pop().is_none() {
                    break;
                }
                active = classify_stack(&stack);
            }
            Ok(Event::Eof) => break,
            Err(err) => return Err(err),
            Ok(_) => {}
        }
    }
    Ok(())
}

#[must_use]
pub(crate) fn package_bytes(root: &Path) -> u64 {
    let Ok(root_meta) = fs::metadata(root) else {
        return 0;
    };
    if !root_meta.is_dir() {
        return if root_meta.is_file() {
            root_meta.len()
        } else {
            0
        };
    }
    let mut visited_dirs: HashSet<(u64, u64)> = HashSet::new();
    let mut stack = Vec::new();
    if visited_dirs.insert((root_meta.dev(), root_meta.ino())) {
        stack.push(root.to_path_buf());
    }
    let mut total = 0u64;
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                if visited_dirs.insert((meta.dev(), meta.ino())) {
                    stack.push(path);
                }
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}
