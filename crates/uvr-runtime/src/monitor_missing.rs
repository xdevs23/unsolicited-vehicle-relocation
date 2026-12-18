// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::borrow::Borrow;
use std::cmp::Ordering as CmpOrdering;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Duration;

use serde::Serialize;
use uvr_runtime_core::MissingApiEvent;

use crate::monitor::LiveMonitor;
use crate::monitor_metrics::{MissingApiEntryJson, MissingApiKindWire};

const MISSING_API_FLUSH_INTERVAL: Duration = Duration::from_secs(1);

pub(crate) struct FlusherWakeState {
    pub(crate) stopped: bool,
    pub(crate) active: bool,
}

pub(crate) fn run_missing_flusher(
    weak_monitor: &Weak<LiveMonitor>,
    wakeup: &Arc<(Mutex<FlusherWakeState>, Condvar)>,
) {
    let (lock, cv) = &**wakeup;
    loop {
        let should_flush = {
            let Ok(guard) = lock.lock() else {
                break;
            };
            if guard.stopped {
                break;
            }
            if guard.active {
                let Ok((guard, wait_res)) =
                    cv.wait_timeout_while(guard, MISSING_API_FLUSH_INTERVAL, |st| {
                        !st.stopped && st.active
                    })
                else {
                    break;
                };
                if guard.stopped {
                    break;
                }
                wait_res.timed_out()
            } else {
                let Ok(guard) = cv.wait_while(guard, |st| !st.stopped && !st.active) else {
                    break;
                };
                if guard.stopped {
                    break;
                }
                false
            }
        };
        if should_flush {
            let Some(monitor) = weak_monitor.upgrade() else {
                break;
            };
            monitor.persist_missing_apis_if_dirty();
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct MissingApiKey {
    module: String,
    kind: MissingApiKindWire,
    api_id: Option<String>,
    iid: Option<String>,
    symbol: Option<String>,
}

trait MissingApiKeyView {
    fn parts(
        &self,
    ) -> (
        &str,
        MissingApiKindWire,
        Option<&str>,
        Option<&str>,
        Option<&str>,
    );
}

impl PartialEq for dyn MissingApiKeyView + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for dyn MissingApiKeyView + '_ {}

impl PartialOrd for dyn MissingApiKeyView + '_ {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for dyn MissingApiKeyView + '_ {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.parts().cmp(&other.parts())
    }
}

impl MissingApiKeyView for MissingApiKey {
    fn parts(
        &self,
    ) -> (
        &str,
        MissingApiKindWire,
        Option<&str>,
        Option<&str>,
        Option<&str>,
    ) {
        (
            self.module.as_str(),
            self.kind,
            self.api_id.as_deref(),
            self.iid.as_deref(),
            self.symbol.as_deref(),
        )
    }
}

struct BorrowedMissingApiKey<'a> {
    module: &'a str,
    kind: MissingApiKindWire,
    api_id: Option<&'a str>,
    iid: Option<&'a str>,
    symbol: Option<&'a str>,
}

impl MissingApiKeyView for BorrowedMissingApiKey<'_> {
    fn parts(
        &self,
    ) -> (
        &str,
        MissingApiKindWire,
        Option<&str>,
        Option<&str>,
        Option<&str>,
    ) {
        (self.module, self.kind, self.api_id, self.iid, self.symbol)
    }
}

impl<'a> Borrow<dyn MissingApiKeyView + 'a> for MissingApiKey {
    fn borrow(&self) -> &(dyn MissingApiKeyView + 'a) {
        self
    }
}

#[derive(Debug, Clone, Copy)]
struct MissingApiRecord {
    count: u64,
    first_seen_ms: u64,
    last_seen_ms: u64,
}

#[derive(Default)]
struct MissingApiState {
    entries: BTreeMap<MissingApiKey, MissingApiRecord>,
    total_hits: u64,
}

#[derive(Serialize)]
struct MissingApisFile<'a> {
    entries: &'a [MissingApiEntryJson],
}

pub(crate) struct MissingApiStore {
    state: Mutex<MissingApiState>,
    dirty: AtomicBool,
    persist_lock: Mutex<()>,
    persist_seq: AtomicU64,
}

impl MissingApiStore {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(MissingApiState::default()),
            dirty: AtomicBool::new(false),
            persist_lock: Mutex::new(()),
            persist_seq: AtomicU64::new(1),
        }
    }

    #[must_use]
    pub(crate) fn record(&self, event: MissingApiEvent<'_>, now_ms: u64) -> bool {
        let kind = MissingApiKindWire::from(event.kind);
        let borrowed = BorrowedMissingApiKey {
            module: event.module,
            kind,
            api_id: event.api_id,
            iid: event.iid,
            symbol: event.symbol,
        };
        let lookup: &dyn MissingApiKeyView = &borrowed;
        let Ok(mut state) = self.state.lock() else {
            return false;
        };
        state.total_hits = state.total_hits.saturating_add(1);
        let is_new = if let Some(existing) = state.entries.get_mut(lookup) {
            existing.count = existing.count.saturating_add(1);
            existing.last_seen_ms = now_ms;
            false
        } else {
            let owned = MissingApiKey {
                module: event.module.to_owned(),
                kind,
                api_id: event.api_id.map(ToOwned::to_owned),
                iid: event.iid.map(ToOwned::to_owned),
                symbol: event.symbol.map(ToOwned::to_owned),
            };
            state.entries.extend([(
                owned,
                MissingApiRecord {
                    count: 1,
                    first_seen_ms: now_ms,
                    last_seen_ms: now_ms,
                },
            )]);
            true
        };
        self.dirty.store(true, Ordering::Release);
        is_new
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> Vec<MissingApiEntryJson> {
        let Ok(state) = self.state.lock() else {
            return Vec::new();
        };
        collect_missing_entries(&state)
    }

    #[must_use]
    pub(crate) fn counts(&self) -> (usize, u64) {
        self.state
            .lock()
            .map_or((0, 0), |guard| (guard.entries.len(), guard.total_hits))
    }

    pub(crate) fn persist_if_dirty(&self, target_path: &Path) {
        if !self.dirty.load(Ordering::Acquire) {
            return;
        }
        let Ok(persist_guard) = self.persist_lock.lock() else {
            return;
        };
        let snapshot = {
            let Ok(state) = self.state.lock() else {
                drop(persist_guard);
                return;
            };
            if !self.dirty.swap(false, Ordering::AcqRel) {
                drop(persist_guard);
                return;
            }
            collect_missing_entries(&state)
        };
        let seq = self.persist_seq.fetch_add(1, Ordering::Relaxed);
        if let Err(err) = write_missing_apis_atomic(target_path, seq, &snapshot) {
            self.dirty.store(true, Ordering::Release);
            eprintln!(
                "uvr-runtime: failed persisting {}: {err}",
                target_path.display()
            );
        }
        drop(persist_guard);
    }
}

fn collect_missing_entries(state: &MissingApiState) -> Vec<MissingApiEntryJson> {
    state
        .entries
        .iter()
        .map(|(key, rec)| MissingApiEntryJson {
            module: key.module.clone(),
            kind: key.kind,
            api_id: key.api_id.clone(),
            iid: key.iid.clone(),
            symbol: key.symbol.clone(),
            count: rec.count,
            first_seen_ms: rec.first_seen_ms,
            last_seen_ms: rec.last_seen_ms,
        })
        .collect()
}

fn write_missing_apis_atomic(
    target_path: &Path,
    seq: u64,
    entries: &[MissingApiEntryJson],
) -> io::Result<()> {
    if let Some(parent) = target_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let payload = serde_json::to_vec_pretty(&MissingApisFile { entries })
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    let file_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("missing-apis.json");
    let tmp_path = target_path.with_file_name(format!(".{file_name}.tmp.{}.{seq}", process::id()));
    let write_res = (|| -> io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(&payload)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        fs::rename(&tmp_path, target_path)
    })();
    if write_res.is_err()
        && let Err(rm_err) = fs::remove_file(&tmp_path)
        && rm_err.kind() != io::ErrorKind::NotFound
    {
        eprintln!(
            "uvr-runtime: failed removing temp file {}: {rm_err}",
            tmp_path.display()
        );
    }
    write_res
}
