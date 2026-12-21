// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;

use serde::Serialize;
use uvr_actor::{Actor, ActorHandle, Flow, Intake, ReplySender, SpawnError, spawn};
use uvr_runtime_core::MissingApiEvent;

use crate::monitor_metrics::{MissingApiEntryJson, MissingApiKindWire};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct MissingApiKey {
    pub(crate) module: String,
    pub(crate) kind: MissingApiKindWire,
    pub(crate) api_id: Option<String>,
    pub(crate) iid: Option<String>,
    pub(crate) symbol: Option<String>,
}

impl MissingApiKey {
    #[must_use]
    pub(crate) fn from_event(event: MissingApiEvent<'_>) -> Self {
        Self {
            module: event.module.to_owned(),
            kind: MissingApiKindWire::from(event.kind),
            api_id: event.api_id.map(ToOwned::to_owned),
            iid: event.iid.map(ToOwned::to_owned),
            symbol: event.symbol.map(ToOwned::to_owned),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct MissingApiRecord {
    count: u64,
    first_seen_ms: u64,
    last_seen_ms: u64,
}

#[derive(Serialize)]
struct MissingApisFile<'a> {
    entries: &'a [MissingApiEntryJson],
}

pub(crate) struct MissingApiSnapshot {
    pub(crate) target_path: PathBuf,
    pub(crate) seq: u64,
    pub(crate) entries: Vec<MissingApiEntryJson>,
}

pub(crate) enum MissingApiFlushCmd {
    Flush {
        snapshot: MissingApiSnapshot,
    },
    FlushAndSync {
        snapshot: Option<MissingApiSnapshot>,
        reply: ReplySender<()>,
    },
}

struct MissingApiFlusherActor;

impl Actor for MissingApiFlusherActor {
    type Message = MissingApiFlushCmd;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            MissingApiFlushCmd::Flush { snapshot } => {
                write_missing_api_snapshot(&snapshot);
            }
            MissingApiFlushCmd::FlushAndSync { snapshot, reply } => {
                if let Some(snapshot) = snapshot {
                    write_missing_api_snapshot(&snapshot);
                }
                reply.send(());
            }
        }
        Flow::Continue
    }
}

pub(crate) fn spawn_missing_api_flusher() -> Result<ActorHandle<MissingApiFlushCmd>, SpawnError> {
    spawn(
        "uvr-missing-flush",
        Intake::unbounded(),
        MissingApiFlusherActor,
    )
}

pub(crate) struct MissingApiStore {
    entries: BTreeMap<MissingApiKey, MissingApiRecord>,
    total_hits: u64,
    dirty: bool,
    persist_seq: u64,
}

impl MissingApiStore {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            total_hits: 0,
            dirty: false,
            persist_seq: 1,
        }
    }

    #[must_use]
    pub(crate) fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[must_use]
    pub(crate) fn record(&mut self, key: MissingApiKey, now_ms: u64) -> bool {
        self.total_hits = self.total_hits.saturating_add(1);
        let is_new = if let Some(existing) = self.entries.get_mut(&key) {
            existing.count = existing.count.saturating_add(1);
            existing.last_seen_ms = now_ms;
            false
        } else {
            let previous = self.entries.insert(
                key,
                MissingApiRecord {
                    count: 1,
                    first_seen_ms: now_ms,
                    last_seen_ms: now_ms,
                },
            );
            debug_assert!(previous.is_none());
            true
        };
        self.dirty = true;
        is_new
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> Vec<MissingApiEntryJson> {
        self.entries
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

    #[must_use]
    pub(crate) fn counts(&self) -> (usize, u64) {
        (self.entries.len(), self.total_hits)
    }

    #[must_use]
    pub(crate) fn take_dirty_snapshot(&mut self, target_path: &Path) -> Option<MissingApiSnapshot> {
        if !self.dirty {
            return None;
        }
        let entries = self.snapshot();
        let seq = self.persist_seq;
        self.persist_seq = self.persist_seq.wrapping_add(1);
        self.dirty = false;
        Some(MissingApiSnapshot {
            target_path: target_path.to_path_buf(),
            seq,
            entries,
        })
    }
}

pub(crate) fn write_missing_api_snapshot(snapshot: &MissingApiSnapshot) {
    if let Err(err) =
        write_missing_apis_atomic(&snapshot.target_path, snapshot.seq, &snapshot.entries)
    {
        eprintln!(
            "uvr-runtime: failed persisting {}: {err}",
            snapshot.target_path.display()
        );
    }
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
