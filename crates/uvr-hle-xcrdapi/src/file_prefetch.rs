// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::mem::size_of;
use std::num::NonZeroU64;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::fs::{Advice, CWD, FileType, Mode, OFlags, fadvise, fstat, openat};
use uvr_actor::{
    Actor, ActorHandle, Flow, Intake, LOWEST_LINUX_NICE, OnceInit, ThreadSchedulingClass,
    set_current_thread_scheduling, spawn,
};
use uvr_profile_core::{HintBatch, HostHeadroom, ProfileActuator, ProfileStream};

use crate::profile_observe::{
    FILE_REGION_STREAM, decode_file_region_locator, resolve_canonical_game_root,
};

const MAX_PREFETCH_WINDOW_BYTES: u64 = 64 * 1024 * 1024;
const MAX_COOLDOWN_NS: u64 = 3_600_000_000_000;

#[must_use]
pub(crate) fn headroom_allows_file_prefetch(headroom: HostHeadroom) -> bool {
    headroom.idle_cores >= 1 && !headroom.io_psi_elevated && !headroom.mem_psi_elevated
}

#[must_use]
pub(crate) fn open_root_dir(root: &Path) -> Option<OwnedFd> {
    let canon = fs::canonicalize(root).ok()?;
    openat(
        CWD,
        &canon,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()
}

fn parse_safe_segments(rel_path: &str) -> Option<Vec<&str>> {
    if rel_path.is_empty()
        || rel_path.contains('\0')
        || rel_path.starts_with('/')
        || rel_path.starts_with('\\')
    {
        return None;
    }
    let mut segments = Vec::new();
    for seg in rel_path.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => return None,
            valid => segments.push(valid),
        }
    }
    if segments.is_empty() {
        return None;
    }
    Some(segments)
}

#[must_use]
pub(crate) fn open_safe_relative_file(
    root_fd: BorrowedFd<'_>,
    rel_path: &str,
) -> Option<(OwnedFd, u64)> {
    let segments = parse_safe_segments(rel_path)?;
    let (leaf, dirs) = segments.split_last()?;
    let mut current_dir: Option<OwnedFd> = None;
    for &dir_seg in dirs {
        let parent = current_dir.as_ref().map_or(root_fd, AsFd::as_fd);
        let next_dir = openat(
            parent,
            dir_seg,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .ok()?;
        current_dir = Some(next_dir);
    }
    let parent = current_dir.as_ref().map_or(root_fd, AsFd::as_fd);
    let file_fd = openat(
        parent,
        *leaf,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let stat = fstat(&file_fd).ok()?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return None;
    }
    let file_size = u64::try_from(stat.st_size).ok()?;
    Some((file_fd, file_size))
}

#[must_use]
pub(crate) fn bounded_prefetch_len(
    offset: u64,
    requested_len: u64,
    file_size: u64,
    mem_available_bytes: u64,
) -> Option<NonZeroU64> {
    let remaining = file_size.checked_sub(offset)?;
    let max_window = (mem_available_bytes / 128).min(MAX_PREFETCH_WINDOW_BYTES);
    if max_window == 0 {
        return None;
    }
    NonZeroU64::new(requested_len.min(remaining).min(max_window))
}

enum PrefetchCmd {
    Apply(HintBatch),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AdvisedKey {
    rel_path: Arc<str>,
    offset: u64,
    len: u64,
}

struct FilePrefetchActor {
    root_fd: Option<OwnedFd>,
    root_resolved: bool,
    lowered: bool,
    recent_advised: HashMap<AdvisedKey, Instant>,
}

impl FilePrefetchActor {
    fn new(root_fd: Option<OwnedFd>) -> Self {
        let root_resolved = root_fd.is_some();
        Self {
            root_fd,
            root_resolved,
            lowered: false,
            recent_advised: HashMap::new(),
        }
    }

    fn ensure_low_priority(&mut self) {
        if self.lowered {
            return;
        }
        self.lowered = true;
        if let Err(err) = set_current_thread_scheduling(ThreadSchedulingClass::Idle) {
            eprintln!("uvr-hle-xcrdapi: failed setting file prefetcher idle scheduling: {err}");
        }
        let tid = rustix::thread::gettid();
        if let Err(err) = rustix::process::setpriority_process(Some(tid), LOWEST_LINUX_NICE) {
            eprintln!("uvr-hle-xcrdapi: failed lowering file prefetcher priority: {err}");
        }
    }

    fn ensure_root_fd(&mut self) -> Option<BorrowedFd<'_>> {
        if !self.root_resolved {
            self.root_resolved = true;
            self.root_fd = resolve_canonical_game_root().and_then(|root| open_root_dir(&root));
        }
        self.root_fd.as_ref().map(AsFd::as_fd)
    }

    fn prune_recent(&mut self, now: Instant, mem_available_bytes: u64) {
        self.recent_advised.retain(|_, expiry| *expiry > now);
        let mem_budget = usize::try_from(mem_available_bytes / 1024).unwrap_or(usize::MAX);
        let entry_bytes = size_of::<(AdvisedKey, Instant)>() + 64;
        let max_entries = mem_budget / entry_bytes;
        if max_entries == 0 {
            self.recent_advised.clear();
            return;
        }
        if self.recent_advised.len() > max_entries {
            let excess = self.recent_advised.len().saturating_sub(max_entries);
            let mut entries: Vec<(Instant, AdvisedKey)> = self
                .recent_advised
                .iter()
                .map(|(k, &expiry)| (expiry, k.clone()))
                .collect();
            if excess < entries.len() {
                let (evict_slice, _, _) =
                    entries.select_nth_unstable_by_key(excess, |(expiry, _)| *expiry);
                let mut removed = 0usize;
                for (_, key) in evict_slice {
                    if self.recent_advised.remove(key).is_some() {
                        removed = removed.saturating_add(1);
                    }
                }
                if removed == 0 {
                    self.recent_advised.clear();
                }
            }
        }
    }

    fn apply_batch(&mut self, batch: HintBatch) -> usize {
        if !headroom_allows_file_prefetch(batch.headroom) {
            return 0;
        }
        self.ensure_low_priority();
        if self.ensure_root_fd().is_none() {
            return 0;
        }
        let now = Instant::now();
        self.prune_recent(now, batch.headroom.mem_available_bytes);

        let mut advised = 0usize;
        for hint in batch.hints {
            let Some((rel_path, offset, len)) = decode_file_region_locator(&hint.locator) else {
                continue;
            };
            let key = AdvisedKey {
                rel_path: Arc::from(rel_path),
                offset,
                len,
            };
            if self
                .recent_advised
                .get(&key)
                .is_some_and(|expiry| *expiry > now)
            {
                continue;
            }
            let Some(root_fd) = self.root_fd.as_ref().map(AsFd::as_fd) else {
                break;
            };
            let Some((file_fd, file_size)) = open_safe_relative_file(root_fd, rel_path) else {
                continue;
            };
            let Some(clamped_len) =
                bounded_prefetch_len(offset, len, file_size, batch.headroom.mem_available_bytes)
            else {
                continue;
            };
            if fadvise(&file_fd, offset, Some(clamped_len), Advice::WillNeed).is_ok() {
                let cooldown_ns = hint
                    .lead_ns
                    .saturating_mul(2)
                    .clamp(1_000_000, MAX_COOLDOWN_NS);
                self.recent_advised
                    .extend([(key, now + Duration::from_nanos(cooldown_ns))]);
                advised = advised.saturating_add(1);
            }
        }
        advised
    }
}

impl Actor for FilePrefetchActor {
    type Message = PrefetchCmd;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            PrefetchCmd::Apply(batch) => {
                let advised = self.apply_batch(batch);
                if advised == usize::MAX {
                    eprintln!("uvr-hle-xcrdapi: file prefetcher advised count saturated");
                }
            }
        }
        Flow::Continue
    }
}

pub struct FilePrefetchActuator {
    actor: OnceInit<ActorHandle<PrefetchCmd>>,
}

impl FilePrefetchActuator {
    #[must_use]
    pub fn new_from_env() -> Self {
        Self {
            actor: OnceInit::new(),
        }
    }

    fn ensure_actor(&self) -> Option<&ActorHandle<PrefetchCmd>> {
        match self.actor.get_or_try_init(|| {
            spawn(
                "uvr-xcrd-prefetch",
                Intake::unbounded(),
                FilePrefetchActor::new(None),
            )
        }) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-xcrdapi: failed spawning file prefetcher actor: {err}");
                None
            }
        }
    }
}

impl ProfileActuator for FilePrefetchActuator {
    fn stream(&self) -> ProfileStream {
        FILE_REGION_STREAM
    }

    fn accepts_headroom(&self, headroom: HostHeadroom) -> bool {
        headroom_allows_file_prefetch(headroom)
    }

    fn apply(&self, hints: HintBatch) {
        if hints.hints.is_empty() || !headroom_allows_file_prefetch(hints.headroom) {
            return;
        }
        if let Some(handle) = self.ensure_actor()
            && let Err(err) = handle.tell(PrefetchCmd::Apply(hints))
        {
            eprintln!("uvr-hle-xcrdapi: file prefetcher stopped before accepting hints: {err}");
        }
    }
}

impl Drop for FilePrefetchActuator {
    fn drop(&mut self) {
        if let Some(handle) = self.actor.get()
            && let Err(err) = handle.stop_and_wait()
        {
            eprintln!("uvr-hle-xcrdapi: failed stopping file prefetcher actor: {err}");
        }
    }
}

#[cfg(test)]
#[path = "tests/file_prefetch.rs"]
mod tests;
