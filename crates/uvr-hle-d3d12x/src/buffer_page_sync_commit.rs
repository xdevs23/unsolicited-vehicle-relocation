// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::BufferHandle;
use uvr_runtime_core::PhysicalPageStore;

use super::{BufferPageDigestCommit, coalesce_page_ranges};
use crate::buffer_dirty_track::{BufferSyncCommits, update_armed_spans};
use crate::buffer_sync_state::{BufferUnreadableCommit, snapshot_missing_guest_digests};
use crate::state::ObjectTables;

fn push_page(ranges: &mut Vec<(u64, u64)>, page_idx: u64) {
    match ranges.last_mut() {
        Some((_, end)) if *end == page_idx => *end += 1,
        _ => ranges.push((page_idx, page_idx + 1)),
    }
}

pub(crate) fn commit_uma_buffer_digests(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &[BufferPageDigestCommit],
) {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    for buffer_commits in commits.chunk_by(|prev, next| prev.buffer == next.buffer) {
        let buffer = buffer_commits[0].buffer;
        if !dev.buffer_refcounts.contains_key(&buffer) {
            continue;
        }
        let sync = dev.buffer_sync.entry(buffer).or_default();
        let mut uploaded = Vec::new();
        let mut uploaded_epoch = u64::MAX;
        let mut baseline = Vec::new();
        for commit in buffer_commits {
            sync.commit_digest(commit);
            if commit.uploaded {
                uploaded_epoch = uploaded_epoch.min(commit.global_va_write_epoch);
                push_page(&mut uploaded, commit.page_idx);
            } else {
                push_page(&mut baseline, commit.page_idx);
            }
        }
        let was_diverged = !sync.gpu_diverged_pages.is_empty();
        coalesce_page_ranges(&mut uploaded);
        if !uploaded.is_empty() {
            sync.mark_uploaded(&uploaded, uploaded_epoch);
        }
        sync.mark_diverged(&baseline);
        if was_diverged && sync.gpu_diverged_pages.is_empty() {
            dev.raw_uma_heap_buffers.note_eviction_state_changed();
        }
    }
}

fn commit_uma_buffer_unreadable(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &[BufferUnreadableCommit],
) {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    for same in commits
        .chunk_by(|prev, next| (prev.buffer, prev.map_version) == (next.buffer, next.map_version))
    {
        let BufferUnreadableCommit {
            buffer,
            map_version,
            ..
        } = same[0];
        if dev.buffer_refcounts.contains_key(&buffer) {
            let sync = dev.buffer_sync.entry(buffer).or_default();
            let pages = same.iter().map(|hole| (hole.start_page, hole.end_page));
            sync.unreadable.confirm(map_version, pages);
        }
    }
}

type PageDigestEntry = (u64, [u8; 32]);

#[cfg(test)]
pub(crate) fn commit_uma_buffer_sync(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &BufferSyncCommits,
) {
    commit_uma_buffer_sync_with_store(tables, dev_handle, commits, None);
}

pub(crate) fn commit_uma_buffer_sync_with_store(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &BufferSyncCommits,
    page_store: Option<&dyn PhysicalPageStore>,
) {
    if !commits.digests.is_empty() {
        commit_uma_buffer_digests(tables, dev_handle, &commits.digests);
    }
    if !commits.unreadable.is_empty() {
        commit_uma_buffer_unreadable(tables, dev_handle, &commits.unreadable);
    }
    if !tables.devices.contains_key(&dev_handle) {
        return;
    }
    let possible_snapshots: Vec<(BufferHandle, Vec<PageDigestEntry>)> = commits
        .possibly_gpu_written
        .iter()
        .filter_map(|(buffer, page_ranges)| {
            let dev = tables.devices.get(&dev_handle)?;
            if !dev.buffer_refcounts.contains_key(buffer) {
                return None;
            }
            let empty = HashMap::new();
            let existing = dev
                .buffer_sync
                .get(buffer)
                .map_or(&empty, |sync| sync.page_digests.as_ref());
            let missing = snapshot_missing_guest_digests(
                tables,
                dev_handle,
                *buffer,
                page_ranges,
                existing,
                page_store,
            );
            Some((*buffer, missing))
        })
        .collect();
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    if commits.used_global_va_table {
        dev.global_va_write_epoch = dev.global_va_write_epoch.saturating_add(1);
    }
    for ((buffer, page_ranges), (_, missing)) in commits
        .possibly_gpu_written
        .iter()
        .filter(|(buffer, _)| dev.buffer_refcounts.contains_key(buffer))
        .zip(possible_snapshots)
    {
        dev.gpu_write_seq = dev.gpu_write_seq.saturating_add(1);
        let seq = dev.gpu_write_seq;
        let sync = dev.buffer_sync.entry(*buffer).or_default();
        if !missing.is_empty() {
            Arc::make_mut(&mut sync.page_digests).extend(missing);
        }
        sync.mark_diverged_at(page_ranges, seq, false);
    }
    for commit in &commits.armed {
        if !dev.buffer_refcounts.contains_key(&commit.buffer) {
            continue;
        }
        let sync = dev.buffer_sync.entry(commit.buffer).or_default();
        if sync.dirty_generation == commit.dirty_generation {
            update_armed_spans(
                Arc::make_mut(&mut sync.armed_runs),
                commit.start_page,
                commit.end_page,
                commit.synced_epoch,
            );
        }
    }
}

#[cfg(test)]
pub(crate) fn record_gpu_written_buffer_pages(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buf: BufferHandle,
    page_ranges: &[(u64, u64)],
) {
    record_gpu_written_buffer_pages_with_store(tables, dev_handle, buf, page_ranges, None);
}

pub(crate) fn record_gpu_written_buffer_pages_with_store(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buf: BufferHandle,
    page_ranges: &[(u64, u64)],
    page_store: Option<&dyn PhysicalPageStore>,
) {
    if page_ranges.is_empty() || !tables.devices.contains_key(&dev_handle) {
        return;
    }
    let missing_digests = {
        let empty = HashMap::new();
        let existing = tables
            .devices
            .get(&dev_handle)
            .and_then(|dev| dev.buffer_sync.get(&buf))
            .map_or(&empty, |sync| sync.page_digests.as_ref());
        snapshot_missing_guest_digests(tables, dev_handle, buf, page_ranges, existing, page_store)
    };
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    dev.gpu_write_seq = dev.gpu_write_seq.saturating_add(1);
    let seq = dev.gpu_write_seq;
    dev.buffer_sync
        .entry(buf)
        .or_default()
        .record_gpu_written_pages(page_ranges, seq, &missing_digests);
}

pub(crate) fn bump_buffer_dirty_generation(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buf: BufferHandle,
) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        let sync = dev.buffer_sync.entry(buf).or_default();
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
        sync.remapped_runs.clear();
        Arc::make_mut(&mut sync.armed_runs).clear();
    }
}
