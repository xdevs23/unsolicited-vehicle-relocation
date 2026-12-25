// SPDX-License-Identifier: MIT

use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::PhysicalPageStore;

use crate::buffer_dirty_track::intersect_sorted_ranges;
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::buffer_sync_state::PageDigestTable;
use crate::state::ObjectTables;
use crate::uma_read::read_live_uma_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DivergedPageRange {
    pub start_page: u64,
    pub end_page: u64,
    pub write_seq: u64,
    pub definite: bool,
}

const fn merge_diverged_tag(existing: Option<(u64, bool)>, incoming: (u64, bool)) -> (u64, bool) {
    match (existing, incoming) {
        (None, inc) => inc,
        (Some((old_seq, old_def)), (new_seq, new_def)) => {
            let seq = if old_seq >= new_seq { old_seq } else { new_seq };
            (seq, old_def || new_def)
        }
    }
}

fn push_merged_diverged(out: &mut Vec<DivergedPageRange>, next: DivergedPageRange) {
    if next.end_page <= next.start_page {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.end_page == next.start_page
        && last.write_seq == next.write_seq
        && last.definite == next.definite
    {
        last.end_page = next.end_page;
        return;
    }
    out.push(next);
}

fn normalize_non_empty_ranges(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut normalized: Vec<(u64, u64)> = ranges
        .iter()
        .copied()
        .filter(|&(start, end)| end > start)
        .collect();
    coalesce_page_ranges(&mut normalized);
    normalized
}

struct MergeCursor<'a> {
    spans: &'a [DivergedPageRange],
    incoming: &'a [DivergedPageRange],
    i: usize,
    j: usize,
    s_cur: u64,
    r_cur: u64,
}

impl<'a> MergeCursor<'a> {
    fn new(spans: &'a [DivergedPageRange], incoming: &'a [DivergedPageRange]) -> Self {
        Self {
            spans,
            incoming,
            i: 0,
            j: 0,
            s_cur: spans.first().map_or(0, |s| s.start_page),
            r_cur: incoming.first().map_or(0, |r| r.start_page),
        }
    }

    fn advance_span(&mut self) {
        self.i += 1;
        if let Some(next) = self.spans.get(self.i) {
            self.s_cur = next.start_page;
        }
    }

    fn advance_incoming(&mut self) {
        self.j += 1;
        if let Some(next) = self.incoming.get(self.j) {
            self.r_cur = next.start_page;
        }
    }
}

pub(crate) fn merge_diverged_batch(
    spans: &mut Vec<DivergedPageRange>,
    incoming: &[DivergedPageRange],
) {
    if incoming.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(spans.len().saturating_add(incoming.len().saturating_mul(2)));
    let mut cur = MergeCursor::new(spans, incoming);
    while cur.i < cur.spans.len() && cur.j < cur.incoming.len() {
        let s = cur.spans[cur.i];
        let r = cur.incoming[cur.j];
        if r.end_page <= cur.r_cur {
            cur.advance_incoming();
            continue;
        }
        if s.end_page <= cur.r_cur {
            push_merged_diverged(
                &mut out,
                DivergedPageRange {
                    start_page: cur.s_cur,
                    ..s
                },
            );
            cur.advance_span();
        } else if r.end_page <= cur.s_cur {
            push_merged_diverged(
                &mut out,
                DivergedPageRange {
                    start_page: cur.r_cur,
                    ..r
                },
            );
            cur.advance_incoming();
        } else if cur.s_cur < cur.r_cur {
            push_merged_diverged(
                &mut out,
                DivergedPageRange {
                    start_page: cur.s_cur,
                    end_page: cur.r_cur,
                    ..s
                },
            );
            cur.s_cur = cur.r_cur;
        } else if cur.r_cur < cur.s_cur {
            push_merged_diverged(
                &mut out,
                DivergedPageRange {
                    start_page: cur.r_cur,
                    end_page: cur.s_cur,
                    ..r
                },
            );
            cur.r_cur = cur.s_cur;
        } else {
            let ov_end = s.end_page.min(r.end_page);
            let (merged_seq, merged_def) =
                merge_diverged_tag(Some((s.write_seq, s.definite)), (r.write_seq, r.definite));
            push_merged_diverged(
                &mut out,
                DivergedPageRange {
                    start_page: cur.s_cur,
                    end_page: ov_end,
                    write_seq: merged_seq,
                    definite: merged_def,
                },
            );
            cur.s_cur = ov_end;
            cur.r_cur = ov_end;
            if cur.s_cur == s.end_page {
                cur.advance_span();
            }
            if cur.r_cur == r.end_page {
                cur.advance_incoming();
            }
        }
    }
    while cur.i < cur.spans.len() {
        let s = cur.spans[cur.i];
        push_merged_diverged(
            &mut out,
            DivergedPageRange {
                start_page: cur.s_cur,
                ..s
            },
        );
        cur.advance_span();
    }
    while cur.j < cur.incoming.len() {
        let r = cur.incoming[cur.j];
        push_merged_diverged(
            &mut out,
            DivergedPageRange {
                start_page: cur.r_cur,
                ..r
            },
        );
        cur.advance_incoming();
    }
    *spans = out;
}

pub(crate) fn merge_diverged_ranges(
    spans: &mut Vec<DivergedPageRange>,
    page_ranges: &[(u64, u64)],
    write_seq: u64,
    definite: bool,
) {
    let normalized = normalize_non_empty_ranges(page_ranges);
    if normalized.is_empty() {
        return;
    }
    let incoming: Vec<DivergedPageRange> = normalized
        .into_iter()
        .map(|(start_page, end_page)| DivergedPageRange {
            start_page,
            end_page,
            write_seq,
            definite,
        })
        .collect();
    merge_diverged_batch(spans, &incoming);
}

pub(crate) fn subtract_diverged_ranges(spans: &mut Vec<DivergedPageRange>, removed: &[(u64, u64)]) {
    if spans.is_empty() || removed.is_empty() {
        return;
    }
    let cut = normalize_non_empty_ranges(removed);
    if cut.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(spans.len());
    let mut j = 0usize;
    for &span in spans.iter() {
        let mut s_start = span.start_page;
        let s_end = span.end_page;
        while j < cut.len() && cut[j].1 <= s_start {
            j += 1;
        }
        let mut scan = j;
        while scan < cut.len() && s_start < s_end {
            let (c_start, c_end) = cut[scan];
            if c_start >= s_end {
                break;
            }
            if c_start > s_start {
                push_merged_diverged(
                    &mut out,
                    DivergedPageRange {
                        start_page: s_start,
                        end_page: c_start,
                        ..span
                    },
                );
            }
            s_start = s_start.max(c_end);
            if c_end >= s_end {
                break;
            }
            scan += 1;
        }
        if s_start < s_end {
            push_merged_diverged(
                &mut out,
                DivergedPageRange {
                    start_page: s_start,
                    end_page: s_end,
                    ..span
                },
            );
        }
    }
    *spans = out;
}

pub(crate) fn intersect_diverged_with_ranges(
    ranges: &[(u64, u64)],
    diverged: &[DivergedPageRange],
) -> Vec<(u64, u64)> {
    if ranges.is_empty() || diverged.is_empty() {
        return Vec::new();
    }
    let mut bounds: Vec<(u64, u64)> = diverged
        .iter()
        .map(|range| (range.start_page, range.end_page))
        .collect();
    coalesce_page_ranges(&mut bounds);
    intersect_sorted_ranges(ranges, &bounds)
}

enum GuestDigestBacking<'a> {
    LiveUma {
        base_va: u64,
        byte_size: u64,
    },
    Mapped {
        backing: &'a GuestBuffer,
        byte_size: u64,
    },
}

fn find_guest_digest_backing(
    tables: &ObjectTables,
    dev_handle: u64,
    buf: BufferHandle,
) -> Option<GuestDigestBacking<'_>> {
    if let Some(span) = tables
        .devices
        .get(&dev_handle)
        .and_then(|dev| dev.raw_uma_heap_buffers.span_by_buffer(buf))
    {
        return Some(GuestDigestBacking::LiveUma {
            base_va: span.base_va,
            byte_size: span.byte_size,
        });
    }
    for res in tables.resources.values() {
        if res.device_handle != dev_handle || res.gpu_buffer != Some(buf) {
            continue;
        }
        if res.map_count > 0
            && let Some(backing) = res.cpu_backing.as_ref()
        {
            return Some(GuestDigestBacking::Mapped {
                backing,
                byte_size: res.byte_size,
            });
        }
        if res.is_uma_backed && res.cpu_backing.is_none() && res.gpu_va != 0 {
            return Some(GuestDigestBacking::LiveUma {
                base_va: res.gpu_va,
                byte_size: res.byte_size,
            });
        }
    }
    None
}

pub(crate) fn snapshot_missing_guest_digests(
    tables: &ObjectTables,
    dev_handle: u64,
    buf: BufferHandle,
    page_ranges: &[(u64, u64)],
    existing: Option<&PageDigestTable>,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Vec<(u64, [u8; 32])> {
    let missing = existing.map_or_else(
        || page_ranges.to_vec(),
        |digests| digests.undigested_within(page_ranges),
    );
    if missing.is_empty() {
        return Vec::new();
    }
    let Some(backing) = find_guest_digest_backing(tables, dev_handle, buf) else {
        return Vec::new();
    };
    let mut digests = Vec::new();
    for page_idx in missing.into_iter().flat_map(|(start, end)| start..end) {
        let Some(page_start) = page_idx.checked_mul(BUFFER_SYNC_PAGE_SIZE) else {
            continue;
        };
        let byte_size = match backing {
            GuestDigestBacking::LiveUma { byte_size, .. }
            | GuestDigestBacking::Mapped { byte_size, .. } => byte_size,
        };
        let page_end = page_start
            .saturating_add(BUFFER_SYNC_PAGE_SIZE)
            .min(byte_size);
        let Some(len_u64) = page_end.checked_sub(page_start) else {
            continue;
        };
        if len_u64 == 0 {
            continue;
        }
        let Ok(len) = usize::try_from(len_u64) else {
            continue;
        };
        let bytes = match backing {
            GuestDigestBacking::LiveUma { base_va, .. } => {
                let Some(src_addr) = base_va.checked_add(page_start) else {
                    continue;
                };
                match read_live_uma_bytes(src_addr, len, page_store) {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) | Err(_) => continue,
                }
            }
            GuestDigestBacking::Mapped { backing, .. } => {
                let Ok(start) = usize::try_from(page_start) else {
                    continue;
                };
                let Some(bytes) = backing.read_at(start, len) else {
                    continue;
                };
                bytes
            }
        };
        digests.push((page_idx, *blake3::hash(&bytes).as_bytes()));
    }
    digests
}
