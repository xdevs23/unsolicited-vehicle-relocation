// SPDX-License-Identifier: MIT

use uvr_gfx_core::BufferHandle;

use crate::buffer_page_sync::BufferPageDigestCommit;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmedPageSpan {
    pub start_page: u64,
    pub end_page: u64,
    pub synced_epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferArmedCommit {
    pub buffer: BufferHandle,
    pub dirty_generation: u64,
    pub start_page: u64,
    pub end_page: u64,
    pub synced_epoch: u64,
}

#[derive(Default)]
pub(crate) struct BufferSyncCommits {
    pub digests: Vec<BufferPageDigestCommit>,
    pub armed: Vec<BufferArmedCommit>,
}

impl BufferSyncCommits {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.digests.is_empty() && self.armed.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RunCoverage {
    Unarmed {
        start_page: u64,
        end_page: u64,
    },
    Armed {
        start_page: u64,
        end_page: u64,
        synced_epoch: u64,
    },
}

pub(crate) fn update_armed_spans(
    spans: &mut Vec<ArmedPageSpan>,
    start_page: u64,
    end_page: u64,
    synced_epoch: u64,
) {
    if end_page <= start_page {
        return;
    }
    let mut updated = Vec::with_capacity(spans.len() + 2);
    let mut inserted = false;
    let push_merged = |out: &mut Vec<ArmedPageSpan>, next: ArmedPageSpan| {
        if next.end_page <= next.start_page {
            return;
        }
        if let Some(last) = out.last_mut()
            && last.end_page == next.start_page
            && last.synced_epoch == next.synced_epoch
        {
            last.end_page = next.end_page;
            return;
        }
        out.push(next);
    };
    let new_span = ArmedPageSpan {
        start_page,
        end_page,
        synced_epoch,
    };
    for &span in spans.iter() {
        if span.end_page <= start_page {
            push_merged(&mut updated, span);
            continue;
        }
        if span.start_page >= end_page {
            if !inserted {
                push_merged(&mut updated, new_span);
                inserted = true;
            }
            push_merged(&mut updated, span);
            continue;
        }
        if span.start_page < start_page {
            push_merged(
                &mut updated,
                ArmedPageSpan {
                    start_page: span.start_page,
                    end_page: start_page,
                    synced_epoch: span.synced_epoch,
                },
            );
        }
        if !inserted {
            push_merged(&mut updated, new_span);
            inserted = true;
        }
        if span.end_page > end_page {
            push_merged(
                &mut updated,
                ArmedPageSpan {
                    start_page: end_page,
                    end_page: span.end_page,
                    synced_epoch: span.synced_epoch,
                },
            );
        }
    }
    if !inserted {
        push_merged(&mut updated, new_span);
    }
    *spans = updated;
}

pub(crate) fn split_run_by_armed(
    run_start: u64,
    run_end: u64,
    armed: &[ArmedPageSpan],
) -> Vec<RunCoverage> {
    if run_end <= run_start {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cursor = run_start;
    for &span in armed {
        if span.end_page <= cursor {
            continue;
        }
        if span.start_page >= run_end {
            break;
        }
        if span.start_page > cursor {
            out.push(RunCoverage::Unarmed {
                start_page: cursor,
                end_page: span.start_page,
            });
            cursor = span.start_page;
        }
        let cov_end = span.end_page.min(run_end);
        if cov_end > cursor {
            out.push(RunCoverage::Armed {
                start_page: cursor,
                end_page: cov_end,
                synced_epoch: span.synced_epoch,
            });
            cursor = cov_end;
        }
        if cursor >= run_end {
            break;
        }
    }
    if cursor < run_end {
        out.push(RunCoverage::Unarmed {
            start_page: cursor,
            end_page: run_end,
        });
    }
    out
}
