// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use super::{BarrierAction, LateSlot, QueueBarrierTracker, StagedBarrier, StatusArrayState};
use crate::abi::{DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_SOURCE_MEMORY, DStorageQueueDesc};
use crate::error::{HRESULT_E_ABORT, HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK};
use crate::queue::QueueState;
use crate::queue_request::{QueueAbiKind, stage_request};

#[test]
fn failed_seqs_stays_bounded_without_status_barriers_and_preserves_earliest_error() {
    let mut tracker = QueueBarrierTracker::new();
    let mut seq = 2048u64;
    while seq >= 2 {
        let hr = if seq == 2 {
            HRESULT_E_OUTOFMEMORY
        } else {
            HRESULT_E_INVALIDARG
        };
        tracker.complete_seq(seq, hr);
        assert_eq!(tracker.failed_seqs.len(), 1);
        seq -= 1;
    }
    tracker.complete_seq(1, HRESULT_E_ABORT);
    assert_eq!(tracker.failed_seqs.len(), 1);
    assert_eq!(tracker.failed_seqs.get(&1), Some(&HRESULT_E_ABORT));

    let status = match StatusArrayState::new(1) {
        Ok(arr) => Arc::new(arr),
        Err(err) => panic!("StatusArrayState::new failed: {err}"),
    };
    assert!(status.reset_slot(0).is_ok());
    tracker.activate_barriers(vec![StagedBarrier {
        start_seq: 0,
        end_seq: 2048,
        action: BarrierAction::Status {
            status_array: Arc::clone(&status),
            slot_index: 0,
        },
    }]);
    assert!(status.is_complete(0));
    assert_eq!(status.hresult(0), HRESULT_E_ABORT);
    assert!(tracker.failed_seqs.is_empty());
    assert!(tracker.status_boundaries.is_empty());
}

#[test]
fn failed_seqs_preserves_earliest_error_per_status_bucket() {
    let mut tracker = QueueBarrierTracker::new();
    tracker.note_status_boundary(10);
    tracker.note_status_boundary(20);

    tracker.complete_seq(9, HRESULT_E_ABORT);
    tracker.complete_seq(4, HRESULT_E_INVALIDARG);
    tracker.complete_seq(18, HRESULT_E_INVALIDARG);
    tracker.complete_seq(12, HRESULT_E_OUTOFMEMORY);
    tracker.complete_seq(25, HRESULT_E_INVALIDARG);
    tracker.complete_seq(22, HRESULT_E_ABORT);

    assert_eq!(tracker.failed_seqs.len(), 3);
    for seq in 1..=30 {
        if !matches!(seq, 4 | 9 | 12 | 18 | 22 | 25) {
            tracker.complete_seq(seq, HRESULT_S_OK);
        }
    }

    let status = match StatusArrayState::new(3) {
        Ok(arr) => Arc::new(arr),
        Err(err) => panic!("StatusArrayState::new failed: {err}"),
    };
    for idx in 0..3 {
        assert!(status.reset_slot(idx).is_ok());
    }
    tracker.activate_barriers(vec![
        StagedBarrier {
            start_seq: 0,
            end_seq: 10,
            action: BarrierAction::Status {
                status_array: Arc::clone(&status),
                slot_index: 0,
            },
        },
        StagedBarrier {
            start_seq: 10,
            end_seq: 20,
            action: BarrierAction::Status {
                status_array: Arc::clone(&status),
                slot_index: 1,
            },
        },
        StagedBarrier {
            start_seq: 20,
            end_seq: 30,
            action: BarrierAction::Status {
                status_array: Arc::clone(&status),
                slot_index: 2,
            },
        },
    ]);

    assert_eq!(status.hresult(0), HRESULT_E_INVALIDARG);
    assert_eq!(status.hresult(1), HRESULT_E_OUTOFMEMORY);
    assert_eq!(status.hresult(2), HRESULT_E_ABORT);
    assert!(tracker.failed_seqs.is_empty());
    assert!(tracker.status_boundaries.is_empty());
}

#[test]
fn closed_queue_enqueue_request_does_not_advance_seq_or_grow_failed_seqs() {
    let desc = DStorageQueueDesc {
        source_type: u64::from(DSTORAGE_SOURCE_MEMORY),
        capacity: 128,
        priority: 0,
        pad0: 0,
        pad1: 0,
        name_ptr: 0,
        device_ptr: 0,
    };
    let mut queue = QueueState::new(
        desc,
        crate::queue_priority::QueuePriority::Normal,
        QueueAbiKind::Pc,
        false,
    );
    queue.closed = true;

    let files = HashMap::new();
    let page_store = LateSlot::new();
    for _ in 0..64 {
        assert!(!stage_request(&mut queue, 0, &files, &page_store));
    }

    assert_eq!(queue.enqueued_seq, 0);
    assert!(queue.staged.is_empty());
    assert_eq!(queue.staged_failures, Vec::new());
    assert!(queue.barriers.failed_seqs.is_empty());
    assert_eq!(queue.logged_rejections, 32);

    let rec = queue.errors.take_record();
    assert_eq!(rec.failure_count, 64);
    assert_eq!(
        rec.first_failure_hresult.cast_unsigned(),
        u32::try_from(HRESULT_E_INVALIDARG).unwrap_or(0)
    );
    assert_eq!(
        rec.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_REQUEST
    );
}
