// SPDX-License-Identifier: MIT

#[path = "staging_batch_test_env.rs"]
mod env;
#[path = "staging_batch_overlap_tests.rs"]
mod overlap_tests;

use uvr_gfx_core::{
    BufferUsageFlags, GfxError, QueueRole, StagingUploadResult, SubmissionTicket, UploadRoute,
};

use self::env::{MockUploadEnv, buf_handle, owned_upload, run_done, ticket, upload_res};
use super::{UploadBatchState, UploadBatchStepOutcome, execute_upload_batch_step_with};
use crate::queue_tickets::QueueTicketSet;

#[test]
fn merges_consecutive_staged_copies_into_single_submission_with_merged_waits() {
    let mut env = MockUploadEnv::new(Some(1024), 1024);
    let wait_g = ticket(QueueRole::Graphics, 3);
    let wait_c = ticket(QueueRole::Compute, 7);
    let b1 = env.add_staged(1, 256, QueueTicketSet::from_slice(&[wait_g]));
    let b2 = env.add_staged(2, 256, QueueTicketSet::from_slice(&[wait_c]));
    let b3 = env.add_staged(3, 256, QueueTicketSet::default());

    let results = run_done(
        &mut env,
        vec![
            owned_upload(b1, 0, &[1u8; 32]),
            owned_upload(b2, 16, &[2u8; 48]),
            owned_upload(b3, 0, &[3u8; 64]),
        ],
    );

    assert_eq!(env.submissions.len(), 1);
    let sub = &env.submissions[0];
    assert_eq!(sub.copies.len(), 3);
    assert_eq!(sub.copies[0].1, vec![1u8; 32]);
    assert_eq!(sub.copies[1].1, vec![2u8; 48]);
    assert_eq!(sub.copies[2].1, vec![3u8; 64]);
    assert_eq!(sub.waits, QueueTicketSet::from_slice(&[wait_g, wait_c]));
    let expected: Vec<Result<StagingUploadResult, GfxError>> = [32u64, 48, 64]
        .into_iter()
        .map(|bytes| Ok(upload_res(Some(sub.ticket), bytes, UploadRoute::StagedCopy)))
        .collect();
    assert_eq!(results, expected);
    for h in [b1, b2, b3] {
        let pending = env.buffers.get(&h).map(|b| b.tickets);
        assert!(pending.is_some_and(|t| t.into_iter().any(|tk| tk == sub.ticket)));
    }
}

#[test]
fn splits_across_ring_wrap_and_wait_without_duplicating_completed_uploads() {
    let mut env = MockUploadEnv::new(Some(256), 256);
    let b1 = env.add_staged(1, 256, QueueTicketSet::default());
    let b2 = env.add_staged(2, 256, QueueTicketSet::default());
    let b3 = env.add_staged(3, 256, QueueTicketSet::default());
    let b4 = env.add_staged(4, 256, QueueTicketSet::default());

    let state = UploadBatchState::new(vec![
        owned_upload(b1, 0, &[10u8; 100]),
        owned_upload(b2, 0, &[20u8; 100]),
        owned_upload(b3, 0, &[30u8; 100]),
        owned_upload(b4, 0, &[40u8; 100]),
    ]);

    let Ok(UploadBatchStepOutcome::Wait {
        ticket: wait_ticket,
        state: mid_state,
    }) = execute_upload_batch_step_with(&mut env, state, 64)
    else {
        panic!("expected Wait after first ring chunk fills 256-byte ring");
    };
    assert_eq!(env.submissions.len(), 1);
    assert_eq!(env.submissions[0].copies.len(), 2);
    assert_eq!(wait_ticket, env.submissions[0].ticket);
    assert_eq!(mid_state.next_index(), 2);
    assert_eq!(mid_state.completed_results().len(), 2);

    env.complete(wait_ticket);
    let Ok(UploadBatchStepOutcome::Done(results)) =
        execute_upload_batch_step_with(&mut env, mid_state, 64)
    else {
        panic!("second step must complete remaining 2 uploads");
    };

    assert_eq!(env.submissions.len(), 2);
    assert_eq!(env.submissions[1].copies.len(), 2);
    assert_eq!(env.submissions[1].copies[0].1, vec![30u8; 100]);
    assert_eq!(env.submissions[1].copies[1].1, vec![40u8; 100]);
    let tickets: Vec<Option<SubmissionTicket>> = results
        .iter()
        .map(|r| r.as_ref().ok().and_then(|res| res.ticket))
        .collect();
    assert_eq!(
        tickets,
        vec![
            Some(env.submissions[0].ticket),
            Some(env.submissions[0].ticket),
            Some(env.submissions[1].ticket),
            Some(env.submissions[1].ticket),
        ]
    );
}

#[test]
fn handles_mixed_staged_zero_len_direct_wait_and_overlapping_dst_ranges() {
    let mut env = MockUploadEnv::new(Some(1024), 1024);
    let pending_direct = ticket(QueueRole::Graphics, 9);
    let staged = env.add_staged(1, 256, QueueTicketSet::default());
    let direct = env.add_buffer(
        2,
        256,
        UploadRoute::DirectWrite,
        BufferUsageFlags::STORAGE,
        QueueTicketSet::from_slice(&[pending_direct]),
    );

    let state = UploadBatchState::new(vec![
        owned_upload(staged, 0, &[1u8; 32]),
        owned_upload(staged, 64, &[2u8; 32]),
        owned_upload(staged, 0, &[]),
        owned_upload(direct, 0, &[3u8; 16]),
        owned_upload(staged, 0, &[4u8; 32]),
        owned_upload(staged, 16, &[5u8; 32]),
    ]);

    let Ok(UploadBatchStepOutcome::Wait {
        ticket: wait_ticket,
        state: resumed,
    }) = execute_upload_batch_step_with(&mut env, state, 64)
    else {
        panic!("direct write with pending ticket must request wait");
    };
    assert_eq!(wait_ticket, pending_direct);
    assert_eq!(env.submissions.len(), 1);
    assert_eq!(env.submissions[0].copies.len(), 2);
    assert_eq!(resumed.next_index(), 3);

    env.complete(pending_direct);
    env.complete_all();
    let Ok(UploadBatchStepOutcome::Done(results)) =
        execute_upload_batch_step_with(&mut env, resumed, 64)
    else {
        panic!("resumed mixed batch must complete");
    };

    assert_eq!(env.submissions.len(), 3);
    assert_eq!(env.submissions[1].copies.len(), 1);
    assert_eq!(env.submissions[2].copies.len(), 1);
    assert_eq!(
        env.submissions[2].waits,
        QueueTicketSet::from_slice(&[env.submissions[1].ticket])
    );
    assert_eq!(results.len(), 6);
    assert_eq!(results[2], Ok(upload_res(None, 0, UploadRoute::StagedCopy)));
    assert_eq!(
        results[3],
        Ok(upload_res(None, 16, UploadRoute::DirectWrite))
    );
    assert_eq!(
        env.buffers.get(&direct).map(|b| b.direct_writes.as_slice()),
        Some([(0u64, vec![3u8; 16])].as_slice())
    );
    assert_ne!(
        results[4].as_ref().ok().and_then(|r| r.ticket),
        results[5].as_ref().ok().and_then(|r| r.ticket)
    );
}

#[test]
fn validates_usage_bounds_and_handles_preserving_completed_prefix_in_batch() {
    let mut env = MockUploadEnv::new(Some(512), 512);
    let no_transfer = env.add_buffer(
        1,
        128,
        UploadRoute::StagedCopy,
        BufferUsageFlags::STORAGE,
        QueueTicketSet::default(),
    );
    let valid = env.add_staged(2, 128, QueueTicketSet::default());

    assert_eq!(
        run_done(&mut env, vec![owned_upload(no_transfer, 0, &[])]),
        vec![Err(GfxError::InvalidBufferUsage)]
    );
    let partial = run_done(
        &mut env,
        vec![
            owned_upload(valid, 0, &[7u8; 32]),
            owned_upload(valid, 100, &[8u8; 64]),
        ],
    );
    assert_eq!(env.submissions.len(), 1);
    assert_eq!(
        partial,
        vec![
            Ok(upload_res(
                Some(env.submissions[0].ticket),
                32,
                UploadRoute::StagedCopy
            )),
            Err(GfxError::UploadOutOfBounds {
                offset: 100,
                len: 64,
                buffer_size: 128,
            }),
        ]
    );

    let missing = buf_handle(99);
    assert_eq!(
        run_done(&mut env, vec![owned_upload(missing, 0, &[1u8; 4])]),
        vec![Err(GfxError::InvalidBufferHandle { handle: missing })]
    );
}

#[test]
fn uploads_to_resource_heap_referenced_buffers_wait_on_active_heap_tickets() {
    let mut env = MockUploadEnv::new(Some(1024), 1024);
    let heap_gfx = ticket(QueueRole::Graphics, 10);
    let heap_comp = ticket(QueueRole::Compute, 6);
    env.heap_tickets = QueueTicketSet::from_slice(&[heap_gfx, heap_comp]);

    let dyn_bound = env.add_buffer(
        1,
        256,
        UploadRoute::DirectWrite,
        BufferUsageFlags::STORAGE,
        QueueTicketSet::default(),
    );
    let dyn_unbound = env.add_buffer(
        2,
        256,
        UploadRoute::DirectWrite,
        BufferUsageFlags::STORAGE,
        QueueTicketSet::default(),
    );
    let dev_bound = env.add_staged(3, 256, QueueTicketSet::default());
    let dev_unbound = env.add_staged(4, 256, QueueTicketSet::default());
    if let Some(b) = env.buffers.get_mut(&dyn_bound) {
        b.resource_heap_refs = 1;
    }
    if let Some(b) = env.buffers.get_mut(&dev_bound) {
        b.resource_heap_refs = 1;
    }

    let unbound_res = run_done(
        &mut env,
        vec![
            owned_upload(dyn_unbound, 0, &[1u8; 16]),
            owned_upload(dev_unbound, 0, &[2u8; 32]),
        ],
    );
    assert_eq!(unbound_res.len(), 2);
    assert_eq!(env.submissions.len(), 1);
    assert!(env.submissions[0].waits.is_empty());

    let bound_staged = run_done(&mut env, vec![owned_upload(dev_bound, 0, &[3u8; 32])]);
    assert_eq!(bound_staged.len(), 1);
    assert_eq!(env.submissions.len(), 2);
    assert_eq!(
        env.submissions[1].waits,
        QueueTicketSet::from_slice(&[heap_gfx, heap_comp])
    );

    let state = UploadBatchState::new(vec![owned_upload(dyn_bound, 0, &[4u8; 16])]);
    let Ok(UploadBatchStepOutcome::Wait {
        ticket: wait1,
        state: s1,
    }) = execute_upload_batch_step_with(&mut env, state, 64)
    else {
        panic!("direct write to heap-referenced buffer must wait on first heap ticket");
    };
    assert_eq!(wait1, heap_gfx);
    assert_eq!(
        env.buffers.get(&dyn_bound).map(|b| b.direct_writes.len()),
        Some(0)
    );

    env.complete(heap_gfx);
    let Ok(UploadBatchStepOutcome::Wait {
        ticket: wait2,
        state: s2,
    }) = execute_upload_batch_step_with(&mut env, s1, 64)
    else {
        panic!("direct write to heap-referenced buffer must still wait on second heap ticket");
    };
    assert_eq!(wait2, heap_comp);
    assert_eq!(
        env.buffers.get(&dyn_bound).map(|b| b.direct_writes.len()),
        Some(0)
    );

    env.complete(heap_comp);
    let Ok(UploadBatchStepOutcome::Done(done)) = execute_upload_batch_step_with(&mut env, s2, 64)
    else {
        panic!("direct write must complete once all active heap tickets complete");
    };
    assert_eq!(
        done,
        vec![Ok(upload_res(None, 16, UploadRoute::DirectWrite))]
    );
    assert_eq!(
        env.buffers
            .get(&dyn_bound)
            .map(|b| b.direct_writes.as_slice()),
        Some([(0u64, vec![4u8; 16])].as_slice())
    );
}
