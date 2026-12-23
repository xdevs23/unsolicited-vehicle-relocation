// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferUsageFlags, GfxError, QueueRole, UploadRoute};

use super::super::{UploadBatchState, UploadBatchStepOutcome, execute_upload_batch_step_with};
use super::env::{MockUploadEnv, owned_upload, run_done, ticket, upload_res};
use crate::queue_tickets::QueueTicketSet;

const HOST_WRITABLE: BufferUsageFlags =
    BufferUsageFlags::STORAGE.union(BufferUsageFlags::TRANSFER_DST);

#[test]
fn heap_referenced_dynamic_buffer_is_copied_after_pending_heap_submissions() {
    let mut env = MockUploadEnv::new(Some(4096), 4096);
    let heap_gfx = ticket(QueueRole::Graphics, 10);
    let own_transfer = ticket(QueueRole::Transfer, 90);
    env.heap_tickets = QueueTicketSet::from_slice(&[heap_gfx]);
    let bound = env.add_buffer(
        1,
        256,
        UploadRoute::DirectWrite,
        HOST_WRITABLE,
        QueueTicketSet::from_slice(&[own_transfer]),
    );
    if let Some(buffer) = env.buffers.get_mut(&bound) {
        buffer.resource_heap_refs = 1;
    }

    let busy = run_done(&mut env, vec![owned_upload(bound, 16, &[7u8; 32])]);
    assert_eq!(env.submissions.len(), 1);
    let copy_ticket = env.submissions[0].ticket;
    assert_eq!(
        busy,
        vec![Ok(upload_res(
            Some(copy_ticket),
            32,
            UploadRoute::StagedCopy
        ))]
    );
    assert_eq!(
        env.submissions[0].waits,
        QueueTicketSet::from_slice(&[heap_gfx, own_transfer])
    );
    assert!(
        env.buffers
            .get(&bound)
            .is_some_and(|b| b.direct_writes.is_empty())
    );

    env.complete(heap_gfx);
    env.complete(own_transfer);
    env.complete(copy_ticket);
    let idle = run_done(&mut env, vec![owned_upload(bound, 16, &[8u8; 32])]);
    assert_eq!(env.submissions.len(), 1);
    assert_eq!(
        idle,
        vec![Ok(upload_res(None, 32, UploadRoute::DirectWrite))]
    );
}

#[test]
fn idle_direct_writes_do_not_split_a_staged_batch_or_bypass_its_copies() {
    let mut env = MockUploadEnv::new(Some(4096), 4096);
    let reader = ticket(QueueRole::Graphics, 5);
    let busy_a = env.add_buffer(
        1,
        256,
        UploadRoute::DirectWrite,
        HOST_WRITABLE,
        QueueTicketSet::from_slice(&[reader]),
    );
    let idle = env.add_buffer(
        2,
        256,
        UploadRoute::DirectWrite,
        HOST_WRITABLE,
        QueueTicketSet::default(),
    );
    let device_local = env.add_staged(3, 256, QueueTicketSet::default());

    let results = run_done(
        &mut env,
        vec![
            owned_upload(busy_a, 0, &[1u8; 16]),
            owned_upload(idle, 0, &[2u8; 16]),
            owned_upload(device_local, 0, &[3u8; 16]),
            owned_upload(busy_a, 64, &[4u8; 16]),
        ],
    );
    assert_eq!(env.submissions.len(), 1);
    let copy_ticket = env.submissions[0].ticket;
    assert_eq!(env.submissions[0].copies.len(), 3);
    assert_eq!(
        env.submissions[0].waits,
        QueueTicketSet::from_slice(&[reader])
    );
    let staged = || Ok(upload_res(Some(copy_ticket), 16, UploadRoute::StagedCopy));
    assert_eq!(
        results,
        vec![
            staged(),
            Ok(upload_res(None, 16, UploadRoute::DirectWrite)),
            staged(),
            staged(),
        ]
    );
    assert_eq!(
        env.buffers.get(&idle).map(|b| b.direct_writes.as_slice()),
        Some([(0u64, vec![2u8; 16])].as_slice())
    );
}

#[test]
fn unsorted_disjoint_slices_share_one_submission_and_any_overlap_starts_another() {
    let slice_count = 4096u64;
    let ring_bytes = slice_count * 128;
    let mut env = MockUploadEnv::new(Some(ring_bytes), ring_bytes);
    let dst = env.add_staged(1, slice_count * 16, QueueTicketSet::default());
    let mut uploads: Vec<_> = (0..slice_count)
        .map(|idx| {
            let shuffled = (idx * 2731) % slice_count;
            owned_upload(dst, shuffled * 16, &[1u8; 16])
        })
        .collect();
    uploads.push(owned_upload(dst, 24, &[2u8; 8]));
    uploads.push(owned_upload(dst, 8, &[3u8; 24]));

    let results = run_done(&mut env, uploads);
    assert!(results.iter().all(Result::is_ok));
    let copies_per_submission: Vec<usize> =
        env.submissions.iter().map(|sub| sub.copies.len()).collect();
    assert_eq!(copies_per_submission, vec![4096, 1, 1]);
    for pair in env.submissions.windows(2) {
        assert_eq!(pair[1].waits, QueueTicketSet::from_slice(&[pair[0].ticket]));
    }
}

#[test]
fn staging_oom_on_busy_direct_write_waits_then_writes_directly_while_device_local_errors() {
    let mut env = MockUploadEnv::new(Some(128), 128);
    env.max_ring_cap = Some(128);
    let reader = ticket(QueueRole::Graphics, 12);
    let small_staged = env.add_staged(1, 256, QueueTicketSet::default());
    let busy_direct = env.add_buffer(
        2,
        512,
        UploadRoute::DirectWrite,
        HOST_WRITABLE,
        QueueTicketSet::from_slice(&[reader]),
    );
    let big_device_local = env.add_staged(3, 512, QueueTicketSet::default());

    let state = UploadBatchState::new(vec![
        owned_upload(small_staged, 0, &[1u8; 64]),
        owned_upload(busy_direct, 32, &[2u8; 256]),
        owned_upload(big_device_local, 0, &[3u8; 256]),
    ]);
    let Ok(UploadBatchStepOutcome::Wait {
        ticket: wait_ticket,
        state: resumed,
    }) = execute_upload_batch_step_with(&mut env, state, 64)
    else {
        panic!("oversized upload to busy direct-write buffer must fall back to Wait");
    };
    assert_eq!(wait_ticket, reader);
    assert_eq!(env.submissions.len(), 1);
    assert_eq!(env.submissions[0].copies.len(), 1);
    assert_eq!(resumed.next_index(), 1);

    env.complete(reader);
    let Ok(UploadBatchStepOutcome::Done(results)) =
        execute_upload_batch_step_with(&mut env, resumed, 64)
    else {
        panic!("resumed batch must complete after reader ticket finishes");
    };
    assert_eq!(results.len(), 3);
    assert_eq!(
        results[0],
        Ok(upload_res(
            Some(env.submissions[0].ticket),
            64,
            UploadRoute::StagedCopy
        ))
    );
    assert_eq!(
        results[1],
        Ok(upload_res(None, 256, UploadRoute::DirectWrite))
    );
    assert_eq!(
        env.buffers
            .get(&busy_direct)
            .map(|b| b.direct_writes.as_slice()),
        Some([(32u64, vec![2u8; 256])].as_slice())
    );
    assert!(matches!(
        results[2],
        Err(GfxError::OutOfDeviceMemory { .. })
    ));
}
