// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    GfxError, PipelineLayoutHandle, PipelineLibraryHandle, QueueRole, SubmissionTicket,
    TimelinePoint,
};

use super::{PipelineLayoutRecord, PipelineLibraryRecord, PipelineRetirementQueue, PipelineStores};
use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;

fn ticket(role: QueueRole, point: u64) -> SubmissionTicket {
    let Some(nz) = NonZeroU64::new(point) else {
        panic!("ticket point must be non-zero");
    };
    SubmissionTicket {
        role,
        point: TimelinePoint::new(nz),
    }
}

fn single_ticket(role: QueueRole, point: u64) -> QueueTicketSet {
    let mut set = QueueTicketSet::default();
    set.record(ticket(role, point));
    set
}

fn layout_handle(id: u64) -> PipelineLayoutHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("handle id must be non-zero");
    };
    PipelineLayoutHandle::new(nz)
}

fn library_handle(id: u64) -> PipelineLibraryHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("handle id must be non-zero");
    };
    PipelineLibraryHandle::new(nz)
}

#[test]
fn take_ready_reaps_completed_items_and_preserves_inflight_or_errored_entries() {
    let mut queue = PipelineRetirementQueue::new();
    queue.push_pipeline(
        vk::Pipeline::from_raw(1),
        single_ticket(QueueRole::Graphics, 1),
    );
    queue.push_pipeline(
        vk::Pipeline::from_raw(2),
        single_ticket(QueueRole::Graphics, 2),
    );
    queue.push_layout(
        vk::PipelineLayout::from_raw(10),
        Vec::new(),
        single_ticket(QueueRole::Graphics, 1),
    );
    queue.push_layout(
        vk::PipelineLayout::from_raw(20),
        Vec::new(),
        single_ticket(QueueRole::Graphics, 2),
    );

    let err_res = queue.take_ready(|t| {
        if t.point.get() == 2 {
            Err(VulkanError::from(GfxError::CompletionActorStopped))
        } else {
            Ok(true)
        }
    });
    assert!(err_res.is_err());
    assert_eq!(queue.pipelines.len(), 2);
    assert_eq!(queue.layouts.len(), 2);

    let Ok(ready) = queue.take_ready(|t| Ok(t.point.get() <= 1)) else {
        panic!("take_ready must succeed");
    };
    assert_eq!(ready.pipelines, vec![vk::Pipeline::from_raw(1)]);
    assert_eq!(ready.layouts.len(), 1);
    assert_eq!(ready.layouts[0].0, vk::PipelineLayout::from_raw(10));
    assert_eq!(queue.pipelines.len(), 1);
    assert_eq!(queue.pipelines[0].pipeline, vk::Pipeline::from_raw(2));
    assert_eq!(queue.layouts.len(), 1);
    assert_eq!(queue.layouts[0].layout, vk::PipelineLayout::from_raw(20));
}

#[test]
fn multi_queue_tickets_wait_for_all_roles_and_advance_monotonically() {
    let mut tickets = QueueTicketSet::default();
    tickets.record(ticket(QueueRole::Graphics, 5));
    tickets.record(ticket(QueueRole::Graphics, 2));
    tickets.record(ticket(QueueRole::Transfer, 3));

    let mut queue = PipelineRetirementQueue::new();
    queue.push_pipeline(vk::Pipeline::from_raw(7), tickets);

    let Ok(only_transfer_done) = queue.take_ready(|t| match t.role {
        QueueRole::Transfer => Ok(t.point.get() <= 3),
        QueueRole::Graphics | QueueRole::Compute => Ok(t.point.get() <= 4),
    }) else {
        panic!("take_ready must succeed");
    };
    assert_eq!(only_transfer_done.pipelines, Vec::new());
    assert_eq!(queue.pipelines.len(), 1);

    let Ok(all_done) = queue.take_ready(|t| match t.role {
        QueueRole::Transfer => Ok(t.point.get() <= 3),
        QueueRole::Graphics | QueueRole::Compute => Ok(t.point.get() <= 5),
    }) else {
        panic!("take_ready must succeed");
    };
    assert_eq!(all_done.pipelines, vec![vk::Pipeline::from_raw(7)]);
    assert!(queue.is_empty());
}

#[test]
fn destroy_layout_and_library_while_builds_active_defers_until_last_pin_releases() {
    let mut stores = PipelineStores::new();
    let lh_immediate = layout_handle(1);
    let lh_inflight = layout_handle(2);
    let lib_h = library_handle(10);

    stores.layouts.extend([
        (
            lh_immediate,
            PipelineLayoutRecord {
                layout: vk::PipelineLayout::from_raw(100),
                set_layouts: Vec::new(),
                bindings: Vec::new(),
                push_constant_bytes: 0,
                last_tickets: QueueTicketSet::default(),
                active_builds: 2,
            },
        ),
        (
            lh_inflight,
            PipelineLayoutRecord {
                layout: vk::PipelineLayout::from_raw(200),
                set_layouts: Vec::new(),
                bindings: Vec::new(),
                push_constant_bytes: 0,
                last_tickets: single_ticket(QueueRole::Graphics, 4),
                active_builds: 1,
            },
        ),
    ]);
    stores.libraries.extend([(
        lib_h,
        PipelineLibraryRecord {
            pipeline: vk::Pipeline::from_raw(300),
            writes_depth_stencil: false,
            active_builds: 1,
        },
    )]);

    let Ok(ready_a) = stores.retire_layout(|_| Ok(true), lh_immediate) else {
        panic!("retire_layout for immediate layout must succeed");
    };
    assert_eq!(ready_a.layouts, Vec::new());
    assert!(!stores.layouts.contains_key(&lh_immediate));
    assert!(stores.draining_layouts.contains_key(&lh_immediate));

    let Ok(ready_b) = stores.retire_layout(|_| Ok(false), lh_inflight) else {
        panic!("retire_layout for inflight layout must succeed");
    };
    assert_eq!(ready_b.layouts, Vec::new());
    assert!(!stores.layouts.contains_key(&lh_inflight));
    assert!(stores.draining_layouts.contains_key(&lh_inflight));

    let Ok(ready_lib) = stores.retire_library(lib_h) else {
        panic!("retire_library must succeed");
    };
    assert_eq!(ready_lib.pipelines, Vec::new());
    assert!(!stores.libraries.contains_key(&lib_h));
    assert!(stores.draining_libraries.contains_key(&lib_h));

    let first_release = stores.release_build_pins(lh_immediate, &[]);
    assert_eq!(first_release.layouts, Vec::new());
    assert!(stores.draining_layouts.contains_key(&lh_immediate));

    let second_release = stores.release_build_pins(lh_immediate, &[lib_h]);
    assert_eq!(second_release.layouts.len(), 1);
    assert_eq!(
        second_release.layouts[0].0,
        vk::PipelineLayout::from_raw(100)
    );
    assert_eq!(second_release.pipelines, vec![vk::Pipeline::from_raw(300)]);
    assert!(!stores.draining_layouts.contains_key(&lh_immediate));
    assert!(!stores.draining_libraries.contains_key(&lib_h));

    let inflight_release = stores.release_build_pins(lh_inflight, &[]);
    assert_eq!(inflight_release.layouts, Vec::new());
    assert!(!stores.draining_layouts.contains_key(&lh_inflight));
    assert_eq!(stores.retired.layouts.len(), 1);
    assert_eq!(
        stores.retired.layouts[0].layout,
        vk::PipelineLayout::from_raw(200)
    );
}
