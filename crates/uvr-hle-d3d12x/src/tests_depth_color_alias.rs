// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::ImageHandle;

use super::{AliasAspect, AliasIdentity, DepthColorAliasTracker};
use crate::abi::D3D12ResourceDesc;
use crate::tests::render_present_tests::tex2d_desc;

const VA: u64 = 0x0000_0700_0000_0000;

fn image(id: u64) -> ImageHandle {
    let Some(id) = NonZeroU64::new(id) else {
        panic!("image id must be non-zero");
    };
    ImageHandle::new(id)
}

fn identity(gpu_va: u64, desc: &D3D12ResourceDesc) -> AliasIdentity {
    let Some(identity) = AliasIdentity::from_resource(gpu_va, desc, false) else {
        panic!("format {} must join an alias group", desc.format);
    };
    identity
}

fn tracker_with(members: &[(ImageHandle, u32)]) -> DepthColorAliasTracker {
    let mut tracker = DepthColorAliasTracker::default();
    for &(handle, format) in members {
        tracker.register(handle, identity(VA, &tex2d_desc(64, 32, format, 0)));
    }
    tracker
}

#[test]
fn groups_only_bit_compatible_single_sampled_images_with_identical_layout() {
    let d16s8 = identity(VA, &tex2d_desc(64, 32, 118, 0));
    assert_eq!(d16s8.aspect, AliasAspect::Depth);
    for format in [53, 56, 57] {
        let color = identity(VA, &tex2d_desc(64, 32, format, 0));
        assert_eq!(color.aspect, AliasAspect::Color);
        assert_eq!(color.key, d16s8.key, "format {format}");
    }
    for format in [39, 41, 42] {
        let color = identity(VA, &tex2d_desc(64, 32, format, 0));
        assert_eq!(color.aspect, AliasAspect::Color);
        for depth in [19, 20, 40] {
            let depth = identity(VA, &tex2d_desc(64, 32, depth, 0));
            assert_eq!(depth.key, color.key, "format {format}");
        }
        assert_ne!(color.key, d16s8.key);
    }
    let base = tex2d_desc(64, 32, 118, 0);
    let mut taller = base;
    taller.height = 64;
    let mut mipped = base;
    mipped.mip_levels = 2;
    let mut layered = base;
    layered.depth_or_array_size = 2;
    for other in [taller, mipped, layered] {
        assert_ne!(identity(VA, &other).key, d16s8.key);
    }
    assert_ne!(identity(VA + 0x1000, &base).key, d16s8.key);

    let mut multisampled = base;
    multisampled.sample_desc.count = 4;
    assert_eq!(AliasIdentity::from_resource(VA, &multisampled, false), None);
    assert_eq!(AliasIdentity::from_resource(0, &base, false), None);
    for unrelated in [28, 45, 54] {
        let desc = tex2d_desc(64, 32, unrelated, 0);
        assert_eq!(AliasIdentity::from_resource(VA, &desc, false), None);
    }
}

#[test]
fn stale_member_refreshes_once_from_the_latest_writer() {
    let (color, depth) = (image(1), image(2));
    let mut tracker = tracker_with(&[(color, 56), (depth, 118)]);
    assert_eq!(tracker.plan_refresh(depth), None);

    tracker.plan_write(color);
    assert_eq!(tracker.plan_refresh(color), None);
    assert_eq!(tracker.plan_refresh(depth), Some(color));
    assert_eq!(tracker.plan_refresh(depth), None);

    tracker.plan_write(depth);
    assert_eq!(tracker.plan_refresh(depth), None);
    assert_eq!(tracker.plan_refresh(color), Some(depth));
}

#[test]
fn writes_made_before_the_depth_sibling_exists_reach_it_on_first_use() {
    let (color, depth) = (image(1), image(2));
    let mut tracker = tracker_with(&[(color, 56)]);
    tracker.plan_write(color);
    assert!(!tracker.has_paired_groups());
    assert!(!tracker.is_in_paired_group(color));
    tracker.register(depth, identity(VA, &tex2d_desc(64, 32, 118, 0)));
    assert!(tracker.has_paired_groups());
    assert!(tracker.is_in_paired_group(color) && tracker.is_in_paired_group(depth));
    assert_eq!(tracker.plan_refresh(depth), Some(color));
}

#[test]
fn color_only_groups_never_refresh() {
    let (float, uint) = (image(1), image(2));
    let mut tracker = tracker_with(&[(float, 41), (uint, 42)]);
    assert!(!tracker.has_paired_groups());
    assert!(!tracker.is_in_paired_group(float));
    tracker.plan_write(uint);
    assert_eq!(tracker.plan_refresh(float), None);
}

#[test]
fn removed_member_never_becomes_a_source_and_unpairs_its_sibling() {
    let (color, depth) = (image(1), image(2));
    let mut tracker = tracker_with(&[(color, 56), (depth, 118)]);
    tracker.plan_write(color);
    tracker.remove(color);
    assert_eq!(tracker.group_key(color), None);
    assert!(!tracker.has_paired_groups());
    assert!(!tracker.is_in_paired_group(depth));
    assert_eq!(tracker.plan_refresh(depth), None);

    let replacement = image(3);
    tracker.register(replacement, identity(VA, &tex2d_desc(64, 32, 56, 0)));
    assert_eq!(tracker.plan_refresh(depth), None);
    tracker.remove(replacement);
    tracker.remove(depth);
    assert!(!tracker.has_paired_groups());
    assert_eq!(tracker.group_key(depth), None);
}

#[test]
fn replacement_image_keeps_the_contents_version_it_was_copied_from() {
    let (old, new, depth) = (image(1), image(2), image(3));
    let mut tracker = tracker_with(&[(old, 56), (depth, 118)]);
    tracker.plan_write(old);
    tracker.register(new, identity(VA, &tex2d_desc(64, 32, 56, 0)));
    tracker.inherit_contents(old, new);
    tracker.remove(old);
    assert_eq!(tracker.plan_refresh(depth), Some(new));
}

#[test]
fn undoing_a_plan_restores_versions_unless_a_later_plan_wrote_the_group() {
    let (color, depth) = (image(1), image(2));
    let mut tracker = tracker_with(&[(color, 56), (depth, 118)]);
    tracker.plan_write(color);
    assert!(!tracker.finish_plan().is_empty());

    assert_eq!(tracker.plan_refresh(depth), Some(color));
    let undo = tracker.finish_plan();
    tracker.undo_plan(undo);
    assert_eq!(tracker.plan_refresh(depth), Some(color));

    tracker.plan_write(depth);
    let undo = tracker.finish_plan();
    tracker.plan_write(depth);
    assert!(!tracker.finish_plan().is_empty());
    tracker.undo_plan(undo);
    assert_eq!(tracker.plan_refresh(color), Some(depth));
}

#[test]
fn interleaved_rollback_restores_only_failed_members_even_when_group_version_advances() {
    let (color, depth1, depth2) = (image(1), image(2), image(3));
    let mut tracker = tracker_with(&[(color, 56), (depth1, 118), (depth2, 55)]);
    tracker.plan_write(color);
    assert!(!tracker.finish_plan().is_empty());

    assert_eq!(tracker.plan_refresh(depth1), Some(color));
    let undo_a = tracker.finish_plan();
    assert_eq!(tracker.plan_refresh(depth2), Some(color));
    assert!(!tracker.finish_plan().is_empty());
    tracker.undo_plan(undo_a);
    assert_eq!(tracker.plan_refresh(depth2), None);
    assert_eq!(tracker.plan_refresh(depth1), Some(color));
    let undo_retry = tracker.finish_plan();

    tracker.plan_write(color);
    assert!(!tracker.finish_plan().is_empty());
    tracker.undo_plan(undo_retry);
    assert_eq!(tracker.plan_refresh(depth1), Some(color));
    assert_eq!(tracker.plan_refresh(depth2), Some(color));
}

#[test]
fn record_committed_write_advances_subsequent_writers_in_unpaired_groups() {
    let (d16s8, d16, color) = (image(1), image(2), image(3));
    let mut tracker = tracker_with(&[(d16s8, 118), (d16, 55)]);
    assert!(!tracker.has_paired_groups());

    tracker.record_committed_write(d16s8);
    tracker.record_committed_write(d16);
    assert_eq!(tracker.content_version(d16s8), Some(1));
    assert_eq!(tracker.content_version(d16), Some(2));

    tracker.register(color, identity(VA, &tex2d_desc(64, 32, 56, 0)));
    assert_eq!(tracker.plan_refresh(color), Some(d16));
}

#[test]
fn set_content_version_restores_latest_after_old_image_removal() {
    let (old, replacement, depth) = (image(1), image(2), image(3));
    let mut tracker = tracker_with(&[(old, 56), (depth, 118)]);
    tracker.plan_write(old);
    let saved = tracker.content_version(old).unwrap_or(0);
    assert_eq!(saved, 1);
    tracker.remove(old);
    tracker.register(replacement, identity(VA, &tex2d_desc(64, 32, 56, 0)));
    tracker.set_content_version(replacement, saved);
    assert_eq!(tracker.plan_refresh(replacement), None);
    assert_eq!(tracker.plan_refresh(depth), Some(replacement));
}
