// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BufferHandle, DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec,
    DescriptorBindingWrite, DescriptorResourceRef, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GfxError,
    PipelineErrorKind, PipelineStageMask, QueueRole, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    RESOURCE_HEAP_STRIDE_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET, SubmissionTicket, TimelinePoint,
};

use super::{
    VariableSetRoute, classify_descriptor_sets, combine_resource_heap_wait_tickets,
    needs_auto_resource_heap_stride_binding, route_variable_descriptor_set,
};
use crate::queue_tickets::QueueTicketSet;

fn storage_spec(set: u32, binding: u32) -> DescriptorBindingSpec {
    DescriptorBindingSpec {
        set,
        binding,
        kind: DescriptorBindingKind::StorageBuffer,
        count: 1,
        stages: PipelineStageMask::FRAGMENT,
        shape: DescriptorBindingShape::Fixed,
        image_component_type: None,
        image_view_kind: None,
    }
}

#[test]
fn routes_variable_descriptor_sets_4_6_7_8_and_detects_auto_stride_binding() {
    assert_eq!(
        route_variable_descriptor_set(SAMPLER_HEAP_DESCRIPTOR_SET, DescriptorBindingKind::Sampler),
        Some(VariableSetRoute::SamplerHeap)
    );
    assert_eq!(
        route_variable_descriptor_set(
            RESOURCE_HEAP_STORAGE_BUFFER_SET,
            DescriptorBindingKind::StorageBuffer
        ),
        Some(VariableSetRoute::ResourceHeapBuffers)
    );
    assert_eq!(
        route_variable_descriptor_set(
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            DescriptorBindingKind::SampledTexture
        ),
        Some(VariableSetRoute::ResourceHeapSampledImages)
    );
    assert_eq!(
        route_variable_descriptor_set(
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            DescriptorBindingKind::StorageTexture
        ),
        Some(VariableSetRoute::ResourceHeapStorageImages)
    );
    assert_eq!(
        route_variable_descriptor_set(6, DescriptorBindingKind::UniformBuffer),
        None
    );
    assert_eq!(
        route_variable_descriptor_set(0, DescriptorBindingKind::StorageBuffer),
        None
    );
    assert_eq!(
        route_variable_descriptor_set(5, DescriptorBindingKind::SampledTexture),
        None
    );
    assert_eq!(
        route_variable_descriptor_set(9, DescriptorBindingKind::StorageTexture),
        None
    );
    assert_eq!(
        route_variable_descriptor_set(
            RESOURCE_HEAP_STORAGE_BUFFER_SET,
            DescriptorBindingKind::SampledTexture,
        ),
        None
    );
    assert_eq!(
        route_variable_descriptor_set(
            SAMPLER_HEAP_DESCRIPTOR_SET,
            DescriptorBindingKind::StorageBuffer,
        ),
        None
    );

    let bad_var = DescriptorBindingSpec {
        set: 5,
        binding: 0,
        kind: DescriptorBindingKind::StorageBuffer,
        count: 64,
        stages: PipelineStageMask::FRAGMENT,
        shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count: 64 },
        image_component_type: None,
        image_view_kind: None,
    };
    assert_eq!(
        classify_descriptor_sets(&[bad_var], 9).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                set: 5,
                binding: 0,
                max_count: 64,
            },
        })
    );
}

#[test]
fn detects_auto_resource_heap_stride_binding() {
    let stride_spec = storage_spec(GLOBAL_VA_TABLE_DESCRIPTOR_SET, RESOURCE_HEAP_STRIDE_BINDING);
    let va_spec = storage_spec(GLOBAL_VA_TABLE_DESCRIPTOR_SET, 0);
    let buf = BufferHandle::new(NonZeroU64::MIN);
    let va_write = DescriptorBindingWrite {
        set: GLOBAL_VA_TABLE_DESCRIPTOR_SET,
        binding: 0,
        resource: DescriptorResourceRef::Buffer {
            buffer: buf,
            offset: 0,
            range: 64,
        },
    };
    let explicit_stride_write = DescriptorBindingWrite {
        set: GLOBAL_VA_TABLE_DESCRIPTOR_SET,
        binding: RESOURCE_HEAP_STRIDE_BINDING,
        resource: DescriptorResourceRef::Buffer {
            buffer: buf,
            offset: 0,
            range: 64,
        },
    };
    assert!(!needs_auto_resource_heap_stride_binding(
        &[va_spec],
        &[va_write]
    ));
    assert!(needs_auto_resource_heap_stride_binding(
        &[va_spec, stride_spec],
        &[va_write]
    ));
    assert!(!needs_auto_resource_heap_stride_binding(
        &[va_spec, stride_spec],
        &[va_write, explicit_stride_write]
    ));
}

#[test]
fn combine_resource_heap_wait_tickets_merges_heap_and_upload_tickets() {
    let mk = |role: QueueRole, pt: u64| SubmissionTicket {
        role,
        point: TimelinePoint::new(NonZeroU64::new(pt).unwrap_or(NonZeroU64::MIN)),
    };
    let heap_tickets =
        QueueTicketSet::from_slice(&[mk(QueueRole::Graphics, 5), mk(QueueRole::Transfer, 2)]);
    let upload_tickets =
        QueueTicketSet::from_slice(&[mk(QueueRole::Transfer, 9), mk(QueueRole::Compute, 3)]);
    assert_eq!(
        combine_resource_heap_wait_tickets(heap_tickets, upload_tickets),
        QueueTicketSet::from_slice(&[
            mk(QueueRole::Graphics, 5),
            mk(QueueRole::Compute, 3),
            mk(QueueRole::Transfer, 9),
        ])
    );
}
