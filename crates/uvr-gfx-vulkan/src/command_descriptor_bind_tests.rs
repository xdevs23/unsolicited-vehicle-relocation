// SPDX-License-Identifier: MIT

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, ImageComponentType,
    ImageViewKind, PipelineStageMask, RESOURCE_HEAP_BINDING, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, SAMPLER_HEAP_DESCRIPTOR_SET,
};

use crate::command_descriptor_bind::{
    DescriptorPayload, DescriptorWriteEntry, backfill_missing_descriptors,
    make_buffer_descriptor_info,
};
use crate::command_record::{BufferDescriptorLimits, NullDescriptorSupport};

fn spec(set: u32, binding: u32, kind: DescriptorBindingKind, count: u32) -> DescriptorBindingSpec {
    let is_image = matches!(
        kind,
        DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture
    );
    DescriptorBindingSpec {
        set,
        binding,
        kind,
        count,
        stages: PipelineStageMask::FRAGMENT,
        shape: DescriptorBindingShape::Fixed,
        image_component_type: is_image.then_some(ImageComponentType::Float),
        image_view_kind: is_image.then_some(ImageViewKind::Dim2D),
    }
}

#[test]
fn backfills_all_missing_bindings_with_null_descriptors_and_array_elements() {
    let default_sampler = vk::Sampler::from_raw(77);
    let bound_buf = vk::Buffer::from_raw(99);
    let bindings = [
        spec(0, 0, DescriptorBindingKind::UniformBuffer, 1),
        spec(0, 1, DescriptorBindingKind::StorageBuffer, 2),
        spec(1, 0, DescriptorBindingKind::SampledTexture, 1),
        spec(1, 1, DescriptorBindingKind::StorageTexture, 1),
        spec(2, 0, DescriptorBindingKind::Sampler, 2),
        spec(3, 0, DescriptorBindingKind::UniformBuffer, 1),
    ];
    let mut payloads = vec![DescriptorWriteEntry {
        set_idx: 0,
        binding: 0,
        array_element: 0,
        descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
        payload: DescriptorPayload::Buffer(
            vk::DescriptorBufferInfo::default()
                .buffer(bound_buf)
                .offset(16)
                .range(256),
        ),
    }];

    backfill_missing_descriptors(&bindings, 3, default_sampler, true, &mut payloads);

    assert_eq!(payloads.len(), 7);
    assert_eq!(payloads[0].set_idx, 0);
    assert_eq!(payloads[0].binding, 0);
    match payloads[0].payload {
        DescriptorPayload::Buffer(info) => {
            assert_eq!(info.buffer, bound_buf);
            assert_eq!(info.offset, 16);
            assert_eq!(info.range, 256);
        }
        DescriptorPayload::Image(_) => panic!("expected bound buffer payload"),
    }

    for elem in 0..2 {
        let entry = payloads
            .iter()
            .find(|e| e.set_idx == 0 && e.binding == 1 && e.array_element == elem);
        let Some(entry) = entry else {
            panic!("expected backfilled storage buffer element {elem}");
        };
        assert_eq!(entry.descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
        match entry.payload {
            DescriptorPayload::Buffer(info) => {
                assert_eq!(info.buffer, vk::Buffer::null());
                assert_eq!(info.offset, 0);
                assert_eq!(info.range, vk::WHOLE_SIZE);
            }
            DescriptorPayload::Image(_) => panic!("expected buffer payload"),
        }
    }

    let sampled_tex = payloads
        .iter()
        .find(|e| e.set_idx == 1 && e.binding == 0 && e.array_element == 0);
    let Some(sampled_tex) = sampled_tex else {
        panic!("expected backfilled sampled texture");
    };
    assert_eq!(
        sampled_tex.descriptor_type,
        vk::DescriptorType::SAMPLED_IMAGE
    );
    match sampled_tex.payload {
        DescriptorPayload::Image(info) => {
            assert_eq!(info.image_view, vk::ImageView::null());
            assert_eq!(info.image_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }
        DescriptorPayload::Buffer(_) => panic!("expected image payload"),
    }

    let storage_tex = payloads
        .iter()
        .find(|e| e.set_idx == 1 && e.binding == 1 && e.array_element == 0);
    let Some(storage_tex) = storage_tex else {
        panic!("expected backfilled storage texture");
    };
    assert_eq!(
        storage_tex.descriptor_type,
        vk::DescriptorType::STORAGE_IMAGE
    );
    match storage_tex.payload {
        DescriptorPayload::Image(info) => {
            assert_eq!(info.image_view, vk::ImageView::null());
            assert_eq!(info.image_layout, vk::ImageLayout::GENERAL);
        }
        DescriptorPayload::Buffer(_) => panic!("expected image payload"),
    }

    for elem in 0..2 {
        let sampler_entry = payloads
            .iter()
            .find(|e| e.set_idx == 2 && e.binding == 0 && e.array_element == elem);
        let Some(sampler_entry) = sampler_entry else {
            panic!("expected backfilled sampler element {elem}");
        };
        assert_eq!(sampler_entry.descriptor_type, vk::DescriptorType::SAMPLER);
        match sampler_entry.payload {
            DescriptorPayload::Image(info) => assert_eq!(info.sampler, default_sampler),
            DescriptorPayload::Buffer(_) => panic!("expected sampler payload"),
        }
    }
}

#[test]
fn without_null_descriptor_backfills_only_samplers() {
    let default_sampler = vk::Sampler::from_raw(55);
    let bindings = [
        spec(0, 0, DescriptorBindingKind::UniformBuffer, 1),
        spec(0, 1, DescriptorBindingKind::StorageBuffer, 1),
        spec(1, 0, DescriptorBindingKind::SampledTexture, 1),
        spec(1, 1, DescriptorBindingKind::StorageTexture, 1),
        spec(2, 0, DescriptorBindingKind::Sampler, 1),
    ];
    let mut payloads = Vec::new();

    backfill_missing_descriptors(&bindings, 3, default_sampler, false, &mut payloads);

    assert_eq!(payloads.len(), 1);
    assert_eq!(payloads[0].set_idx, 2);
    assert_eq!(payloads[0].binding, 0);
    assert_eq!(payloads[0].descriptor_type, vk::DescriptorType::SAMPLER);
    match payloads[0].payload {
        DescriptorPayload::Image(info) => assert_eq!(info.sampler, default_sampler),
        DescriptorPayload::Buffer(_) => panic!("expected sampler payload"),
    }
}

#[test]
fn aligns_buffer_descriptor_offsets_and_expands_ranges_within_bounds() {
    let buf = vk::Buffer::from_raw(42);
    let ssbo = make_buffer_descriptor_info(
        buf,
        200_000_000,
        167_517_650,
        256,
        4,
        134_217_728,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(ssbo.buffer, buf);
    assert_eq!(ssbo.offset, 167_517_648);
    assert_eq!(ssbo.offset % 4, 0);
    assert_eq!(ssbo.range, 258);

    let ubo = make_buffer_descriptor_info(
        buf,
        4096,
        300,
        128,
        256,
        65_536,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(ubo.offset, 256);
    assert_eq!(ubo.offset % 256, 0);
    assert_eq!(ubo.range, 172);

    let clamped_buf = make_buffer_descriptor_info(
        buf,
        1024,
        1000,
        100,
        16,
        65_536,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(clamped_buf.offset, 992);
    assert_eq!(clamped_buf.range, 32);

    let whole = make_buffer_descriptor_info(
        buf,
        1024,
        100,
        0,
        64,
        65_536,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(whole.offset, 64);
    assert_eq!(whole.range, vk::WHOLE_SIZE);

    let oob = make_buffer_descriptor_info(
        buf,
        1024,
        1024,
        64,
        4,
        65_536,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(oob.buffer, vk::Buffer::null());
    assert_eq!(oob.offset, 0);
    assert_eq!(oob.range, vk::WHOLE_SIZE);
}

#[test]
fn clamps_buffer_descriptor_ranges_to_device_limits() {
    let buf = vk::Buffer::from_raw(42);
    let limits = BufferDescriptorLimits {
        min_uniform_offset_alignment: 256,
        min_storage_offset_alignment: 4,
        max_uniform_buffer_range: 65_536,
        max_storage_buffer_range: 134_217_728,
    };
    assert_eq!(
        limits.for_kind(DescriptorBindingKind::UniformBuffer),
        Some((256, 65_536))
    );
    assert_eq!(
        limits.for_kind(DescriptorBindingKind::StorageBuffer),
        Some((4, 134_217_728))
    );
    assert_eq!(limits.for_kind(DescriptorBindingKind::SampledTexture), None);

    let ubo_explicit = make_buffer_descriptor_info(
        buf,
        262_144,
        512,
        131_072,
        limits.min_uniform_offset_alignment,
        limits.max_uniform_buffer_range,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(ubo_explicit.offset, 512);
    assert_eq!(ubo_explicit.range, 65_536);

    let ubo_whole = make_buffer_descriptor_info(
        buf,
        262_144,
        512,
        0,
        limits.min_uniform_offset_alignment,
        limits.max_uniform_buffer_range,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(ubo_whole.offset, 512);
    assert_eq!(ubo_whole.range, 65_536);

    let ssbo_whole = make_buffer_descriptor_info(
        buf,
        200_000_000,
        0,
        0,
        limits.min_storage_offset_alignment,
        limits.max_storage_buffer_range,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(ssbo_whole.offset, 0);
    assert_eq!(ssbo_whole.range, 134_217_728);

    let oob_no_null = make_buffer_descriptor_info(
        buf,
        262_144,
        262_144,
        64,
        256,
        limits.max_uniform_buffer_range,
        NullDescriptorSupport::Disabled,
    );
    assert_eq!(oob_no_null.buffer, buf);
    assert_eq!(oob_no_null.offset, 0);
    assert_eq!(oob_no_null.range, 65_536);
}

#[test]
fn backfills_low_and_high_bindings_without_duplicates() {
    let default_sampler = vk::Sampler::from_raw(88);
    let bound_low = vk::Buffer::from_raw(101);
    let bound_high = vk::Buffer::from_raw(202);
    let bindings = [
        spec(0, 0, DescriptorBindingKind::UniformBuffer, 1),
        spec(0, 63, DescriptorBindingKind::StorageBuffer, 1),
        spec(0, 63, DescriptorBindingKind::StorageBuffer, 1),
        spec(0, 64, DescriptorBindingKind::UniformBuffer, 1),
        spec(0, 64, DescriptorBindingKind::UniformBuffer, 1),
        spec(0, 128, DescriptorBindingKind::StorageBuffer, 2),
        spec(0, 128, DescriptorBindingKind::StorageBuffer, 2),
        spec(1, 63, DescriptorBindingKind::SampledTexture, 1),
        spec(1, 64, DescriptorBindingKind::Sampler, 1),
    ];
    let mut payloads = vec![
        DescriptorWriteEntry {
            set_idx: 0,
            binding: 0,
            array_element: 0,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            payload: DescriptorPayload::Buffer(
                vk::DescriptorBufferInfo::default()
                    .buffer(bound_low)
                    .offset(0)
                    .range(128),
            ),
        },
        DescriptorWriteEntry {
            set_idx: 0,
            binding: 64,
            array_element: 0,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            payload: DescriptorPayload::Buffer(
                vk::DescriptorBufferInfo::default()
                    .buffer(bound_high)
                    .offset(32)
                    .range(64),
            ),
        },
        DescriptorWriteEntry {
            set_idx: 0,
            binding: 128,
            array_element: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            payload: DescriptorPayload::Buffer(
                vk::DescriptorBufferInfo::default()
                    .buffer(bound_high)
                    .offset(64)
                    .range(64),
            ),
        },
    ];

    backfill_missing_descriptors(&bindings, 2, default_sampler, true, &mut payloads);

    assert_eq!(payloads.len(), 7);
    let count_for = |set_idx: usize, binding: u32, array_element: u32| {
        payloads
            .iter()
            .filter(|e| {
                e.set_idx == set_idx && e.binding == binding && e.array_element == array_element
            })
            .count()
    };
    assert_eq!(count_for(0, 0, 0), 1);
    assert_eq!(count_for(0, 63, 0), 1);
    assert_eq!(count_for(0, 64, 0), 1);
    assert_eq!(count_for(0, 128, 0), 1);
    assert_eq!(count_for(0, 128, 1), 1);
    assert_eq!(count_for(1, 63, 0), 1);
    assert_eq!(count_for(1, 64, 0), 1);

    match payloads[1].payload {
        DescriptorPayload::Buffer(info) => {
            assert_eq!(info.buffer, bound_high);
            assert_eq!(info.offset, 32);
        }
        DescriptorPayload::Image(_) => panic!("expected prebound high binding buffer"),
    }
    let Some(high_elem0) = payloads
        .iter()
        .find(|e| e.set_idx == 0 && e.binding == 128 && e.array_element == 0)
    else {
        panic!("expected backfilled high binding array element 0");
    };
    match high_elem0.payload {
        DescriptorPayload::Buffer(info) => assert_eq!(info.buffer, vk::Buffer::null()),
        DescriptorPayload::Image(_) => panic!("expected null buffer payload"),
    }
    let Some(high_sampler) = payloads
        .iter()
        .find(|e| e.set_idx == 1 && e.binding == 64 && e.array_element == 0)
    else {
        panic!("expected backfilled high sampler binding");
    };
    match high_sampler.payload {
        DescriptorPayload::Image(info) => assert_eq!(info.sampler, default_sampler),
        DescriptorPayload::Buffer(_) => panic!("expected sampler payload"),
    }
}

#[test]
fn backfill_skips_variable_update_after_bind_bindings() {
    let default_sampler = vk::Sampler::from_raw(77);
    let variable_specs = [
        DescriptorBindingSpec {
            set: SAMPLER_HEAP_DESCRIPTOR_SET,
            binding: 0,
            kind: DescriptorBindingKind::Sampler,
            count: 2048,
            stages: PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE,
            shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count: 2048 },
            image_component_type: None,
            image_view_kind: None,
        },
        DescriptorBindingSpec {
            set: RESOURCE_HEAP_STORAGE_BUFFER_SET,
            binding: RESOURCE_HEAP_BINDING,
            kind: DescriptorBindingKind::StorageBuffer,
            count: 1024,
            stages: PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE,
            shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count: 1024 },
            image_component_type: None,
            image_view_kind: None,
        },
        DescriptorBindingSpec {
            set: RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            binding: RESOURCE_HEAP_BINDING,
            kind: DescriptorBindingKind::SampledTexture,
            count: 1024,
            stages: PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE,
            shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count: 1024 },
            image_component_type: None,
            image_view_kind: None,
        },
        DescriptorBindingSpec {
            set: RESOURCE_HEAP_STORAGE_IMAGE_SET,
            binding: RESOURCE_HEAP_BINDING,
            kind: DescriptorBindingKind::StorageTexture,
            count: 1024,
            stages: PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE,
            shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count: 1024 },
            image_component_type: None,
            image_view_kind: None,
        },
    ];
    let mut payloads = Vec::new();
    backfill_missing_descriptors(&variable_specs, 9, default_sampler, true, &mut payloads);
    assert_eq!(payloads.len(), 0);
}
