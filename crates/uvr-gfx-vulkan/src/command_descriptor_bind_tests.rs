// SPDX-License-Identifier: MIT

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    DescriptorBindingKind, DescriptorBindingSpec, ImageComponentType, PipelineStageMask,
};

use crate::command_descriptor_bind::{
    DescriptorPayload, DescriptorWriteEntry, backfill_missing_descriptors,
};

fn spec(set: u32, binding: u32, kind: DescriptorBindingKind, count: u32) -> DescriptorBindingSpec {
    let image_component_type = matches!(
        kind,
        DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture
    )
    .then_some(ImageComponentType::Float);
    DescriptorBindingSpec {
        set,
        binding,
        kind,
        count,
        stages: PipelineStageMask::FRAGMENT,
        image_component_type,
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
