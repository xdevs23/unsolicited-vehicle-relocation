// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::atomic::Ordering;

use uvr_gfx_core::{
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, PipelineHandle,
    PipelineLayoutDesc, PipelineResolver, PipelineResolverConfig, PipelineStageMask, PipelineTier,
    ShaderStage,
};
use uvr_shader_core::{
    BindingCount, ContainerDecoder, DecodedContainer, RegisterContract, ResourceBinding,
    ResourceKind, ShaderError, WaveSize,
};

use crate::resolver::Tier1PipelineResolver;
use crate::stage_slots::{
    layout_fixed_sampled_image_bindings, layout_fixed_storage_image_bindings,
};
use crate::tests_fixtures::{
    CountingTools, SampleGraphicsInput, TempCacheDir, build_tools, gpl_features, sample_identity,
};
use crate::tests_mock::MockDevice;

struct StorageImageDecoder;

impl ContainerDecoder for StorageImageDecoder {
    fn format_name(&self) -> &'static str {
        "storage_image_bindings"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let image =
            |set, binding, kind| ResourceBinding::new(set, binding, kind, BindingCount::Fixed(1));
        let (stage, bindings) = if raw.first() == Some(&1) {
            (
                ShaderStage::Vertex,
                vec![
                    image(3, 10, ResourceKind::StorageTexture),
                    image(1, 4, ResourceKind::SampledTexture),
                ],
            )
        } else {
            (
                ShaderStage::Fragment,
                vec![
                    image(3, 10, ResourceKind::StorageTexture),
                    image(3, 5, ResourceKind::StorageTexture),
                    image(1, 5, ResourceKind::SampledTexture),
                ],
            )
        };
        Ok(DecodedContainer {
            stage,
            hw_stage: stage,
            bytecode: raw.to_vec(),
            bindings,
            register_contract: RegisterContract {
                user_sgpr_count: 4,
                input_vgpr_count: 2,
                wave_size: WaveSize::Wave32,
                workgroup_size: [64, 1, 1],
                workgroup_id_enables: [false; 3],
                interpolants: Vec::new(),
                vertex_inputs: Vec::new(),
                fragment_attr_locations: Vec::new(),
                mesh: None,
                ps_stage: None,
                vs_stage: None,
            },
            user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

fn open_resolver(config: &PipelineResolverConfig) -> (Tier1PipelineResolver, CountingTools) {
    let (mut tools, counts) = build_tools();
    tools.decoders = vec![Box::new(StorageImageDecoder)];
    let (device, _) = MockDevice::with_identity(gpl_features(), sample_identity(0x3C, 7));
    match Tier1PipelineResolver::new(device, std::sync::Arc::new(tools), config) {
        Ok(resolver) => (resolver, counts),
        Err(err) => panic!("resolver must build: {err}"),
    }
}

#[test]
fn fixed_storage_image_bindings_survive_tier2_swap_and_cached_stage_reload() {
    let temp = TempCacheDir::new("storage-image-bindings");
    let config = PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let input = SampleGraphicsInput::new(77);
    let stages = input.stages();
    let (cold, _) = open_resolver(&config);
    let mut last = None;
    for _ in 0..3 {
        let Ok(resolved) = cold.resolve_graphics(&input.desc, &input.variant, &stages) else {
            panic!("graphics resolve must succeed");
        };
        assert_eq!(
            cold.pipeline_fixed_sampled_image_bindings(resolved.handle),
            vec![4, 5]
        );
        assert_eq!(
            cold.pipeline_fixed_storage_image_bindings(resolved.handle),
            vec![5, 10]
        );
        assert!(cold.flush_and_persist_cache().is_ok());
        last = Some(resolved.tier);
    }
    assert_eq!(last, Some(PipelineTier::Tier2Optimized));
    assert_eq!(
        cold.pipeline_fixed_sampled_image_bindings(PipelineHandle::new(NonZeroU64::MAX)),
        Vec::<u32>::new()
    );
    assert_eq!(
        cold.pipeline_fixed_storage_image_bindings(PipelineHandle::new(NonZeroU64::MAX)),
        Vec::<u32>::new()
    );
    drop(cold);

    let (warm, counts) = open_resolver(&config);
    let Ok(resolved) = warm.resolve_graphics(&input.desc, &input.variant, &stages) else {
        panic!("warm graphics resolve must succeed");
    };
    assert_eq!(
        warm.pipeline_fixed_sampled_image_bindings(resolved.handle),
        vec![4, 5]
    );
    assert_eq!(
        warm.pipeline_fixed_storage_image_bindings(resolved.handle),
        vec![5, 10]
    );
    assert_eq!(counts.lifts.load(Ordering::SeqCst), 0);
    assert_eq!(counts.emits.load(Ordering::SeqCst), 0);
}

#[test]
fn only_fixed_storage_textures_on_the_storage_set_are_listed_once_in_order() {
    let spec = |set, binding, kind, shape| DescriptorBindingSpec {
        set,
        binding,
        kind,
        count: 1,
        stages: PipelineStageMask::COMPUTE,
        shape,
        image_component_type: None,
        image_view_kind: None,
    };
    let fixed = DescriptorBindingShape::Fixed;
    let variable = DescriptorBindingShape::VariableUpdateAfterBind { max_count: 8 };
    let layout = PipelineLayoutDesc {
        bindings: vec![
            spec(1, 7, DescriptorBindingKind::SampledTexture, fixed),
            spec(1, 3, DescriptorBindingKind::SampledTexture, fixed),
            spec(1, 7, DescriptorBindingKind::SampledTexture, fixed),
            spec(1, 4, DescriptorBindingKind::SampledTexture, variable),
            spec(1, 8, DescriptorBindingKind::StorageTexture, fixed),
            spec(7, 0, DescriptorBindingKind::SampledTexture, fixed),
            spec(3, 9, DescriptorBindingKind::StorageTexture, fixed),
            spec(3, 2, DescriptorBindingKind::StorageTexture, fixed),
            spec(3, 9, DescriptorBindingKind::StorageTexture, fixed),
            spec(3, 4, DescriptorBindingKind::StorageTexture, variable),
            spec(3, 6, DescriptorBindingKind::SampledTexture, fixed),
            spec(8, 0, DescriptorBindingKind::StorageTexture, fixed),
        ],
        push_constant_bytes: 0,
    };
    assert_eq!(layout_fixed_sampled_image_bindings(&layout), vec![3, 7]);
    assert_eq!(layout_fixed_storage_image_bindings(&layout), vec![2, 9]);
}
