// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GpuFeatureFlags, InputElementSummary, PixelFormat,
    PrimitiveTopology, ShaderStage, StageBytecodeRef,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    ContainerDecoder, DecodedContainer, PipelineCompilerSlot, RegisterContract, ShaderError,
    VertexInputSemantic, WaveSize,
};

use crate::compile::resolve_vertex_inputs;
use crate::register;
use crate::tests_fixtures::{build_tools, make_graphics_desc, tier2_test_config};
use crate::tests_mock::MockDevice;

struct VertexSemanticDecoder {
    vs_inputs: Vec<VertexInputSemantic>,
}

impl ContainerDecoder for VertexSemanticDecoder {
    fn format_name(&self) -> &'static str {
        "vertex_semantics"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            _ => ShaderStage::Fragment,
        };
        let vertex_inputs = if stage == ShaderStage::Vertex {
            self.vs_inputs.clone()
        } else {
            Vec::new()
        };
        Ok(DecodedContainer {
            stage,
            hw_stage: stage,
            bytecode: raw.to_vec(),
            bindings: Vec::new(),
            register_contract: RegisterContract {
                user_sgpr_count: 4,
                input_vgpr_count: 4,
                wave_size: WaveSize::Wave32,
                workgroup_size: [1, 1, 1],
                workgroup_id_enables: [false; 3],
                interpolants: Vec::new(),
                vertex_inputs,
                fragment_attr_locations: Vec::new(),
                mesh: None,
            },
            user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

fn input_elem(name: &str, format: PixelFormat) -> InputElementSummary {
    InputElementSummary {
        semantic_name: String::from(name),
        semantic_index: 0,
        format,
        input_slot: 0,
        aligned_byte_offset: None,
        per_instance: false,
        instance_step_rate: 0,
        shader_location: None,
    }
}

#[test]
fn resolves_reordered_pso_elements_against_vs_isg1_semantics_and_preserves_offsets_and_stride() {
    let vs_inputs = vec![
        VertexInputSemantic {
            semantic_name: String::from("POSITION"),
            semantic_index: 0,
            register: 0,
        },
        VertexInputSemantic {
            semantic_name: String::from("TEXCOORD"),
            semantic_index: 0,
            register: 1,
        },
        VertexInputSemantic {
            semantic_name: String::from("COLOR"),
            semantic_index: 0,
            register: 2,
        },
    ];
    let pso_elements = vec![
        input_elem("POSITION", PixelFormat::Rgb32Float),
        input_elem("color", PixelFormat::Rgba8Unorm),
        input_elem("TexCoord", PixelFormat::Rg32Float),
        input_elem("NORMAL", PixelFormat::Rgb32Float),
    ];

    let (matched_elements, strides) = resolve_vertex_inputs(&pso_elements, &[], &vs_inputs);
    let summary: Vec<(&str, Option<u32>, Option<u32>)> = matched_elements
        .iter()
        .map(|e| {
            (
                e.semantic_name.as_str(),
                e.shader_location,
                e.aligned_byte_offset,
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            ("POSITION", Some(0), Some(0)),
            ("color", Some(2), Some(12)),
            ("TexCoord", Some(1), Some(16)),
        ]
    );
    assert_eq!(strides, vec![36]);

    let (passthrough, passthrough_strides) = resolve_vertex_inputs(&pso_elements, &[40], &[]);
    assert_eq!(passthrough, pso_elements);
    assert_eq!(passthrough_strides, vec![40]);

    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected compiler: {err}"),
    };
    let (mut tools, _counts) = build_tools();
    tools.decoders = vec![Box::new(VertexSemanticDecoder { vs_inputs })];
    let factory = compiler.build_resolver_factory(tools);

    let vs_bytes = [1u8, 0x10];
    let fs_bytes = [2u8, 0x20];
    let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes());
    let fs_digest = ContentDigest::from_bytes(*blake3::hash(&fs_bytes).as_bytes());
    let mut gfx_desc = make_graphics_desc(42, false, vs_digest, fs_digest);
    gfx_desc.input_elements = pso_elements;
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    };
    let stages = [
        StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: vs_digest,
            bytes: &vs_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ];

    for (device, counters) in [
        MockDevice::new(true),
        MockDevice::with_features(
            GpuFeatureFlags::TIMELINE_SEMAPHORE | GpuFeatureFlags::DYNAMIC_RENDERING,
        ),
    ] {
        let resolver = match factory.create_resolver(device, &tier2_test_config()) {
            Ok(r) => r,
            Err(err) => panic!("failed to create resolver: {err}"),
        };
        if let Err(err) = resolver.resolve_graphics(&gfx_desc, &variant, &stages) {
            panic!("graphics resolve failed: {err}");
        }
        let guard = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("mock counters poisoned: {err}"),
        };
        assert_eq!(guard.last_vi_elements, matched_elements);
        assert_eq!(guard.last_vi_strides, vec![36]);
    }
}
