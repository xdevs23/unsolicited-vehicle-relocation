// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::Arc;

use uvr_gfx_core::{
    CompareOp, CompiledShaderStage, ContentDigest, DrawVariantKey, GpuFeatureFlags,
    ImageComponentType, ImageViewKind, InputElementSummary, PipelineCacheIdentity, PipelineKind,
    PipelineStageMask, PipelineStateDescriptor, PipelineStreamOutputSummary,
    PipelineViewInstancingSummary, PixelFormat, PrimitiveTopology, RootArgumentKind,
    RootArgumentLayout, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter,
    ShaderStage, StreamOutputEntrySummary, ViewInstanceLocationSummary,
};
use uvr_shader_core::{
    BindingCount, LoweringFeatureFlags, LoweringTarget, ResourceBinding, ResourceKind,
    VertexInputSemantic,
};

use crate::bin_io::lowering_target_fingerprint;
use crate::cache_types::PipelineCacheKind;
use crate::compile::CompiledStageEntry;
use crate::disk_cache::{CacheDecodeFailure, cache_paths_for, load_startup_cache};
use crate::observed_cache::{
    ObservedPipelineEntry, ObservedPipelineMap, decode_observed_manifest, digest_observed_manifest,
    digest_observed_manifest_with_hits, encode_observed_manifest, load_observed_manifest,
    persist_observed_manifest,
};
use crate::stage_cache::{
    PersistedCompiledVariant, StageArtifact, StageArtifactKey, decode_stage_artifact,
    encode_stage_artifact, enforce_storage_budget, load_stage_artifact, persist_stage_artifact,
    prune_stage_cache_to_budget, stage_artifact_path, stage_compiler_fingerprint,
};
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, mock_gpu_capabilities};
use crate::tests_mock::MockDevice;

fn sample_identity(driver_version: u32) -> PipelineCacheIdentity {
    PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [0x4B; 16],
        driver_version,
    }
}

fn sample_target() -> LoweringTarget {
    let caps = mock_gpu_capabilities(
        GpuFeatureFlags::TIMELINE_SEMAPHORE
            | GpuFeatureFlags::SHADER_FLOAT16
            | GpuFeatureFlags::SHADER_INT64,
        sample_identity(1),
    );
    LoweringTarget::from_gpu_capabilities(&caps)
}

fn sample_graphics_entry() -> ObservedPipelineEntry {
    let mut input = SampleGraphicsInput::new(31);
    input.desc.root_signature_digest = Some(ContentDigest::from_bytes([0xAA; 32]));
    input.desc.root_argument_layout = Some(
        RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(8),
                is_sampler: false,
            },
            RootArgumentKind::RootConstants {
                num_32bit_values: 4,
            },
            RootArgumentKind::RootCbv,
            RootArgumentKind::RootSrv,
            RootArgumentKind::RootUav,
        ])
        .with_static_sampler_slot_end(2),
    );
    input.desc.input_elements = vec![InputElementSummary {
        semantic_name: String::from("POSITION"),
        semantic_index: 0,
        format: PixelFormat::Rgb32Float,
        input_slot: 0,
        aligned_byte_offset: Some(0),
        per_instance: false,
        instance_step_rate: 0,
        shader_location: Some(0),
    }];
    input.desc.stream_output = PipelineStreamOutputSummary {
        entries: vec![StreamOutputEntrySummary {
            stream: 0,
            semantic_name: String::from("SV_POSITION"),
            semantic_index: 0,
            start_component: 0,
            component_count: 4,
            output_slot: 0,
        }],
        buffer_strides: vec![16],
        rasterized_stream: 0,
    };
    input.desc.view_instancing = PipelineViewInstancingSummary {
        locations: vec![ViewInstanceLocationSummary {
            viewport_array_index: 1,
            render_target_array_index: 2,
        }],
        flags: 3,
    };
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::PatchList(4),
        vertex_strides: vec![12, 32],
        index_format: PixelFormat::R32Uint,
        bound_rtv_formats: vec![PixelFormat::Rgba16Float],
        bound_dsv_format: PixelFormat::D32Float,
    };
    let stage_digests = input.desc.stage_digests.clone();
    ObservedPipelineEntry {
        desc: input.desc,
        variant: Some(variant),
        stage_digests,
        first_seen_ordinal: 7,
        hit_count: 42,
    }
}

fn sample_compute_entry() -> ObservedPipelineEntry {
    let cs_digest = ContentDigest::from_bytes(*blake3::hash(b"compute-shader-bytes").as_bytes());
    let base = SampleGraphicsInput::new(32).desc;
    let desc = PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([0xC5; 32]),
        kind: PipelineKind::Compute,
        stages: PipelineStageMask::COMPUTE,
        stage_digests: vec![(ShaderStage::Compute, cs_digest)],
        color_formats: Vec::new(),
        ..base
    };
    ObservedPipelineEntry {
        desc,
        variant: None,
        stage_digests: vec![(ShaderStage::Compute, cs_digest)],
        first_seen_ordinal: 12,
        hit_count: 99,
    }
}

fn sample_stage_artifact(
    stage: ShaderStage,
    raw_bytecode: &[u8],
    target_fingerprint: ContentDigest,
    compiler_fingerprint: ContentDigest,
) -> StageArtifact {
    let stage_digest = ContentDigest::from_bytes(*blake3::hash(raw_bytecode).as_bytes());
    let sampler = SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Nearest,
        mipmap_mode: SamplerFilter::Linear,
        address_u: SamplerAddressMode::Repeat,
        address_v: SamplerAddressMode::ClampToBorder,
        address_w: SamplerAddressMode::MirrorClampToEdge,
        mip_lod_bias_bits: 0x3F00_0000,
        anisotropy_enable: true,
        max_anisotropy: 8,
        compare_op: Some(CompareOp::LessOrEqual),
        min_lod_bits: 0,
        max_lod_bits: 0x4100_0000,
        border_color: SamplerBorderColor::OpaqueWhite,
    };
    let mut image_component_types = BTreeMap::new();
    image_component_types.extend([((0, 2), ImageComponentType::DepthCompare)]);
    let mut image_view_kinds = BTreeMap::new();
    image_view_kinds.extend([((0, 2), ImageViewKind::Dim2DArray)]);
    let entry = CompiledStageEntry {
        stage: CompiledShaderStage {
            stage,
            spirv_words: vec![0x0723_0203, 0x0001_0500, 0, 10, 0],
            entry_point: String::from("main"),
            required_subgroup_size: Some(32),
            require_full_subgroups: true,
        },
        bindings: vec![
            ResourceBinding::new(0, 0, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
            ResourceBinding::new(
                2,
                1,
                ResourceKind::InlineSampler(sampler),
                BindingCount::Fixed(1),
            ),
            ResourceBinding::new(0, 2, ResourceKind::SampledTexture, BindingCount::Unbounded),
            ResourceBinding::new(5, 0, ResourceKind::GlobalVaTable, BindingCount::Fixed(1)),
            ResourceBinding::new(
                5,
                1,
                ResourceKind::BufferStrideTable,
                BindingCount::Fixed(1),
            ),
        ],
        root_push_constant_bytes: 16,
        image_component_types,
        image_view_kinds,
        vertex_inputs: vec![VertexInputSemantic {
            semantic_name: String::from("POSITION"),
            semantic_index: 0,
            register: 0,
        }],
        vs_outputs: Vec::new(),
        ps_flat_inputs: Vec::new(),
        workgroup_size: [64, 1, 1],
        uses_heap_guest_address: false,
    };
    let pre_bindings = entry.bindings.clone();
    StageArtifact {
        stage,
        stage_digest,
        target_fingerprint,
        compiler_fingerprint,
        raw_bytecode: raw_bytecode.to_vec(),
        pre_remap_bindings: vec![(ContentDigest::from_bytes([0xD2; 32]), pre_bindings)],
        compiled_variants: vec![PersistedCompiledVariant {
            emitted_key: ContentDigest::from_bytes([0xE1; 32]),
            entry,
        }],
    }
}

#[test]
fn observed_manifest_round_trips_graphics_and_compute_entries_and_rejects_corruption() {
    let temp = TempCacheDir::new("observed_rt");
    let id = sample_identity(5);
    let gfx = sample_graphics_entry();
    let cmp = sample_compute_entry();
    let gfx_key = match gfx.pipeline_key() {
        Ok(k) => k,
        Err(err) => panic!("gfx key failed: {err}"),
    };
    let cmp_key = match cmp.pipeline_key() {
        Ok(k) => k,
        Err(err) => panic!("cmp key failed: {err}"),
    };
    assert_eq!(gfx_key.0, PipelineCacheKind::Graphics);
    assert_eq!(cmp_key.0, PipelineCacheKind::Compute);

    let mut manifest = ObservedPipelineMap::new();
    manifest.extend([(gfx_key, Arc::new(gfx)), (cmp_key, Arc::new(cmp))]);
    let digest_before = digest_observed_manifest(&manifest);
    let full_before = digest_observed_manifest_with_hits(&manifest);
    assert!(digest_before.is_some());
    assert!(digest_observed_manifest(&ObservedPipelineMap::new()).is_none());

    let mut manifest_more_hits = manifest.clone();
    if let Some(entry_arc) = manifest_more_hits.get_mut(&cmp_key) {
        Arc::make_mut(entry_arc).hit_count = 500;
    }
    assert_eq!(digest_observed_manifest(&manifest_more_hits), digest_before);
    assert_ne!(
        digest_observed_manifest_with_hits(&manifest_more_hits),
        full_before
    );

    let written = match persist_observed_manifest(&temp.path, &id, &manifest) {
        Ok(bytes) => bytes,
        Err(err) => panic!("persist observed failed: {err}"),
    };
    assert!(written > 0);

    let reloaded = load_observed_manifest(&temp.path, &id);
    assert_eq!(reloaded, manifest);

    let other_id = sample_identity(6);
    assert!(load_observed_manifest(&temp.path, &other_id).is_empty());

    let encoded = match encode_observed_manifest(&id, &manifest) {
        Ok(b) => b,
        Err(err) => panic!("encode observed failed: {err}"),
    };
    let mut one_bad_entry = encoded.clone();
    let header_len = 4 + 4 * 5 + id.cache_uuid.len();
    one_bad_entry[header_len + 4] ^= 0xFF;
    let body_end = one_bad_entry.len() - blake3::OUT_LEN;
    let recomputed = blake3::hash(&one_bad_entry[..body_end]);
    one_bad_entry[body_end..].copy_from_slice(recomputed.as_bytes());
    let partial = match decode_observed_manifest(&id, &one_bad_entry) {
        Ok(map) => map,
        Err(err) => panic!("expected per-entry skip on single corrupt entry, got {err}"),
    };
    assert_eq!(partial.len(), 1);
    assert!(partial.contains_key(&cmp_key));

    assert_eq!(
        decode_observed_manifest(&other_id, &encoded),
        Err(CacheDecodeFailure::IdentityMismatch)
    );
    assert_eq!(
        decode_observed_manifest(&id, &encoded[..encoded.len() / 2]),
        Err(CacheDecodeFailure::ChecksumMismatch)
    );
    assert_eq!(
        decode_observed_manifest(&id, &encoded[..8]),
        Err(CacheDecodeFailure::Truncated)
    );
    let mut bad_magic = encoded.clone();
    bad_magic[0] ^= 0xFF;
    let body_len = bad_magic.len() - blake3::OUT_LEN;
    let fixed_hash = blake3::hash(&bad_magic[..body_len]);
    bad_magic[body_len..].copy_from_slice(fixed_hash.as_bytes());
    assert_eq!(
        decode_observed_manifest(&id, &bad_magic),
        Err(CacheDecodeFailure::InvalidHeader)
    );

    let paths = cache_paths_for(&temp.path, &id);
    let mut corrupted = encoded;
    if let Some(last) = corrupted.last_mut() {
        *last ^= 0xAA;
    }
    if let Err(err) = fs::write(&paths.observed, &corrupted) {
        panic!("failed corrupting observed file: {err}");
    }
    assert!(load_observed_manifest(&temp.path, &id).is_empty());
}

#[test]
fn stage_artifact_round_trips_and_invalidates_on_target_compiler_or_corruption() {
    let temp = TempCacheDir::new("stage_art");
    let id = sample_identity(9);
    let target = sample_target();
    let target_fp = lowering_target_fingerprint(&target);
    let compiler_fp = stage_compiler_fingerprint();
    assert_ne!(compiler_fp, ContentDigest::default());
    let artifact = sample_stage_artifact(
        ShaderStage::Compute,
        b"raw-compute-stage-bytecode-payload",
        target_fp,
        compiler_fp,
    );
    let key = artifact.key();

    let saved = match persist_stage_artifact(&temp.path, &id, &artifact, true) {
        Ok(bytes) => bytes,
        Err(err) => panic!("persist stage artifact failed: {err}"),
    };
    assert!(saved > 0);
    assert_eq!(
        load_stage_artifact(&temp.path, &id, key),
        Some(artifact.clone())
    );

    let mut alt_target = target;
    alt_target.features.insert(LoweringFeatureFlags::FLOAT64);
    let alt_fp = lowering_target_fingerprint(&alt_target);
    assert_ne!(alt_fp, target_fp);

    let encoded = match encode_stage_artifact(&id, &artifact) {
        Ok(b) => b,
        Err(err) => panic!("encode stage artifact failed: {err}"),
    };
    assert_eq!(
        decode_stage_artifact(
            &id,
            StageArtifactKey {
                target_fingerprint: alt_fp,
                ..key
            },
            &encoded,
        ),
        Err(CacheDecodeFailure::IdentityMismatch)
    );
    let mut alt_compiler_bytes = *compiler_fp.as_bytes();
    alt_compiler_bytes[0] ^= 0x01;
    assert_eq!(
        decode_stage_artifact(
            &id,
            StageArtifactKey {
                compiler_fingerprint: ContentDigest::from_bytes(alt_compiler_bytes),
                ..key
            },
            &encoded,
        ),
        Err(CacheDecodeFailure::IdentityMismatch)
    );
    assert_eq!(
        decode_stage_artifact(&sample_identity(10), key, &encoded),
        Err(CacheDecodeFailure::IdentityMismatch)
    );
    assert_eq!(
        decode_stage_artifact(
            &id,
            StageArtifactKey {
                stage_digest: ContentDigest::from_bytes([0x99; 32]),
                ..key
            },
            &encoded,
        ),
        Err(CacheDecodeFailure::PayloadMalformed)
    );

    let artifact_path = stage_artifact_path(&temp.path, &id, key);
    if let Err(err) = fs::write(&artifact_path, &encoded[..10]) {
        panic!("failed truncating stage artifact: {err}");
    }
    assert_eq!(load_stage_artifact(&temp.path, &id, key), None);
}

#[test]
fn startup_cache_cleans_stale_stage_temps_and_loads_observed_manifest() {
    let temp = TempCacheDir::new("stage_crash");
    let id = sample_identity(11);
    let paths = cache_paths_for(&temp.path, &id);
    if let Err(err) = fs::create_dir_all(&paths.stages_dir) {
        panic!("create stages dir failed: {err}");
    }
    let stale_stage_tmp = paths.stages_dir.join(".deadbeef.stage.tmp.1234.0");
    if let Err(err) = fs::write(&stale_stage_tmp, b"partial-stage") {
        panic!("write stale stage tmp failed: {err}");
    }

    let cmp = sample_compute_entry();
    let cmp_key = match cmp.pipeline_key() {
        Ok(k) => k,
        Err(err) => panic!("cmp key failed: {err}"),
    };
    let mut manifest = ObservedPipelineMap::new();
    manifest.extend([(cmp_key, Arc::new(cmp))]);
    assert!(persist_observed_manifest(&temp.path, &id, &manifest).is_ok());

    let (device, _counters) = MockDevice::with_identity(GpuFeatureFlags::TIMELINE_SEMAPHORE, id);
    let startup = load_startup_cache(&temp.path, device.as_ref());
    assert!(!stale_stage_tmp.exists());
    assert_eq!(startup.observed_pipelines, manifest);
}

#[test]
fn storage_budget_prunes_unprotected_stages_first_and_queries_statvfs() {
    let temp = TempCacheDir::new("stage_budget");
    let id = sample_identity(12);
    let target_fp = lowering_target_fingerprint(&sample_target());

    let mut artifacts = Vec::new();
    for idx in 0u8..4 {
        let mut payload = vec![idx; 1024];
        payload[0] = idx;
        let art = sample_stage_artifact(
            ShaderStage::Vertex,
            &payload,
            target_fp,
            stage_compiler_fingerprint(),
        );
        assert!(persist_stage_artifact(&temp.path, &id, &art, true).is_ok());
        artifacts.push(art);
    }

    let protected_hash = artifacts[0].key().content_hash();
    let mut protected = BTreeSet::new();
    protected.extend([protected_hash]);

    let paths = cache_paths_for(&temp.path, &id);
    let protected_path = stage_artifact_path(&temp.path, &id, artifacts[0].key());
    let single_size = match fs::metadata(&protected_path) {
        Ok(m) => m.len(),
        Err(err) => panic!("metadata failed: {err}"),
    };

    let budget = single_size / 2;
    let reclaimed = match prune_stage_cache_to_budget(&paths.stages_dir, &protected, 0, budget) {
        Ok(bytes) => bytes,
        Err(err) => panic!("prune failed: {err}"),
    };
    assert_eq!(reclaimed, single_size.saturating_mul(3));
    assert!(protected_path.exists());

    let live_reclaimed = enforce_storage_budget(&temp.path, &id, &protected);
    assert!(live_reclaimed.is_ok());
}
