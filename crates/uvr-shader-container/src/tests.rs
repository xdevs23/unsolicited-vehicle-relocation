// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, ContainerDecoderSlot, ContainerErrorKind, InterpolationMode, RegisterContract,
    ResourceBinding, ResourceKind, ShaderError, ShaderStage, WaveSize,
};

use crate::dxbc::compute_dxbc_digest;
use crate::register;

struct XdatSpec<'a> {
    stage: u8,
    hw_stage: u8,
    wave_size: u8,
    user_sgpr_count: u8,
    input_vgpr_count: u8,
    workgroup_size: [u32; 3],
    interpolants: &'a [(u32, u8)],
    bindings: &'a [(u32, u32, u8, u32)],
    bytecode: &'a [u8],
}

fn encode_xdat(spec: &XdatSpec<'_>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"XDAT");
    out.extend_from_slice(&1u16.to_le_bytes());
    out.push(spec.stage);
    out.push(spec.hw_stage);
    out.push(spec.wave_size);
    out.push(spec.user_sgpr_count);
    out.push(spec.input_vgpr_count);
    out.push(0);
    for dim in spec.workgroup_size {
        out.extend_from_slice(&dim.to_le_bytes());
    }
    let Ok(interp_len) = u16::try_from(spec.interpolants.len()) else {
        panic!("test interpolant count fits in u16");
    };
    let Ok(bind_len) = u16::try_from(spec.bindings.len()) else {
        panic!("test binding count fits in u16");
    };
    let Ok(code_len) = u32::try_from(spec.bytecode.len()) else {
        panic!("test bytecode length fits in u32");
    };
    out.extend_from_slice(&interp_len.to_le_bytes());
    out.extend_from_slice(&bind_len.to_le_bytes());
    out.extend_from_slice(&code_len.to_le_bytes());
    for &(loc, mode) in spec.interpolants {
        out.extend_from_slice(&loc.to_le_bytes());
        out.push(mode);
        out.extend_from_slice(&[0, 0, 0]);
    }
    for &(set, binding, kind, count) in spec.bindings {
        out.extend_from_slice(&set.to_le_bytes());
        out.extend_from_slice(&binding.to_le_bytes());
        out.push(kind);
        out.extend_from_slice(&[0, 0, 0]);
        out.extend_from_slice(&count.to_le_bytes());
    }
    out.extend_from_slice(spec.bytecode);
    out
}

pub(super) fn encode_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let chunk_count = chunks.len();
    let table_end = 32 + chunk_count * 4;
    let mut offsets = Vec::new();
    let mut cursor = table_end;
    for &(_, payload) in chunks {
        offsets.push(cursor);
        let padded = (payload.len() + 3) & !3;
        cursor += 8 + padded;
    }

    let Ok(total_size) = u32::try_from(cursor) else {
        panic!("test DXBC fits in u32");
    };
    let Ok(count_u32) = u32::try_from(chunk_count) else {
        panic!("test chunk count fits in u32");
    };

    let mut out = Vec::new();
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total_size.to_le_bytes());
    out.extend_from_slice(&count_u32.to_le_bytes());
    for off in offsets {
        let Ok(off_u32) = u32::try_from(off) else {
            panic!("test offset fits in u32");
        };
        out.extend_from_slice(&off_u32.to_le_bytes());
    }
    for &(fourcc, payload) in chunks {
        out.extend_from_slice(fourcc);
        let Ok(len_u32) = u32::try_from(payload.len()) else {
            panic!("test chunk payload fits in u32");
        };
        out.extend_from_slice(&len_u32.to_le_bytes());
        out.extend_from_slice(payload);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }

    let Ok(digest) = compute_dxbc_digest(&out[20..]) else {
        panic!("test DXBC digest computes");
    };
    out[4..20].copy_from_slice(&digest);
    out
}

fn encode_sample_rts0_v11() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    let samplers_off_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let mut off_positions = Vec::new();
    for (param_type, visibility) in [(2u32, 0u32), (1, 0), (0, 0), (2, 1)] {
        out.extend_from_slice(&param_type.to_le_bytes());
        out.extend_from_slice(&visibility.to_le_bytes());
        off_positions.push(out.len());
        out.extend_from_slice(&0u32.to_le_bytes());
    }

    let p0_off = u32::try_from(out.len()).unwrap_or(0);
    out[off_positions[0]..off_positions[0] + 4].copy_from_slice(&p0_off.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let p1_off = u32::try_from(out.len()).unwrap_or(0);
    out[off_positions[1]..off_positions[1] + 4].copy_from_slice(&p1_off.to_le_bytes());
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());

    let p2_off = u32::try_from(out.len()).unwrap_or(0);
    out[off_positions[2]..off_positions[2] + 4].copy_from_slice(&p2_off.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    let ranges_off = u32::try_from(out.len() + 4).unwrap_or(0);
    out.extend_from_slice(&ranges_off.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&u32::MAX.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let p3_off = u32::try_from(out.len()).unwrap_or(0);
    out[off_positions[3]..off_positions[3] + 4].copy_from_slice(&p3_off.to_le_bytes());
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let samplers_off = u32::try_from(out.len()).unwrap_or(0);
    out[samplers_off_pos..samplers_off_pos + 4].copy_from_slice(&samplers_off.to_le_bytes());
    for idx in 0..13u32 {
        let word: u32 = match idx {
            10 => 4,
            11 => 2,
            _ => 0,
        };
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

#[test]
fn decodes_standalone_xdat_and_computes_deterministic_blake3_digest() {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(decoder) = store.one::<ContainerDecoderSlot>() else {
        panic!("decoder must be registered");
    };
    assert_eq!(decoder.format_name(), "dxbc-xdat");

    let bytecode = 0xBF81_0000u32.to_le_bytes();
    let blob = encode_xdat(&XdatSpec {
        stage: 6,
        hw_stage: 4,
        wave_size: 32,
        user_sgpr_count: 6,
        input_vgpr_count: 3,
        workgroup_size: [1, 1, 1],
        interpolants: &[(0, 0), (1, 1), (2, 2)],
        bindings: &[(0, 0, 1, 1)],
        bytecode: &bytecode,
    });

    let Ok(parsed) = decoder.decode(&blob) else {
        panic!("valid standalone XDAT must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Fragment);
    assert_eq!(parsed.hw_stage, ShaderStage::Fragment);
    assert_eq!(parsed.bytecode, bytecode);
    assert_eq!(
        parsed.register_contract,
        RegisterContract {
            user_sgpr_count: 6,
            input_vgpr_count: 3,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            interpolants: vec![
                (0, InterpolationMode::Smooth),
                (1, InterpolationMode::Flat),
                (2, InterpolationMode::NoPerspective),
            ],
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        }
    );
    assert_eq!(
        parsed.bindings,
        vec![ResourceBinding {
            set: 0,
            binding: 0,
            kind: ResourceKind::SampledTexture,
            count: BindingCount::Fixed(1),
        }]
    );
    assert_eq!(parsed.content_digest, *blake3::hash(&blob).as_bytes());
}

#[test]
fn decodes_dxbc_with_xdat_and_rts0_filtering_root_constants_and_unbounded() {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(decoder) = store.one::<ContainerDecoderSlot>() else {
        panic!("decoder must be registered");
    };

    let isa_bytes = 0xBF81_0000u32.to_le_bytes();
    let xdat = encode_xdat(&XdatSpec {
        stage: 7,
        hw_stage: 5,
        wave_size: 64,
        user_sgpr_count: 4,
        input_vgpr_count: 1,
        workgroup_size: [64, 1, 1],
        interpolants: &[],
        bindings: &[],
        bytecode: &isa_bytes,
    });
    let rts0 = encode_sample_rts0_v11();
    let dxbc = encode_dxbc(&[(b"RTS0", &rts0), (b"XDAT", &xdat)]);

    let Ok(parsed) = decoder.decode(&dxbc) else {
        panic!("valid DXBC+XDAT+RTS0 must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Compute);
    assert_eq!(parsed.hw_stage, ShaderStage::Compute);
    assert_eq!(parsed.register_contract.wave_size, WaveSize::Wave64);
    assert_eq!(parsed.register_contract.workgroup_size, [64, 1, 1]);
    assert_eq!(parsed.bytecode, isa_bytes);
    assert_eq!(
        parsed.bindings,
        vec![
            ResourceBinding {
                set: 0,
                binding: 0,
                kind: ResourceKind::UniformBuffer,
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 0,
                binding: 5,
                kind: ResourceKind::RootConstants {
                    num_32bit_values: 16,
                },
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 1,
                binding: 3,
                kind: ResourceKind::SampledTexture,
                count: BindingCount::Unbounded,
            },
            ResourceBinding {
                set: 2,
                binding: 4,
                kind: ResourceKind::Sampler,
                count: BindingCount::Fixed(1),
            },
        ]
    );
    assert_eq!(parsed.content_digest, *blake3::hash(&dxbc).as_bytes());
}

#[test]
fn rejects_malformed_trailing_duplicate_conflicting_and_metadata_free_containers() {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(decoder) = store.one::<ContainerDecoderSlot>() else {
        panic!("decoder must be registered");
    };

    let isa_bytes = 0xBF81_0000u32.to_le_bytes();
    let xdat_with_isa = encode_xdat(&XdatSpec {
        stage: 7,
        hw_stage: 5,
        wave_size: 32,
        user_sgpr_count: 0,
        input_vgpr_count: 0,
        workgroup_size: [1, 1, 1],
        interpolants: &[],
        bindings: &[],
        bytecode: &isa_bytes,
    });

    let mut xdat_trailing = xdat_with_isa.clone();
    xdat_trailing.extend_from_slice(&[0u8; 4]);
    assert_eq!(
        decoder.decode(&xdat_trailing),
        Err(ShaderError::InvalidContainer {
            offset: xdat_with_isa.len(),
            reason: ContainerErrorKind::MalformedHeader,
        })
    );

    let dxbc_valid = encode_dxbc(&[(b"XDAT", &xdat_with_isa)]);
    let mut dxbc_trailing = dxbc_valid.clone();
    dxbc_trailing.extend_from_slice(&[0u8; 4]);
    assert_eq!(
        decoder.decode(&dxbc_trailing),
        Err(ShaderError::InvalidContainer {
            offset: 24,
            reason: ContainerErrorKind::MalformedHeader,
        })
    );

    let mut bad_checksum = dxbc_valid;
    bad_checksum[4] ^= 0xFF;
    assert_eq!(
        decoder.decode(&bad_checksum),
        Err(ShaderError::InvalidContainer {
            offset: 4,
            reason: ContainerErrorKind::ChecksumMismatch,
        })
    );

    let g10b_only = encode_dxbc(&[(b"G10B", &isa_bytes)]);
    assert!(matches!(
        decoder.decode(&g10b_only),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::InvalidMetadata,
            ..
        })
    ));

    let conflicting = encode_dxbc(&[(b"XDAT", &xdat_with_isa), (b"BINP", &isa_bytes)]);
    assert!(matches!(
        decoder.decode(&conflicting),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let dup_xdat = encode_dxbc(&[(b"XDAT", &xdat_with_isa), (b"XDAT", &xdat_with_isa)]);
    assert!(matches!(
        decoder.decode(&dup_xdat),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));
}

#[test]
fn rejects_invalid_workgroup_hw_stage_binding_conflict_and_allows_split_xdat_g10b() {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(decoder) = store.one::<ContainerDecoderSlot>() else {
        panic!("decoder must be registered");
    };
    let isa_bytes = 0xBF81_0000u32.to_le_bytes();

    let zero_wg = encode_xdat(&XdatSpec {
        stage: 7,
        hw_stage: 5,
        wave_size: 32,
        user_sgpr_count: 0,
        input_vgpr_count: 0,
        workgroup_size: [64, 0, 1],
        interpolants: &[],
        bindings: &[],
        bytecode: &isa_bytes,
    });
    assert_eq!(
        decoder.decode(&zero_wg),
        Err(ShaderError::InvalidContainer {
            offset: 12,
            reason: ContainerErrorKind::InvalidMetadata,
        })
    );

    let impossible_hw = encode_xdat(&XdatSpec {
        stage: 6,
        hw_stage: 5,
        wave_size: 32,
        user_sgpr_count: 0,
        input_vgpr_count: 0,
        workgroup_size: [1, 1, 1],
        interpolants: &[],
        bindings: &[],
        bytecode: &isa_bytes,
    });
    assert_eq!(
        decoder.decode(&impossible_hw),
        Err(ShaderError::InvalidContainer {
            offset: 7,
            reason: ContainerErrorKind::InvalidMetadata,
        })
    );

    let xdat_conflict_bind = encode_xdat(&XdatSpec {
        stage: 7,
        hw_stage: 5,
        wave_size: 32,
        user_sgpr_count: 0,
        input_vgpr_count: 0,
        workgroup_size: [1, 1, 1],
        interpolants: &[],
        bindings: &[(1, 3, 1, 4)],
        bytecode: &isa_bytes,
    });
    let rts0 = encode_sample_rts0_v11();
    let bind_conflict = encode_dxbc(&[(b"XDAT", &xdat_conflict_bind), (b"RTS0", &rts0)]);
    assert!(matches!(
        decoder.decode(&bind_conflict),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::InvalidMetadata,
            ..
        })
    ));

    let xdat_meta_only = encode_xdat(&XdatSpec {
        stage: 7,
        hw_stage: 5,
        wave_size: 32,
        user_sgpr_count: 0,
        input_vgpr_count: 0,
        workgroup_size: [1, 1, 1],
        interpolants: &[],
        bindings: &[],
        bytecode: &[],
    });
    let xdat_plus_g10b = encode_dxbc(&[(b"XDAT", &xdat_meta_only), (b"G10B", &isa_bytes)]);
    let Ok(parsed_split) = decoder.decode(&xdat_plus_g10b) else {
        panic!("XDAT metadata with separate G10B ISA chunk must decode");
    };
    assert_eq!(parsed_split.bytecode, isa_bytes);
}
