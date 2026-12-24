// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    DecodedContainer, IsaLifterSlot, LoweringFeatureFlags, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, RegisterContract,
    ShaderStage, SpirvEmitterSlot, UserSgprContent, UserSgprLayout, UserSgprSlot, WaveSize,
};

use crate::tests_spirv_support::{
    SMEM_SOFFSET_NULL, SOP1_OP_MOV_B32, SOP2_OP_LSHL_B32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0,
    SOPP_OP_ENDPGM, SPIRV_OP_ARRAY_LENGTH, SPIRV_OP_IMAGE_QUERY_SIZE,
    SPIRV_OP_IMAGE_QUERY_SIZE_LOD, count_spirv_opcode, decorated_descriptor_sets, default_target,
    mubuf_store_dword, smem_soff, sop1, sop2, sopp, target_with_features, v_mov_b32_sgpr,
    v_readfirstlane_b32, validate_spirv, words_to_bytes,
};

const LOAD_DWORDS_4: u8 = 0x02;
const LOAD_DWORDS_8: u8 = 0x03;
const BUFFER_LOAD_DWORD: u8 = 0x08;
const DESCRIPTOR: u8 = 8;
const NEXT_DESCRIPTOR: u8 = 16;
const BASE: u8 = 4;
const TABLE: u8 = 28;
const IMAGE_LOAD: u32 = 0x00;
const IMAGE_STORE: u32 = 0x08;

fn image_access(op: u32, dim: u32, descriptor: u8) -> [u32; 2] {
    [
        (0x3C << 26) | (op << 18) | (0xF << 8) | (dim << 3),
        (u32::from(descriptor / 4) << 16) | (8 << 8),
    ]
}

fn size_shader(access: Option<(u32, u32)>) -> Vec<u32> {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, TABLE, BASE),
        sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80),
    ];
    words.extend(smem_soff(
        LOAD_DWORDS_8,
        DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x40,
    ));
    for word in 1..=5 {
        words.push(v_mov_b32_sgpr(20, DESCRIPTOR + word));
        words.extend(mubuf_store_dword(20, u16::from(word) * 4));
    }
    if let Some((op, dim)) = access {
        words.extend(image_access(op, dim, DESCRIPTOR));
        if op == IMAGE_LOAD {
            words.extend(mubuf_store_dword(8, 24));
        }
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn container(content: UserSgprContent, words: &[u32]) -> DecodedContainer {
    DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [32, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout {
            slots: vec![UserSgprSlot {
                first_sgpr: BASE,
                content,
            }],
            spilled_slots: Vec::new(),
        },
        content_digest: [0x25; 32],
    }
}

fn targets_with_and_without_16bit() -> [uvr_shader_core::LoweringTarget; 2] {
    [
        default_target(),
        target_with_features(
            LoweringFeatureFlags::all()
                - (LoweringFeatureFlags::INT16 | LoweringFeatureFlags::FLOAT16),
        ),
    ]
}

#[test]
fn descriptor_size_reads_emit_valid_spirv_for_sampled_and_storage_images() {
    let store = uvr_shader_registry::build_store();
    let (Ok(lifter), Ok(emitter)) = (
        store.one::<IsaLifterSlot>(),
        store.one::<SpirvEmitterSlot>(),
    ) else {
        panic!("shader stages must be registered");
    };
    let targets = targets_with_and_without_16bit();
    let accesses = (0..8)
        .flat_map(|dim| [IMAGE_LOAD, IMAGE_STORE].map(|op| Some((op, dim))))
        .chain([None]);
    for access in accesses {
        for content in [
            UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 32,
            },
            UserSgprContent::ResourceHeapBase,
        ] {
            let words = size_shader(access);
            let module = match lifter.lift(&container(content, &words), None) {
                Ok(module) => module,
                Err(err) => panic!("{access:?} from {content:?} must lift, got {err}"),
            };
            for target in &targets {
                let spv = match emitter.emit(&module, target) {
                    Ok(spv) => spv,
                    Err(err) => panic!("{access:?} from {content:?} must emit, got {err}"),
                };
                let sets = decorated_descriptor_sets(&spv.words);
                let is_storage = matches!(access, Some((IMAGE_STORE, _)));
                let is_msaa = matches!(access, Some((_, 6 | 7)));
                if is_storage {
                    assert!(
                        count_spirv_opcode(&spv.words, SPIRV_OP_IMAGE_QUERY_SIZE) >= 1,
                        "{access:?} {content:?} must emit OpImageQuerySize"
                    );
                    assert_eq!(
                        count_spirv_opcode(&spv.words, SPIRV_OP_IMAGE_QUERY_SIZE_LOD),
                        0,
                        "{access:?} {content:?} must not emit OpImageQuerySizeLod"
                    );
                    if matches!(content, UserSgprContent::ResourceHeapBase) {
                        assert!(sets.contains(&RESOURCE_HEAP_STORAGE_IMAGE_SET));
                        assert!(!sets.contains(&RESOURCE_HEAP_SAMPLED_IMAGE_SET));
                    }
                } else {
                    let expected_op = if is_msaa {
                        SPIRV_OP_IMAGE_QUERY_SIZE
                    } else {
                        SPIRV_OP_IMAGE_QUERY_SIZE_LOD
                    };
                    assert!(
                        count_spirv_opcode(&spv.words, expected_op) >= 1,
                        "{access:?} {content:?} must emit opcode {expected_op}"
                    );
                    if matches!(content, UserSgprContent::ResourceHeapBase) {
                        assert!(sets.contains(&RESOURCE_HEAP_SAMPLED_IMAGE_SET));
                        assert!(!sets.contains(&RESOURCE_HEAP_STORAGE_IMAGE_SET));
                    }
                }
                validate_spirv(&spv.words);
            }
        }
    }
}

#[test]
fn branched_and_refetched_heap_uav_queries_route_to_storage_image_set() {
    let store = uvr_shader_registry::build_store();
    let (Ok(lifter), Ok(emitter)) = (
        store.one::<IsaLifterSlot>(),
        store.one::<SpirvEmitterSlot>(),
    ) else {
        panic!("shader stages must be registered");
    };
    let mut branched = vec![
        sop1(SOP1_OP_MOV_B32, TABLE, BASE),
        sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
    ];
    branched.extend(smem_soff(
        LOAD_DWORDS_8,
        DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x60,
    ));
    branched.push(sopp(SOPP_OP_BRANCH, 2));
    branched.extend(smem_soff(
        LOAD_DWORDS_8,
        DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x80,
    ));
    branched.extend(image_access(IMAGE_STORE, 1, DESCRIPTOR));
    branched.push(v_mov_b32_sgpr(20, DESCRIPTOR + 2));
    branched.extend(mubuf_store_dword(20, 4));
    branched.push(sopp(SOPP_OP_ENDPGM, 0));

    let mut refetched = vec![
        sop1(SOP1_OP_MOV_B32, TABLE, BASE),
        sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80),
        v_readfirstlane_b32(41, 1),
        sop2(SOP2_OP_LSHL_B32, 41, 41, 0x80 + 5),
    ];
    refetched.extend(smem_soff(LOAD_DWORDS_8, DESCRIPTOR, TABLE, 41, 0));
    refetched.push(v_mov_b32_sgpr(20, DESCRIPTOR + 2));
    refetched.extend(mubuf_store_dword(20, 4));
    refetched.push(v_readfirstlane_b32(42, 1));
    refetched.push(sop2(SOP2_OP_LSHL_B32, 42, 42, 0x80 + 5));
    refetched.extend(smem_soff(LOAD_DWORDS_8, NEXT_DESCRIPTOR, TABLE, 42, 0));
    refetched.extend(image_access(IMAGE_STORE, 1, NEXT_DESCRIPTOR));
    refetched.push(sopp(SOPP_OP_ENDPGM, 0));

    for (name, words) in [
        ("branched heap uav", branched),
        ("refetched heap uav", refetched),
    ] {
        let module = match lifter.lift(&container(UserSgprContent::ResourceHeapBase, &words), None)
        {
            Ok(module) => module,
            Err(err) => panic!("{name} must lift, got {err}"),
        };
        for target in targets_with_and_without_16bit() {
            let spv = match emitter.emit(&module, &target) {
                Ok(spv) => spv,
                Err(err) => panic!("{name} must emit, got {err}"),
            };
            let sets = decorated_descriptor_sets(&spv.words);
            assert!(
                count_spirv_opcode(&spv.words, SPIRV_OP_IMAGE_QUERY_SIZE) >= 1,
                "{name} must emit OpImageQuerySize"
            );
            assert_eq!(
                count_spirv_opcode(&spv.words, SPIRV_OP_IMAGE_QUERY_SIZE_LOD),
                0,
                "{name} must not emit OpImageQuerySizeLod"
            );
            assert!(
                sets.contains(&RESOURCE_HEAP_STORAGE_IMAGE_SET),
                "{name} must bind Set 8 storage image heap"
            );
            assert!(
                !sets.contains(&RESOURCE_HEAP_SAMPLED_IMAGE_SET),
                "{name} must not bind Set 7 sampled image heap"
            );
            validate_spirv(&spv.words);
        }
    }
}

#[test]
fn buffer_descriptor_num_records_emits_array_length_without_image_bindings() {
    let store = uvr_shader_registry::build_store();
    let (Ok(lifter), Ok(emitter)) = (
        store.one::<IsaLifterSlot>(),
        store.one::<SpirvEmitterSlot>(),
    ) else {
        panic!("shader stages must be registered");
    };
    for (name, load_op, content) in [
        (
            "table 4-dword V#",
            LOAD_DWORDS_4,
            UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 32,
            },
        ),
        (
            "heap 4-dword V#",
            LOAD_DWORDS_4,
            UserSgprContent::ResourceHeapBase,
        ),
        (
            "heap 8-dword V#",
            LOAD_DWORDS_8,
            UserSgprContent::ResourceHeapBase,
        ),
    ] {
        let mut words = vec![
            sop1(SOP1_OP_MOV_B32, TABLE, BASE),
            sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80),
        ];
        words.extend(smem_soff(
            load_op,
            DESCRIPTOR,
            TABLE,
            SMEM_SOFFSET_NULL,
            0x40,
        ));
        if load_op == LOAD_DWORDS_8 {
            words.extend(smem_soff(
                BUFFER_LOAD_DWORD,
                44,
                DESCRIPTOR,
                SMEM_SOFFSET_NULL,
                0,
            ));
            words.push(v_mov_b32_sgpr(21, 44));
            words.extend(mubuf_store_dword(21, 8));
        }
        words.push(v_mov_b32_sgpr(20, DESCRIPTOR + 2));
        words.extend(mubuf_store_dword(20, 4));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = match lifter.lift(&container(content, &words), None) {
            Ok(module) => module,
            Err(err) => panic!("{name} must lift, got {err}"),
        };
        for target in targets_with_and_without_16bit() {
            let spv = match emitter.emit(&module, &target) {
                Ok(spv) => spv,
                Err(err) => panic!("{name} must emit, got {err}"),
            };
            let sets = decorated_descriptor_sets(&spv.words);
            assert!(
                count_spirv_opcode(&spv.words, SPIRV_OP_ARRAY_LENGTH) >= 1,
                "{name} must emit OpArrayLength"
            );
            assert_eq!(count_spirv_opcode(&spv.words, SPIRV_OP_IMAGE_QUERY_SIZE), 0);
            assert_eq!(
                count_spirv_opcode(&spv.words, SPIRV_OP_IMAGE_QUERY_SIZE_LOD),
                0
            );
            assert!(!sets.contains(&RESOURCE_HEAP_SAMPLED_IMAGE_SET));
            assert!(!sets.contains(&RESOURCE_HEAP_STORAGE_IMAGE_SET));
            if matches!(content, UserSgprContent::ResourceHeapBase) {
                assert!(sets.contains(&RESOURCE_HEAP_STORAGE_BUFFER_SET));
            }
            validate_spirv(&spv.words);
        }
    }
}
