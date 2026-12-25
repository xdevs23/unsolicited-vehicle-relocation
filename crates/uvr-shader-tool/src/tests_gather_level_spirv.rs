// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    DecodedContainer, IrModule, IsaLifterSlot, OptimizationProfile,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, RegisterContract,
    ShaderStage, SpirvEmitterSlot, UserSgprContent, UserSgprLayout, UserSgprSlot, WaveSize,
    optimize_module,
};

use crate::tests_spirv_support::{
    SMEM_SOFFSET_NULL, SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, SPIRV_OP_IMAGE_GATHER,
    SPIRV_OP_IMAGE_QUERY_LEVELS, SPIRV_OP_IMAGE_QUERY_SIZE, SPIRV_OP_IMAGE_QUERY_SIZE_LOD,
    SPIRV_OP_IMAGE_SAMPLE_EXPLICIT_LOD, count_spirv_opcode, decorated_descriptor_sets,
    mubuf_store_dword, smem_soff, sop1, sopp, targets_with_and_without_16bit,
    validate_spirv_vulkan13, words_to_bytes,
};

const LOAD_DWORDS_4: u8 = 0x02;
const LOAD_DWORDS_8: u8 = 0x03;
const IMAGE_STORE: u32 = 0x08;
const GATHER4_L: u32 = 0x44;
const GATHER4_LZ: u32 = 0x47;
const GATHER4_L_O: u32 = 0x54;
const GATHER4_LZ_O: u32 = 0x57;
const DIM_2D: u32 = 1;
const DIM_2D_ARRAY: u32 = 5;
const RESOURCE_BASE: u8 = 4;
const SAMPLER_BASE: u8 = 5;
const TEXTURE: u8 = 8;
const SAMPLER: u8 = 20;
const RESOURCE_TABLE: u8 = 28;
const SAMPLER_TABLE: u8 = 30;
const DATA: u8 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DescriptorSource {
    FixedBinding,
    DescriptorTable,
    Heap,
}

fn gather_shader(op: u32, dim: u32, source: DescriptorSource, also_store: bool) -> Vec<u32> {
    let mut words = Vec::new();
    if source != DescriptorSource::FixedBinding {
        for (table, base) in [
            (RESOURCE_TABLE, RESOURCE_BASE),
            (SAMPLER_TABLE, SAMPLER_BASE),
        ] {
            words.push(sop1(SOP1_OP_MOV_B32, table, base));
            words.push(sop1(SOP1_OP_MOV_B32, table + 1, 0x80));
        }
        words.extend(smem_soff(
            LOAD_DWORDS_8,
            TEXTURE,
            RESOURCE_TABLE,
            SMEM_SOFFSET_NULL,
            0x40,
        ));
        words.extend(smem_soff(
            LOAD_DWORDS_4,
            SAMPLER,
            SAMPLER_TABLE,
            SMEM_SOFFSET_NULL,
            0x10,
        ));
    }
    words.extend([
        (0x3C << 26) | (op << 18) | (1 << 8) | (dim << 3),
        (u32::from(SAMPLER / 4) << 21) | (u32::from(TEXTURE / 4) << 16) | (u32::from(DATA) << 8),
    ]);
    if also_store {
        words.extend([
            (0x3C << 26) | (IMAGE_STORE << 18) | (0xF << 8) | (dim << 3),
            (u32::from(TEXTURE / 4) << 16) | (u32::from(DATA) << 8),
        ]);
    }
    for (offset, vgpr) in (0u16..).step_by(4).zip(DATA..DATA + 4) {
        words.extend(mubuf_store_dword(vgpr, offset));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn user_sgprs(source: DescriptorSource) -> UserSgprLayout {
    let contents = match source {
        DescriptorSource::FixedBinding => return UserSgprLayout::default(),
        DescriptorSource::DescriptorTable => {
            [0, 1].map(|parameter| UserSgprContent::DescriptorTable {
                parameter,
                max_dword_offset: 32,
            })
        }
        DescriptorSource::Heap => [
            UserSgprContent::ResourceHeapBase,
            UserSgprContent::SamplerHeapBase,
        ],
    };
    UserSgprLayout {
        slots: [RESOURCE_BASE, SAMPLER_BASE]
            .into_iter()
            .zip(contents)
            .map(|(first_sgpr, content)| UserSgprSlot {
                first_sgpr,
                content,
            })
            .collect(),
        spilled_slots: Vec::new(),
    }
}

fn lift_gather(
    op: u32,
    dim: u32,
    source: DescriptorSource,
    wave_size: WaveSize,
    also_store: bool,
) -> IrModule {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(&gather_shader(op, dim, source, also_store)),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 8,
            wave_size,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: user_sgprs(source),
        content_digest: [0x44; 32],
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("gather {op:#x} dim {dim} from {source:?} must lift, got {err}"),
    }
}

fn emit_validated(module: &IrModule) -> Vec<Vec<u32>> {
    let store = uvr_shader_registry::build_store();
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let optimized = match optimize_module(module, OptimizationProfile::Tier2HotThroughput) {
        Ok(module) => module,
        Err(err) => panic!("gather must optimize, got {err}"),
    };
    let mut binaries = Vec::new();
    for target in targets_with_and_without_16bit() {
        for module in [module, &optimized] {
            match emitter.emit(module, &target) {
                Ok(spv) => {
                    validate_spirv_vulkan13(&spv.words);
                    binaries.push(spv.words);
                }
                Err(err) => panic!("gather must emit, got {err}"),
            }
        }
    }
    binaries
}

#[test]
fn gather_level_samples_the_queried_mip_without_changing_descriptors() {
    for source in [
        DescriptorSource::FixedBinding,
        DescriptorSource::DescriptorTable,
        DescriptorSource::Heap,
    ] {
        for (level_op, plain_op) in [(GATHER4_L, GATHER4_LZ), (GATHER4_L_O, GATHER4_LZ_O)] {
            for dim in [DIM_2D, DIM_2D_ARRAY] {
                for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
                    let leveled = lift_gather(level_op, dim, source, wave_size, false);
                    let plain = lift_gather(plain_op, dim, source, wave_size, false);
                    assert_eq!(leveled.bindings, plain.bindings);
                    for (leveled, plain) in
                        emit_validated(&leveled).iter().zip(emit_validated(&plain))
                    {
                        let gathers = count_spirv_opcode(&plain, SPIRV_OP_IMAGE_GATHER);
                        assert!(gathers > 0);
                        let count = |opcode| count_spirv_opcode(leveled, opcode);
                        assert_eq!(count(SPIRV_OP_IMAGE_GATHER), 0);
                        assert_eq!(count(SPIRV_OP_IMAGE_SAMPLE_EXPLICIT_LOD), 4 * gathers);
                        assert!(count(SPIRV_OP_IMAGE_QUERY_LEVELS) > 0);
                        assert!(count(SPIRV_OP_IMAGE_QUERY_SIZE_LOD) > 0);
                        assert_eq!(count(SPIRV_OP_IMAGE_QUERY_SIZE), 0);
                        let sets = decorated_descriptor_sets(leveled);
                        assert_eq!(sets, decorated_descriptor_sets(&plain));
                        assert_eq!(
                            sets.contains(&RESOURCE_HEAP_SAMPLED_IMAGE_SET),
                            source == DescriptorSource::Heap
                        );
                        assert!(!sets.contains(&RESOURCE_HEAP_STORAGE_IMAGE_SET));
                    }
                }
            }
        }
    }
}

#[test]
fn gather_level_and_store_on_same_texture_query_sampled_mips_in_all_modes() {
    for source in [
        DescriptorSource::FixedBinding,
        DescriptorSource::DescriptorTable,
        DescriptorSource::Heap,
    ] {
        for dim in [DIM_2D, DIM_2D_ARRAY] {
            for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
                let module = lift_gather(GATHER4_L, dim, source, wave_size, true);
                for spv in emit_validated(&module) {
                    let count = |opcode| count_spirv_opcode(&spv, opcode);
                    assert_eq!(count(SPIRV_OP_IMAGE_GATHER), 0);
                    assert!(count(SPIRV_OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 4);
                    assert!(count(SPIRV_OP_IMAGE_QUERY_LEVELS) > 0);
                    assert!(count(SPIRV_OP_IMAGE_QUERY_SIZE_LOD) > 0);
                    assert_eq!(count(SPIRV_OP_IMAGE_QUERY_SIZE), 0);
                    let sets = decorated_descriptor_sets(&spv);
                    assert_eq!(
                        sets.contains(&RESOURCE_HEAP_SAMPLED_IMAGE_SET),
                        source == DescriptorSource::Heap
                    );
                    assert_eq!(
                        sets.contains(&RESOURCE_HEAP_STORAGE_IMAGE_SET),
                        source == DescriptorSource::Heap
                    );
                }
            }
        }
    }
}
