// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_shader_core::{
    BuiltInKind, DecodedContainer, IrModule, IrOp, IsaLifterSlot, LoweringFeatureFlags,
    LoweringTarget, MeshContract, MeshOutputTopology, RegisterContract, ShaderStage,
    SpirvEmitterSlot, SubgroupOp, UserSgprLayout, WaveSize,
};

use crate::tests_spirv_support::{
    SOP1_OP_MOV_B64, SOPP_OP_ENDPGM, VOPC_OP_CMP_EQ_U32, sop1, sopp, validate_spirv, vop1_mov_lit,
    vopc, words_to_bytes,
};

const VOP2_LSHLREV_B32_OP: u8 = 0x1A;
const VOP2_XOR_B32_OP: u8 = 0x1D;
const VOP3_MBCNT_LO_U32_B32: u16 = 0x365;
const VOP3_MBCNT_HI_U32_B32: u16 = 0x366;
const DS_OP_WRITE_B32: u8 = 0x0D;
const DS_OP_BPERMUTE_B32: u8 = 0xB3;
const SRC_VCC_LO: u16 = 106;
const SRC_INLINE_0: u16 = 128;
const SRC_INLINE_NEG1: u16 = 193;

const SPIRV_OP_CONSTANT: u32 = 43;
const SPIRV_OP_LOAD: u32 = 61;
const SPIRV_OP_DECORATE: u32 = 71;
const SPIRV_OP_BITWISE_AND: u32 = 199;
const SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
const SPIRV_DECORATION_BUILTIN: u32 = 11;
const SPIRV_BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const SPIRV_BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (u32::from(op) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn vop3(op: u16, vdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    [
        (0x35u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst),
        (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF),
    ]
}

fn ds_op(op: u8, vdst: u8, data0: u8, addr: u8) -> [u32; 2] {
    let w0 = (0x36u32 << 26) | (u32::from(op) << 18);
    let w1 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    [w0, w1]
}

fn wave32_max_target() -> LoweringTarget {
    LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(16),
        subgroup_max_size: Some(32),
        max_compute_workgroup_subgroups: None,
        max_compute_shared_memory_bytes: 65536,
        max_uniform_buffer_bytes: 65536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features: LoweringFeatureFlags::all(),
    }
}

fn wave64_mesh_container(words: &[u32]) -> DecodedContainer {
    DecodedContainer {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 6,
            wave_size: WaveSize::Wave64,
            workgroup_size: [128, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: Some(MeshContract {
                threads: 128,
                max_vertices: 64,
                max_primitives: 32,
                topology: MeshOutputTopology::Triangles,
                lds_bytes: 256,
                mesh_stride: 64,
                outputs: Vec::new(),
            }),
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x55u8; 32],
    }
}

fn lift_and_emit_mesh(words: &[u32]) -> (IrModule, Vec<u32>) {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must register");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("spirv emitter must register");
    };
    let container = wave64_mesh_container(words);
    let Ok(module) = lifter.lift(&container, None) else {
        panic!("wave64 mesh shader must lift cleanly");
    };
    let Ok(spv) = emitter.emit(&module, &wave32_max_target()) else {
        panic!("wave64 mesh shader must emit on wave32 target");
    };
    validate_spirv(&spv.words);
    (module, spv.words)
}

struct SpirvInspect {
    builtins: BTreeMap<u32, u32>,
    const_u32: BTreeMap<u32, u32>,
    loads: BTreeMap<u32, u32>,
    bitwise_ands: Vec<(u32, u32)>,
    shuffle_count: usize,
}

fn inspect_spirv(words: &[u32]) -> SpirvInspect {
    assert!(words.len() >= 5);
    let mut builtins = BTreeMap::new();
    let mut const_u32 = BTreeMap::new();
    let mut loads = BTreeMap::new();
    let mut bitwise_ands = Vec::new();
    let mut shuffle_count = 0;

    let mut idx = 5;
    while idx < words.len() {
        let word = words[idx];
        let opcode = word & 0xFFFF;
        let Ok(len) = usize::try_from(word >> 16) else {
            panic!("instruction length must fit in usize");
        };
        assert!(len >= 1 && idx + len <= words.len());
        match opcode {
            SPIRV_OP_DECORATE if len >= 4 && words[idx + 2] == SPIRV_DECORATION_BUILTIN => {
                builtins.extend([(words[idx + 3], words[idx + 1])]);
            }
            SPIRV_OP_CONSTANT if len == 4 => {
                const_u32.extend([(words[idx + 2], words[idx + 3])]);
            }
            SPIRV_OP_LOAD if len >= 4 => {
                loads.extend([(words[idx + 2], words[idx + 3])]);
            }
            SPIRV_OP_BITWISE_AND if len >= 5 => {
                bitwise_ands.push((words[idx + 3], words[idx + 4]));
            }
            SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE => {
                shuffle_count += 1;
            }
            _ => {}
        }
        idx += len;
    }

    SpirvInspect {
        builtins,
        const_u32,
        loads,
        bitwise_ands,
        shuffle_count,
    }
}

impl SpirvInspect {
    fn has_local_index_and_63(&self) -> bool {
        let Some(&local_var) = self.builtins.get(&SPIRV_BUILTIN_LOCAL_INVOCATION_INDEX) else {
            return false;
        };
        self.bitwise_ands.iter().any(|&(lhs, rhs)| {
            (self.loads.get(&lhs) == Some(&local_var) && self.const_u32.get(&rhs) == Some(&63))
                || (self.loads.get(&rhs) == Some(&local_var)
                    && self.const_u32.get(&lhs) == Some(&63))
        })
    }
}

#[test]
fn wave64_mesh_full_mask_mbcnt_lowers_to_local_index_and_63() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop3(
        VOP3_MBCNT_LO_U32_B32,
        0,
        SRC_INLINE_NEG1,
        SRC_INLINE_0,
    ));
    words.extend_from_slice(&vop3(VOP3_MBCNT_HI_U32_B32, 0, SRC_INLINE_NEG1, 256));
    words.extend_from_slice(&ds_op(DS_OP_WRITE_B32, 0, 0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let (module, spv_words) = lift_and_emit_mesh(&words);
    assert_eq!(module.wave_size, WaveSize::Wave64);
    assert!(module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| i.op == IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId))
    }));

    let spv = inspect_spirv(&spv_words);
    assert!(spv.has_local_index_and_63());
    assert!(
        !spv.builtins
            .contains_key(&SPIRV_BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
    );
}

#[test]
fn wave64_mesh_ballot_mask_mbcnt_uses_hardware_subgroup_lane_id() {
    let mut words = Vec::new();
    words.push(vopc(VOPC_OP_CMP_EQ_U32, SRC_INLINE_0, 0));
    words.extend_from_slice(&vop3(VOP3_MBCNT_LO_U32_B32, 1, SRC_VCC_LO, SRC_INLINE_0));
    words.extend_from_slice(&ds_op(DS_OP_WRITE_B32, 0, 1, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let (module, spv_words) = lift_and_emit_mesh(&words);
    assert_eq!(module.wave_size, WaveSize::Wave64);
    assert!(module.blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            matches!(
                i.op,
                IrOp::Subgroup {
                    op: SubgroupOp::LaneId,
                    ..
                }
            )
        })
    }));
    assert!(!module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| i.op == IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId))
    }));

    let spv = inspect_spirv(&spv_words);
    assert!(
        spv.builtins
            .contains_key(&SPIRV_BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
    );
    assert!(!spv.has_local_index_and_63());
}

#[test]
fn wave64_mesh_mbcnt_ds_bpermute_lifts_to_intra_half_shuffle_and_emits_on_wave32() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop3(
        VOP3_MBCNT_LO_U32_B32,
        0,
        SRC_INLINE_NEG1,
        SRC_INLINE_0,
    ));
    words.extend_from_slice(&vop3(VOP3_MBCNT_HI_U32_B32, 0, SRC_INLINE_NEG1, 256));
    words.extend_from_slice(&vop1_mov_lit(1, 0x1234_5678));
    words.push(vop2(VOP2_XOR_B32_OP, 2, 0, SRC_INLINE_0 + 1));
    words.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    words.extend_from_slice(&ds_op(DS_OP_BPERMUTE_B32, 3, 1, 2));
    words.extend_from_slice(&ds_op(DS_OP_WRITE_B32, 0, 3, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let (module, spv_words) = lift_and_emit_mesh(&words);
    assert_eq!(module.wave_size, WaveSize::Wave64);
    assert!(module.blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            matches!(
                i.op,
                IrOp::Subgroup {
                    op: SubgroupOp::IntraHalfShuffle,
                    ..
                }
            )
        })
    }));
    assert!(!module.blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            matches!(
                i.op,
                IrOp::Subgroup {
                    op: SubgroupOp::Shuffle,
                    ..
                }
            )
        })
    }));

    let spv = inspect_spirv(&spv_words);
    assert!(spv.shuffle_count >= 1);
}

#[test]
fn wave64_mesh_exec_predicated_mbcnt_lowers_to_local_index_and_63() {
    let mut words = Vec::new();
    words.push(sop1(SOP1_OP_MOV_B64, 126, 193));
    words.extend_from_slice(&vop3(
        VOP3_MBCNT_LO_U32_B32,
        0,
        SRC_INLINE_NEG1,
        SRC_INLINE_0,
    ));
    words.extend_from_slice(&vop3(VOP3_MBCNT_HI_U32_B32, 0, SRC_INLINE_NEG1, 256));
    words.extend_from_slice(&ds_op(DS_OP_WRITE_B32, 0, 0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let (module, spv_words) = lift_and_emit_mesh(&words);
    assert_eq!(module.wave_size, WaveSize::Wave64);
    assert!(module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| i.op == IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId))
    }));

    let spv = inspect_spirv(&spv_words);
    assert!(spv.has_local_index_and_63());
}
