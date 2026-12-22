// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BindingCount, BuiltInKind, DecodedContainer, IrOp, IsaLifterSlot, MeshContract,
    MeshOutputParam, MeshOutputTopology, RegisterContract, ResourceBinding, ResourceKind,
    RootArgumentKind, RootArgumentLayout, ShaderStage, UserSgprContent, UserSgprLayout,
    UserSgprSlot, WaveSize,
};

use crate::decoder::decode_program;
use crate::opcodes::{
    SOP1_OP_SETPC_B64, SOPP_OP_ENDPGM, VOP_NOP, VOP3_MBCNT_HI_U32_B32, VOP3_MBCNT_LO_U32_B32,
};
use crate::register;

fn encode_sopp(op: u8, simm16: i16) -> u32 {
    (0x17F << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn encode_sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17D << 23) | (u32::from(sdst) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

fn encode_sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    (0x2 << 30)
        | (u32::from(op) << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(src1) << 8)
        | u32::from(src0)
}

fn encode_sopc(op: u8, src0: u8, src1: u8) -> u32 {
    (0x17E << 23) | (u32::from(op) << 16) | (u32::from(src1) << 8) | u32::from(src0)
}

fn encode_smem(op: u8, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = 0xF400_0000 | (u32::from(op) << 18) | (u32::from(sdata) << 6) | u32::from(sbase >> 1);
    let w1 = (0x7F << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn encode_vop1(op: u8, vdst: u8, src0: u8) -> u32 {
    (0x3F << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0)
}

fn encode_vop2(op: u8, vdst: u8, src0: u8, vsrc1: u8) -> u32 {
    (u32::from(op) << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0)
}

fn encode_ds(op: u8, vdst: u8, data0: u8, addr: u8, offset0: u8) -> [u32; 2] {
    let w0 = (0x36 << 26) | (u32::from(op) << 18) | u32::from(offset0);
    let w1 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    [w0, w1]
}

fn encode_exp(target: u8, en: u8, vsrc: [u8; 4], done: bool) -> [u32; 2] {
    let w0 = (0x3E << 26)
        | (if done { 1 << 11 } else { 0 })
        | (u32::from(target) << 4)
        | u32::from(en & 0xF);
    let w1 = (u32::from(vsrc[3]) << 24)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[1]) << 8)
        | u32::from(vsrc[0]);
    [w0, w1]
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn lift_mesh(
    container: &DecodedContainer,
    root_layout: Option<&RootArgumentLayout>,
) -> uvr_shader_core::IrModule {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must register");
    };
    match lifter.lift(container, root_layout) {
        Ok(m) => m,
        Err(err) => panic!("mesh shader must lift cleanly, got {err}"),
    }
}

fn build_ngg_mesh_words() -> Vec<u32> {
    let mut words = vec![
        encode_sop2(0x20, 4, 3, 0x80 + 24),
        encode_sopc(0x06, 4, 0x80),
        encode_sopp(0x04, 3),
        encode_sop1(0x03, 0x7C, 0xFF),
        (1u32 << 12) | 3u32,
        encode_sopp(0x10, 9),
        encode_sop1(0x03, 10, 8),
        encode_sop1(0x03, 11, 0x80),
    ];
    words.extend_from_slice(&encode_smem(0x02, 12, 10, 0));
    words.extend_from_slice(&encode_smem(0x08, 16, 12, 0));
    words.push(encode_vop1(0x01, 1, 9));
    words.push(encode_vop2(0x25, 2, 16, 5));
    words.extend_from_slice(&encode_ds(0x0D, 0, 2, 0, 0));
    words.push(encode_sopp(0x0A, 0));
    words.extend_from_slice(&encode_ds(0x36, 3, 0, 0, 0));
    words.push(encode_vop1(0x01, 4, 0xFF));
    words.push(0x0020_0400);
    words.extend_from_slice(&encode_exp(12, 0xF, [1, 2, 3, 1], false));
    words.extend_from_slice(&encode_exp(32, 0xF, [1, 2, 3, 1], false));
    words.extend_from_slice(&encode_exp(33, 0xF, [3, 2, 1, 1], false));
    words.extend_from_slice(&encode_exp(20, 0x1, [4, 0, 0, 0], true));
    words.push(encode_sopp(0x01, 0));
    words
}

fn build_ngg_mesh_container(mesh: MeshContract, words: &[u32]) -> DecodedContainer {
    DecodedContainer {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        bytecode: words_to_bytes(words),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        register_contract: RegisterContract {
            user_sgpr_count: 10,
            input_vgpr_count: 6,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: Some(mesh),
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout {
            slots: vec![
                UserSgprSlot {
                    first_sgpr: 8,
                    content: UserSgprContent::DescriptorTable {
                        parameter: 0,
                        max_dword_offset: 0,
                    },
                },
                UserSgprSlot {
                    first_sgpr: 9,
                    content: UserSgprContent::RootConstants {
                        parameter: 1,
                        dword_offset: 0,
                        count_dwords: 1,
                    },
                },
            ],
            spilled_slots: Vec::new(),
        },
        content_digest: [0u8; 32],
    }
}

fn assert_ngg_mesh_ops(all_ops: &[&IrOp]) {
    assert!(
        !all_ops
            .iter()
            .any(|op| matches!(op, IrOp::LoadInput { .. })),
        "mesh shaders must never emit vertex/fragment LoadInput"
    );
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex)))
    );
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::LoadBuiltIn(BuiltInKind::WorkgroupId)))
    );
    assert!(all_ops.iter().any(|op| matches!(
        op,
        IrOp::Binary {
            op: BinaryOp::Mul,
            ..
        }
    )));
    assert!(all_ops.iter().any(|op| matches!(
        op,
        IrOp::LoadRootConstant {
            parameter: 1,
            dword: 0
        }
    )));
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::BufferLoad { .. }))
    );
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::SharedStore { .. }))
    );
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::SharedLoad { .. }))
    );
    assert!(all_ops.iter().any(|op| matches!(op, IrOp::Barrier { .. })));
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::SetMeshOutputs { .. }))
    );
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::StoreMeshPosition { .. }))
    );
    assert!(all_ops.iter().any(|op| matches!(
        op,
        IrOp::StoreMeshOutput {
            location: 0,
            per_primitive: false,
            ..
        }
    )));
    assert!(all_ops.iter().any(|op| matches!(
        op,
        IrOp::StoreMeshOutput {
            location: 1,
            per_primitive: true,
            ..
        }
    )));
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::StoreMeshPrimitive { .. }))
    );
}

#[test]
fn lifts_ngg_mesh_shader_with_wave_branch_sendmsg_lds_user_sgprs_and_exports() {
    let words = build_ngg_mesh_words();
    let mesh = MeshContract {
        threads: 64,
        max_vertices: 64,
        max_primitives: 32,
        topology: MeshOutputTopology::Triangles,
        lds_bytes: 256,
        mesh_stride: 64,
        outputs: vec![
            MeshOutputParam {
                param: 0,
                row: 0,
                per_primitive: false,
            },
            MeshOutputParam {
                param: 1,
                row: 1,
                per_primitive: true,
            },
        ],
    };
    let container = build_ngg_mesh_container(mesh.clone(), &words);
    let layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        },
        RootArgumentKind::RootConstants {
            num_32bit_values: 1,
        },
    ]);

    let module = lift_mesh(&container, Some(&layout));
    assert_eq!(module.stage, ShaderStage::Mesh);
    assert_eq!(module.mesh, Some(mesh));

    let all_ops: Vec<&IrOp> = module
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| &i.op))
        .collect();
    assert_ngg_mesh_ops(&all_ops);
}

#[test]
fn ignores_non_alloc_sendmsg_and_null_export_and_skips_mul_for_unit_mesh_stride() {
    let mut words = vec![encode_sopp(0x10, 2)];
    words.extend_from_slice(&encode_exp(9, 0x0, [0, 0, 0, 0], false));
    words.extend_from_slice(&encode_exp(12, 0xF, [5, 5, 5, 5], true));
    words.push(encode_sopp(0x01, 0));

    let container = DecodedContainer {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 6,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: Some(MeshContract {
                threads: 1,
                max_vertices: 1,
                max_primitives: 1,
                topology: MeshOutputTopology::Lines,
                lds_bytes: 0,
                mesh_stride: 1,
                outputs: Vec::new(),
            }),
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0u8; 32],
    };

    let module = lift_mesh(&container, None);
    let all_ops: Vec<&IrOp> = module
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| &i.op))
        .collect();
    assert!(
        !all_ops
            .iter()
            .any(|op| matches!(op, IrOp::SetMeshOutputs { .. }))
    );
    assert!(
        !all_ops.iter().any(|op| matches!(
            op,
            IrOp::Binary {
                op: BinaryOp::Mul,
                ..
            }
        )),
        "mesh_stride == 1 must use WorkgroupId.x directly without Mul"
    );
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::StoreMeshPosition { .. }))
    );
}

#[test]
fn vop3_nop_with_literal_src2_consumes_three_dwords() {
    let nop_w0 = (0x35u32 << 26) | (u32::from(VOP_NOP) << 16) | 0x5FBE;
    let nop_w1 = (0xFFu32 << 18) | (0x159u32 << 9) | 0x193;
    let words = [
        nop_w0,
        nop_w1,
        0xE250_4AF8,
        nop_w0,
        nop_w1,
        0xC224_6952,
        encode_sopp(0x00, 3),
        encode_sopp(SOPP_OP_ENDPGM, 0),
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = match decode_program(&bytes, WaveSize::Wave32) {
        Ok(program) => program,
        Err(err) => panic!("decode failed: {err}"),
    };
    let pcs: Vec<(usize, usize)> = decoded
        .instructions
        .iter()
        .map(|inst| (inst.pc, inst.byte_len))
        .collect();
    assert_eq!(pcs, vec![(0, 12), (12, 12), (24, 4), (28, 4)]);
}

#[test]
fn vop3p_with_literal_unused_src2_consumes_three_dwords() {
    let w0 = (0x33u32 << 26) | (0x0Fu32 << 16) | 1;
    let w1 = (0xFFu32 << 18) | (0x101u32 << 9) | 0x100;
    let words = [w0, w1, 0xFFFF_FFFF, encode_sopp(SOPP_OP_ENDPGM, 0)];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = match decode_program(&bytes, WaveSize::Wave32) {
        Ok(program) => program,
        Err(err) => panic!("decode failed: {err}"),
    };
    let pcs: Vec<(usize, usize)> = decoded
        .instructions
        .iter()
        .map(|inst| (inst.pc, inst.byte_len))
        .collect();
    assert_eq!(pcs, vec![(0, 12), (12, 4)]);
}

#[test]
fn unresolved_setpc_stops_decode_before_trailing_data() {
    let words = [
        encode_sop1(SOP1_OP_SETPC_B64, 0, 0),
        0xFFFF_FFFF,
        0xDEAD_BEEF,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = match decode_program(&bytes, WaveSize::Wave32) {
        Ok(program) => program,
        Err(err) => panic!("decode failed: {err}"),
    };
    assert_eq!(decoded.instructions.len(), 1);
    assert_eq!(decoded.instructions[0].pc, 0);
}

#[test]
fn mesh_mbcnt_lifts_using_subgroup_local_invocation_id_builtin() {
    let vop3 = |op: u16, vdst: u8, src0: u16, src1: u16| -> [u32; 2] {
        [
            (0x35u32 << 26) | (u32::from(op) << 16) | u32::from(vdst),
            (u32::from(src1) << 9) | u32::from(src0),
        ]
    };
    let mut words = Vec::new();
    words.extend_from_slice(&vop3(VOP3_MBCNT_LO_U32_B32, 0, 193, 128));
    words.extend_from_slice(&vop3(VOP3_MBCNT_HI_U32_B32, 0, 193, 256));
    words.extend_from_slice(&encode_ds(0x0D, 0, 0, 0, 0));
    words.push(encode_sopp(SOPP_OP_ENDPGM, 0));

    let mesh = MeshContract {
        threads: 128,
        max_vertices: 64,
        max_primitives: 32,
        topology: MeshOutputTopology::Triangles,
        lds_bytes: 256,
        mesh_stride: 64,
        outputs: Vec::new(),
    };
    let container = build_ngg_mesh_container(mesh, &words);
    let module = lift_mesh(&container, None);
    assert_eq!(module.wave_size, WaveSize::Wave64);
    assert!(module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| i.op == IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId))
    }));
}
