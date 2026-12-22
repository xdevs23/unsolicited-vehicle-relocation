// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BuiltInKind, DecodedContainer, InterpolationMode, IrInst, IrOp, IrType,
    IsaLifterSlot, MeshContract, MeshOutputParam, MeshOutputTopology, PsConservativeZ,
    PsInterpolantDesc, PsStageContract, RegisterContract, ScalarType, ShaderStage, UserSgprLayout,
    ValueId, VsInputAttr, VsOutputAttr, VsStageContract, WaveSize,
};

use crate::decoder::{Gfx10InstKind, decode_program};
use crate::opcodes::{SOPP_OP_ENDPGM, VOP3_INTERP_P2_F16};
use crate::register;

fn def_map(ops: &[IrInst]) -> HashMap<ValueId, &IrOp> {
    ops.iter()
        .filter_map(|inst| inst.result.map(|id| (id, &inst.op)))
        .collect()
}

fn unwrap_bitcast<'a>(defs: &'a HashMap<ValueId, &'a IrOp>, mut id: ValueId) -> &'a IrOp {
    loop {
        match defs.get(&id) {
            Some(IrOp::Bitcast { value }) => id = *value,
            Some(op) => return op,
            None => panic!("missing definition for {id:?}"),
        }
    }
}

fn construct_elements<'a>(defs: &'a HashMap<ValueId, &'a IrOp>, id: ValueId) -> &'a [ValueId] {
    match unwrap_bitcast(defs, id) {
        IrOp::Construct { elements } => elements.as_slice(),
        other => panic!("expected Construct, got {other:?}"),
    }
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn vintrp(op: u8, vdst: u8, attr: u8, chan: u8, vsrc: u8) -> u32 {
    (0x32u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(chan & 0x3) << 8)
        | u32::from(vsrc)
}

fn vintrp_p2_f16(vdst: u8, attr: u8, chan: u8, high: bool, vsrc: u8) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(VOP3_INTERP_P2_F16 & 0x3FF) << 16) | u32::from(vdst);
    let s0 = u32::from(attr & 0x3F) | (u32::from(chan & 0x3) << 6) | (u32::from(high) << 8);
    let s1 = 256u32 + u32::from(vsrc);
    let w1 = (s1 << 9) | s0;
    [w0, w1]
}

fn exp(target: u8, en: u8, done: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    [w0, u32::from_le_bytes(vsrc)]
}

fn make_container(
    stage: ShaderStage,
    words: &[u32],
    input_vgpr_count: u8,
    mesh: Option<MeshContract>,
    ps_stage: Option<PsStageContract>,
    vs_stage: Option<VsStageContract>,
) -> DecodedContainer {
    DecodedContainer {
        stage,
        hw_stage: stage,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: if stage == ShaderStage::Mesh { 8 } else { 0 },
            input_vgpr_count,
            wave_size: WaveSize::Wave32,
            workgroup_size: [if stage == ShaderStage::Mesh { 32 } else { 1 }, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh,
            ps_stage,
            vs_stage,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x99; 32],
    }
}

fn lift(container: &DecodedContainer) -> uvr_shader_core::IrModule {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must register");
    };
    match lifter.lift(container, None) {
        Ok(m) => m,
        Err(err) => panic!("lift failed: {err}"),
    }
}

fn build_packed_ps_stage() -> PsStageContract {
    let spi_ps_input_addr = (1 << 0)
        | (1 << 1)
        | (1 << 5)
        | (1 << 8)
        | (1 << 9)
        | (1 << 10)
        | (1 << 11)
        | (1 << 12)
        | (1 << 13)
        | (1 << 14);
    PsStageContract {
        interpolants: vec![
            PsInterpolantDesc {
                usage: 6,
                row: 0,
                channel_mask: 0xF,
                attr: 0,
                second_row: 0,
                flags: 0x02,
            },
            PsInterpolantDesc {
                usage: 6,
                row: 1,
                channel_mask: 0xF,
                attr: 1,
                second_row: 0,
                flags: 0x01,
            },
            PsInterpolantDesc {
                usage: 6,
                row: 2,
                channel_mask: 0xF,
                attr: 2,
                second_row: 0,
                flags: 0x02,
            },
            PsInterpolantDesc {
                usage: 6,
                row: 3,
                channel_mask: 0xF,
                attr: 3,
                second_row: 4,
                flags: 0x1A,
            },
        ],
        spi_ps_input_addr,
        db_shader_control: (1 << 0) | (1 << 13),
        cb_shader_mask: 0x0F00_0F0F,
    }
}

fn assert_packed_ps_vgpr_slots(ops: &[IrInst], stored_outputs: &[(u32, ValueId)]) {
    let defs = def_map(ops);
    let rt0 = construct_elements(&defs, stored_outputs[0].1);
    assert!(matches!(
        unwrap_bitcast(&defs, rt0[0]),
        IrOp::Extract { vector, index: 0 }
            if matches!(unwrap_bitcast(&defs, *vector), IrOp::LoadBuiltIn(BuiltInKind::FragCoord))
    ));
    assert!(matches!(
        unwrap_bitcast(&defs, rt0[1]),
        IrOp::Extract { vector, index: 1 }
            if matches!(unwrap_bitcast(&defs, *vector), IrOp::LoadBuiltIn(BuiltInKind::FragCoord))
    ));
    assert!(matches!(
        unwrap_bitcast(&defs, rt0[2]),
        IrOp::Select { cond, .. }
            if matches!(unwrap_bitcast(&defs, *cond), IrOp::LoadBuiltIn(BuiltInKind::FrontFacing))
    ));
    assert!(matches!(
        unwrap_bitcast(&defs, rt0[3]),
        IrOp::Binary { op: BinaryOp::Shl, lhs, .. }
            if matches!(unwrap_bitcast(&defs, *lhs), IrOp::LoadBuiltIn(BuiltInKind::SampleId))
    ));
    let rt2 = construct_elements(&defs, stored_outputs[1].1);
    assert!(matches!(
        unwrap_bitcast(&defs, rt2[0]),
        IrOp::LoadBuiltIn(BuiltInKind::SampleMask)
    ));
    let depth_val = ops
        .iter()
        .find_map(|i| match i.op {
            IrOp::StoreBuiltIn {
                kind: BuiltInKind::FragDepth,
                value,
                ..
            } => Some(value),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected FragDepth store"));
    assert!(matches!(
        unwrap_bitcast(&defs, depth_val),
        IrOp::Extract { vector, index: 2 }
            if matches!(unwrap_bitcast(&defs, *vector), IrOp::LoadBuiltIn(BuiltInKind::FragCoord))
    ));
}

#[test]
fn ps_spi_input_addr_packs_barycentrics_fragcoord_frontface_ancillary_and_coverage() {
    let mut words = Vec::new();
    words.push(vintrp(1, 20, 0, 0, 1));
    words.push(vintrp(1, 21, 1, 0, 3));
    words.push(vintrp(1, 22, 2, 0, 5));
    words.extend_from_slice(&vintrp_p2_f16(23, 3, 2, true, 3));
    words.extend_from_slice(&exp(0, 0xF, false, [6, 7, 10, 11]));
    words.extend_from_slice(&exp(1, 0xF, false, [12, 20, 21, 22]));
    words.extend_from_slice(&exp(2, 0x1, false, [23, 0, 0, 0]));
    words.extend_from_slice(&exp(8, 0x1, true, [8, 0, 0, 0]));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let container = make_container(
        ShaderStage::Fragment,
        &words,
        13,
        None,
        Some(build_packed_ps_stage()),
        None,
    );

    let module = lift(&container);
    assert!(!module.fragment_control.early_fragment_tests);
    assert_eq!(
        module.fragment_control.conservative_z,
        PsConservativeZ::DepthLess
    );
    let ops = &module.blocks[0].instructions;

    for (loc, mode) in [
        (0, InterpolationMode::SmoothSample),
        (1, InterpolationMode::Flat),
        (2, InterpolationMode::NoPerspective),
        (4, InterpolationMode::Smooth),
    ] {
        assert!(ops.iter().any(|i| matches!(
            i.op,
            IrOp::LoadInput { location, interpolation } if location == loc && interpolation == mode
        )));
    }
    for kind in [
        BuiltInKind::FragCoord,
        BuiltInKind::FrontFacing,
        BuiltInKind::SampleId,
        BuiltInKind::SampleMask,
    ] {
        assert!(
            ops.iter()
                .any(|i| matches!(i.op, IrOp::LoadBuiltIn(k) if k == kind))
        );
    }
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Binary {
            op: BinaryOp::Shl,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::StoreBuiltIn {
            kind: BuiltInKind::FragDepth,
            ..
        }
    )));

    let stored_outputs: Vec<(u32, ValueId)> = ops
        .iter()
        .filter_map(|i| match i.op {
            IrOp::StoreOutput {
                location, value, ..
            } => Some((location, value)),
            _ => None,
        })
        .collect();
    let stored_locs: Vec<u32> = stored_outputs.iter().map(|&(loc, _)| loc).collect();
    assert_eq!(stored_locs, vec![0, 2, 6]);
    assert_packed_ps_vgpr_slots(ops, &stored_outputs);
}

#[test]
fn vs_seeds_vertex_id_in_v0_instance_id_in_v3_and_fssm_vs_inputs_at_base_vgpr() {
    let mut words = Vec::new();
    words.extend_from_slice(&exp(12, 0xF, false, [0, 3, 4, 5]));
    words.extend_from_slice(&exp(32, 0xF, true, [6, 8, 9, 1]));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let container = make_container(
        ShaderStage::Vertex,
        &words,
        4,
        None,
        None,
        Some(VsStageContract {
            has_fetch_subroutine: true,
            fetch_sgpr: Some(4),
            inputs: vec![
                VsInputAttr {
                    usage: 0,
                    row: 0,
                    channel_mask: 0x07,
                    base_vgpr: 4,
                    max_channel: 2,
                },
                VsInputAttr {
                    usage: 6,
                    row: 2,
                    channel_mask: 0x03,
                    base_vgpr: 8,
                    max_channel: 1,
                },
            ],
            outputs: vec![VsOutputAttr {
                usage: 6,
                row: 2,
                param: 0,
            }],
        }),
    );

    let module = lift(&container);
    let ops = &module.blocks[0].instructions;
    let defs = def_map(ops);

    let pos_val = ops
        .iter()
        .find_map(|i| match i.op {
            IrOp::StoreBuiltIn {
                kind: BuiltInKind::Position,
                value,
                ..
            } => Some(value),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected Position store"));
    let pos_elems = construct_elements(&defs, pos_val);
    assert!(matches!(
        unwrap_bitcast(&defs, pos_elems[0]),
        IrOp::LoadBuiltIn(BuiltInKind::VertexId)
    ));
    assert!(matches!(
        unwrap_bitcast(&defs, pos_elems[1]),
        IrOp::LoadBuiltIn(BuiltInKind::InstanceId)
    ));
    assert!(matches!(
        unwrap_bitcast(&defs, pos_elems[2]),
        IrOp::Extract { vector, index: 0 }
            if matches!(unwrap_bitcast(&defs, *vector), IrOp::LoadInput { location: 0, .. })
    ));
    assert!(matches!(
        unwrap_bitcast(&defs, pos_elems[3]),
        IrOp::Extract { vector, index: 1 }
            if matches!(unwrap_bitcast(&defs, *vector), IrOp::LoadInput { location: 0, .. })
    ));

    assert!(
        ops.iter()
            .any(|i| matches!(i.op, IrOp::StoreOutput { location: 2, .. }))
    );

    let input_locs: Vec<u32> = ops
        .iter()
        .filter_map(|i| match i.op {
            IrOp::LoadInput { location, .. }
                if i.result_type
                    == IrType::Vector {
                        lanes: 4,
                        scalar: ScalarType::F32,
                    } =>
            {
                Some(location)
            }
            _ => None,
        })
        .collect();
    assert_eq!(input_locs, vec![0, 2]);
}

#[test]
fn mesh_param_uses_row_packed_f32_uses_sub_two_and_vintrp_f16_non_vgpr_is_none() {
    let mut mesh_words = Vec::new();
    mesh_words.extend_from_slice(&exp(12, 0xF, false, [0, 0, 0, 0]));
    mesh_words.extend_from_slice(&exp(32, 0xF, true, [0, 0, 0, 0]));
    mesh_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let mesh_container = make_container(
        ShaderStage::Mesh,
        &mesh_words,
        6,
        Some(MeshContract {
            threads: 32,
            max_vertices: 32,
            max_primitives: 16,
            topology: MeshOutputTopology::Triangles,
            lds_bytes: 0,
            mesh_stride: 32,
            outputs: vec![MeshOutputParam {
                param: 0,
                row: 3,
                per_primitive: true,
            }],
        }),
        None,
        None,
    );
    let mesh_mod = lift(&mesh_container);
    assert!(mesh_mod.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::StoreMeshOutput {
            location: 3,
            per_primitive: true,
            ..
        }
    )));

    let mut ps_words = Vec::new();
    ps_words.push(vintrp(1, 4, 0, 3, 1));
    ps_words.extend_from_slice(&exp(0, 0x1, true, [4, 0, 0, 0]));
    ps_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let ps_container = make_container(
        ShaderStage::Fragment,
        &ps_words,
        2,
        None,
        Some(PsStageContract {
            interpolants: vec![PsInterpolantDesc {
                usage: 6,
                row: 4,
                channel_mask: 0xF,
                attr: 0,
                second_row: 5,
                flags: 0x12,
            }],
            spi_ps_input_addr: 1 << 1,
            db_shader_control: 0,
            cb_shader_mask: 0xF,
        }),
        None,
    );
    let ps_mod = lift(&ps_container);
    let ps_ops = &ps_mod.blocks[0].instructions;
    let ps_defs = def_map(ps_ops);
    let out_val = ps_ops
        .iter()
        .find_map(|i| match i.op {
            IrOp::StoreOutput {
                location: 0, value, ..
            } => Some(value),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected RT0 output"));
    let out_elems = construct_elements(&ps_defs, out_val);
    assert!(matches!(
        unwrap_bitcast(&ps_defs, out_elems[0]),
        IrOp::Extract { vector, index: 1 }
            if matches!(unwrap_bitcast(&ps_defs, *vector), IrOp::LoadInput { location: 5, .. })
    ));

    let w0 = (0x35u32 << 26) | (u32::from(VOP3_INTERP_P2_F16 & 0x3FF) << 16) | 4;
    let w1 = (0x80u32 << 9) | 1;
    let decoded = match decode_program(
        &words_to_bytes(&[w0, w1, sopp(SOPP_OP_ENDPGM, 0)]),
        WaveSize::Wave32,
    ) {
        Ok(p) => p,
        Err(err) => panic!("v_interp_f16 non-VGPR s1 decode failed: {err}"),
    };
    assert!(matches!(
        decoded.instructions[0].kind,
        Gfx10InstKind::VintrpF16(args) if args.vsrc.is_none()
    ));
}
