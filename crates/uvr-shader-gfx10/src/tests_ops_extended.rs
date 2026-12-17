// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    AtomicOp, BinaryOp, BindingCount, DecodedContainer, ImageSampleLod, IrModule, IrOp, IrType,
    IsaLifterSlot, RegisterContract, ResourceBinding, ResourceKind, ScalarType, ShaderError,
    ShaderStage, UnaryOp, WaveSize,
};

use crate::register;

fn try_lift_program(
    stage: ShaderStage,
    bytecode: &[u8],
    bindings: Vec<ResourceBinding>,
) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage,
        hw_stage: stage,
        bytecode: bytecode.to_vec(),
        bindings,
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        },
        content_digest: [0x22u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container)
}

fn lift_program(stage: ShaderStage, bytecode: &[u8], bindings: Vec<ResourceBinding>) -> IrModule {
    match try_lift_program(stage, bytecode, bindings) {
        Ok(module) => module,
        Err(err) => panic!("expected shader to lift cleanly, got {err}"),
    }
}

#[test]
fn lifts_v_cvt_f32_ubyte0_through_3_in_vop1_and_vop3_with_clamp() {
    let bytecode: &[u8] = &[
        0x00, 0x23, 0x02, 0x7e, 0x00, 0x25, 0x04, 0x7e, 0x00, 0x27, 0x06, 0x7e, 0x00, 0x29, 0x08,
        0x7e, 0x05, 0x80, 0x91, 0xd5, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Vertex, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    let shr_count = ops
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                IrOp::Binary {
                    op: BinaryOp::ShrLogical,
                    ..
                }
            )
        })
        .count();
    assert_eq!(shr_count, 3);

    let mask_count = ops
        .iter()
        .filter(|i| matches!(i.op, IrOp::Const { bits: 0xFF }))
        .count();
    assert_eq!(mask_count, 5);

    let f32_converts = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::F32) && matches!(i.op, IrOp::Convert { .. })
        })
        .count();
    assert_eq!(f32_converts, 5);

    let clamp_count = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::F32)
                && matches!(
                    i.op,
                    IrOp::Unary {
                        op: UnaryOp::Saturate,
                        ..
                    }
                )
        })
        .count();
    assert_eq!(clamp_count, 1);
}

#[test]
fn lifts_mimg_gather4_sample_dref_grad_bias_and_const_offset_without_dropping_semantics() {
    let bytecode: &[u8] = &[
        0xff, 0x02, 0x00, 0x7e, 0x01, 0x3e, 0x00, 0x00, 0x08, 0x02, 0x5c, 0xf1, 0x00, 0x04, 0x00,
        0x00, 0x08, 0x01, 0x00, 0xf1, 0x01, 0x08, 0x00, 0x00, 0x08, 0x0f, 0xdc, 0xf0, 0x00, 0x04,
        0x00, 0x00, 0x08, 0x01, 0xbc, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x08, 0x0f, 0x88, 0xf0, 0x00,
        0x04, 0x00, 0x00, 0x08, 0x01, 0x7c, 0xf1, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            texture_binding: 0,
            sampler_binding: 0,
            component: 1,
            dref: None,
            const_offset: Some([1, -2]),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            texture_binding: 0,
            sampler_binding: 0,
            component: 0,
            dref: None,
            const_offset: None,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            dref: Some(_),
            const_offset: Some([1, -2]),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Explicit(_),
            dref: None,
            const_offset: Some([1, -2]),
            ..
        }
    )));
    assert!(ops.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::F32)
            && matches!(
                i.op,
                IrOp::ImageSample {
                    lod: ImageSampleLod::Explicit(_),
                    dref: Some(_),
                    const_offset: None,
                    ..
                }
            )
    }));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Grad { .. },
            dref: None,
            const_offset: None,
            ..
        }
    )));

    let frag_bias: &[u8] = &[
        0x08, 0x0f, 0x94, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let frag_mod = lift_program(ShaderStage::Fragment, frag_bias, Vec::new());
    assert!(frag_mod.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Bias(_),
            ..
        }
    )));
    assert!(matches!(
        try_lift_program(ShaderStage::Compute, frag_bias, Vec::new()),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x25, .. })
    ));

    let dynamic_off: &[u8] = &[
        0x08, 0x0f, 0xdc, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    assert!(matches!(
        try_lift_program(ShaderStage::Compute, dynamic_off, Vec::new()),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x37, .. })
    ));
}

#[test]
fn lifts_genuine_32bit_mubuf_atomics_and_rejects_64bit_or_global_atomics() {
    let bytecode: &[u8] = &[
        0x00, 0x50, 0xc8, 0xe0, 0x00, 0x04, 0x00, 0x80, 0x00, 0x10, 0xdc, 0xe0, 0x00, 0x05, 0x00,
        0x80, 0x00, 0x50, 0xc4, 0xe0, 0x00, 0x02, 0x00, 0x80, 0x00, 0x50, 0xd0, 0xe0, 0x00, 0x04,
        0x00, 0x80, 0x00, 0x50, 0xf0, 0xe0, 0x00, 0x05, 0x00, 0x80, 0x00, 0x50, 0xf4, 0xe0, 0x00,
        0x06, 0x00, 0x80, 0x00, 0x00, 0xc4, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::Add,
            binding_index: 0,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::SMax,
            binding_index: 0,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomicCompareExchange {
            binding_index: 0,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::CSub,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::IncWrap,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::DecWrap,
            ..
        }
    )));
    assert!(!ops.iter().any(|i| matches!(i.op, IrOp::BufferStore { .. })));

    let atomic64: &[u8] = &[
        0x00, 0x50, 0x5c, 0xe1, 0x00, 0x02, 0x00, 0x80, 0x00, 0x00, 0x81, 0xbf,
    ];
    assert!(matches!(
        try_lift_program(ShaderStage::Compute, atomic64, Vec::new()),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x57, .. })
    ));

    let global_atomic: &[u8] = &[
        0x00, 0x80, 0xc9, 0xdc, 0x00, 0x02, 0x7d, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    assert!(matches!(
        try_lift_program(ShaderStage::Compute, global_atomic, Vec::new()),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x32, .. })
    ));
}

#[test]
fn unifies_read_write_uav_image_load_and_store_as_single_storage_texture() {
    let bytecode: &[u8] = &[
        0x08, 0x0f, 0x00, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x08, 0x0f, 0x20, 0xf0, 0x00, 0x04, 0x00,
        0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    assert_eq!(
        module.bindings,
        vec![ResourceBinding {
            set: 3,
            binding: 0,
            kind: ResourceKind::StorageTexture,
            count: BindingCount::Fixed(1),
        }]
    );
}
