// SPDX-License-Identifier: MIT

use std::io::Write;
use std::process::{Command, Stdio};

use rspirv::dr::Operand;
use spirv::{BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, Op};
use uvr_gfx_core::PixelFormat;
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BlockId, BuiltInKind, EmissionErrorKind, FragmentExecutionControl, InterpolationMode, IrBlock,
    IrModule, IrOp, IrType, LoweringProfile, PsConservativeZ, RootArgumentLayout, ScalarType,
    ShaderError, ShaderStage, SpirvEmitterSlot, ValueId, WaveSize,
};

use crate::rectlist_gs::{RectListVaryingDesc, emit_rectlist_geometry_spirv};
use crate::register;
use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const F32_T: IrType = IrType::Scalar(ScalarType::F32);
const VEC4_F32: IrType = IrType::Vector {
    lanes: 4,
    scalar: ScalarType::F32,
};

pub(crate) fn validate_spirv_vulkan13(words: &[u32]) {
    let explicit_bin = std::env::var_os("SPIRV_VAL_BIN");
    let program = explicit_bin
        .as_deref()
        .unwrap_or_else(|| std::ffi::OsStr::new("spirv-val"));
    let mut child = match Command::new(program)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) => {
            if explicit_bin.is_none() && err.kind() == std::io::ErrorKind::NotFound {
                return;
            }
            panic!(
                "failed spawning spirv validator ({}): {err}",
                program.to_string_lossy()
            );
        }
    };
    let Some(mut stdin) = child.stdin.take() else {
        panic!("spirv validator stdin pipe unavailable");
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Err(err) = stdin.write_all(&bytes) {
        panic!("failed writing SPIR-V to spirv-val: {err}");
    }
    drop(stdin);
    match child.wait_with_output() {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val vulkan1.3 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
    }
}

pub(crate) fn emit_with_profile(module: &IrModule, profile: &LoweringProfile) -> Vec<u32> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("spirv emitter must register");
    };
    match emitter.emit_with_profile(module, profile) {
        Ok(bin) => bin.words,
        Err(err) => panic!("expected SPIR-V emission to succeed, got {err}"),
    }
}

#[test]
fn vertex_id_and_instance_id_subtract_base_vertex_and_base_instance_with_draw_parameters() {
    let module = IrModule {
        stage: ShaderStage::Vertex,
        hw_stage: ShaderStage::Vertex,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, U32_T, IrOp::LoadBuiltIn(BuiltInKind::VertexId)),
                val(1, U32_T, IrOp::LoadBuiltIn(BuiltInKind::InstanceId)),
                val(2, F32_T, IrOp::Convert { value: ValueId(0) }),
                val(3, F32_T, IrOp::Convert { value: ValueId(1) }),
                val(
                    4,
                    VEC4_F32,
                    IrOp::Construct {
                        elements: vec![ValueId(2), ValueId(3), ValueId(2), ValueId(3)],
                    },
                ),
                void_op(IrOp::StoreBuiltIn {
                    kind: BuiltInKind::Position,
                    value: ValueId(4),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("vertex shader must emit");
    };
    validate_spirv_vulkan13(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    assert!(has_capability(&spv, Capability::DrawParameters));
    for expected in [
        BuiltIn::VertexIndex,
        BuiltIn::BaseVertex,
        BuiltIn::InstanceIndex,
        BuiltIn::BaseInstance,
    ] {
        assert!(spv.annotations.iter().any(|a| {
            a.class.opcode == Op::Decorate
                && a.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
                && a.operands.get(2) == Some(&Operand::BuiltIn(expected))
        }));
    }
    let isub_count = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter(|i| i.class.opcode == Op::ISub)
        .count();
    assert_eq!(isub_count, 2);
}

#[test]
fn fragment_builtins_depth_modes_early_tests_and_sample_interpolants_validate_vulkan13() {
    let depth_mod = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl {
            early_fragment_tests: false,
            conservative_z: PsConservativeZ::DepthGreater,
        },
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, U32_T, IrOp::LoadBuiltIn(BuiltInKind::SampleId)),
                val(1, U32_T, IrOp::LoadBuiltIn(BuiltInKind::SampleMask)),
                val(
                    2,
                    VEC4_F32,
                    IrOp::LoadInput {
                        location: 0,
                        interpolation: InterpolationMode::SmoothSample,
                    },
                ),
                val(
                    3,
                    VEC4_F32,
                    IrOp::LoadInput {
                        location: 1,
                        interpolation: InterpolationMode::NoPerspectiveCentroid,
                    },
                ),
                val(4, F32_T, IrOp::Bitcast { value: ValueId(0) }),
                val(5, F32_T, IrOp::Bitcast { value: ValueId(1) }),
                val(
                    6,
                    F32_T,
                    IrOp::Extract {
                        vector: ValueId(2),
                        index: 0,
                    },
                ),
                val(
                    7,
                    F32_T,
                    IrOp::Extract {
                        vector: ValueId(3),
                        index: 0,
                    },
                ),
                val(
                    8,
                    VEC4_F32,
                    IrOp::Construct {
                        elements: vec![ValueId(4), ValueId(5), ValueId(6), ValueId(7)],
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(8),
                    predicate: None,
                }),
                void_op(IrOp::StoreBuiltIn {
                    kind: BuiltInKind::FragDepth,
                    value: ValueId(6),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(depth_bin) = emit_via_registry(&depth_mod, &target_wave32_max()) else {
        panic!("fragment shader with depth/sample builtins must emit");
    };
    validate_spirv_vulkan13(&depth_bin.words);
    let spv = decode_spirv_module(&depth_bin.words);
    assert!(has_capability(&spv, Capability::SampleRateShading));
    for mode in [
        ExecutionMode::OriginUpperLeft,
        ExecutionMode::DepthReplacing,
        ExecutionMode::DepthGreater,
    ] {
        assert!(
            spv.execution_modes
                .iter()
                .any(|m| { m.operands.get(1) == Some(&Operand::ExecutionMode(mode)) })
        );
    }
    assert!(!spv.execution_modes.iter().any(|m| {
        m.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::EarlyFragmentTests))
    }));
}

#[test]
fn fragment_early_tests_execution_mode_validates_vulkan13() {
    let early_mod = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl {
            early_fragment_tests: true,
            conservative_z: PsConservativeZ::Any,
        },
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, F32_T, IrOp::Const { bits: 0x3F80_0000 }),
                val(
                    1,
                    VEC4_F32,
                    IrOp::Construct {
                        elements: vec![ValueId(0); 4],
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(early_bin) = emit_via_registry(&early_mod, &target_wave32_max()) else {
        panic!("early fragment test shader must emit");
    };
    validate_spirv_vulkan13(&early_bin.words);
    let early_spv = decode_spirv_module(&early_bin.words);
    assert!(early_spv.execution_modes.iter().any(|m| {
        m.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::EarlyFragmentTests))
    }));
}

#[test]
fn typed_fragment_outputs_bitcast_raw_export_bits_to_uvec4_and_ivec4() {
    let module = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, F32_T, IrOp::Const { bits: 42 }),
                val(
                    1,
                    VEC4_F32,
                    IrOp::Construct {
                        elements: vec![ValueId(0); 4],
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::StoreOutput {
                    location: 1,
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::StoreOutput {
                    location: 2,
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let profile = LoweringProfile::from_target(target_wave32_max()).with_render_target_formats(&[
        PixelFormat::Rgba32Uint,
        PixelFormat::Rgba32Sint,
        PixelFormat::Rgba16Float,
    ]);
    let words = emit_with_profile(&module, &profile);
    validate_spirv_vulkan13(&words);
    let spv = decode_spirv_module(&words);

    let body_ops: Vec<Op> = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| i.class.opcode))
        .collect();
    assert!(body_ops.iter().filter(|&&op| op == Op::Bitcast).count() >= 2);
    assert!(!body_ops.contains(&Op::ConvertFToU));
    assert!(!body_ops.contains(&Op::ConvertFToS));
}

#[test]
fn rectlist_geometry_shader_emits_valid_vulkan13_spirv_with_and_without_varyings() {
    let Ok(empty_words) = emit_rectlist_geometry_spirv(&[]) else {
        panic!("0-varying rectlist GS must emit");
    };
    validate_spirv_vulkan13(&empty_words);
    let empty_spv = decode_spirv_module(&empty_words);
    assert!(has_capability(&empty_spv, Capability::Geometry));
    assert!(empty_spv.entry_points.iter().any(|e| {
        e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::Geometry))
    }));
    for mode in [
        ExecutionMode::Triangles,
        ExecutionMode::OutputTriangleStrip,
        ExecutionMode::OutputVertices,
        ExecutionMode::Invocations,
    ] {
        assert!(
            empty_spv
                .execution_modes
                .iter()
                .any(|m| { m.operands.get(1) == Some(&Operand::ExecutionMode(mode)) })
        );
    }

    let varyings = [
        RectListVaryingDesc {
            location: 2,
            scalar: ScalarType::U32,
            flat: false,
        },
        RectListVaryingDesc {
            location: 0,
            scalar: ScalarType::F32,
            flat: false,
        },
        RectListVaryingDesc {
            location: 1,
            scalar: ScalarType::F32,
            flat: true,
        },
        RectListVaryingDesc {
            location: 3,
            scalar: ScalarType::I32,
            flat: true,
        },
        RectListVaryingDesc {
            location: 0,
            scalar: ScalarType::F32,
            flat: false,
        },
    ];
    let Ok(rich_words) = emit_rectlist_geometry_spirv(&varyings) else {
        panic!("multi-varying rectlist GS must emit");
    };
    validate_spirv_vulkan13(&rich_words);
    let rich_spv = decode_spirv_module(&rich_words);
    let flat_count = rich_spv
        .annotations
        .iter()
        .filter(|a| {
            a.class.opcode == Op::Decorate
                && a.operands.get(1) == Some(&Operand::Decoration(Decoration::Flat))
        })
        .count();
    assert_eq!(flat_count, 6);

    assert_eq!(
        emit_rectlist_geometry_spirv(&[RectListVaryingDesc {
            location: 0,
            scalar: ScalarType::F64,
            flat: false,
        }]),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Geometry,
            reason: EmissionErrorKind::UnsupportedOperation,
        })
    );
}
