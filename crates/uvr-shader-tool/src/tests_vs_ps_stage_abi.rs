// SPDX-License-Identifier: MIT

use std::ffi::OsStr;
use std::io::{self, Write};
use std::process::{Command, Stdio};

use uvr_shader_core::{
    DecodedContainer, IrOp, IsaLifterSlot, PsInterpolantDesc, PsStageContract, RectListVaryingDesc,
    RegisterContract, ScalarType, ShaderStage, SpirvEmitterSlot, UserSgprLayout, VsOutputAttr,
    VsStageContract, WaveSize,
};

use crate::tests_spirv_support::{default_target, words_to_bytes};

fn validate_spirv_vulkan13(words: &[u32]) {
    let explicit_bin = std::env::var_os("SPIRV_VAL_BIN");
    let program = explicit_bin
        .as_deref()
        .unwrap_or_else(|| OsStr::new("spirv-val"));
    let mut child = match Command::new(program)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) if explicit_bin.is_none() && err.kind() == io::ErrorKind::NotFound => return,
        Err(err) => panic!(
            "failed spawning spirv-val ({}): {err}",
            program.to_string_lossy()
        ),
    };
    let Some(mut stdin) = child.stdin.take() else {
        panic!("spirv-val stdin unavailable");
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Err(err) = stdin.write_all(&bytes) {
        panic!("failed writing spirv-val input: {err}");
    }
    drop(stdin);
    match child.wait_with_output() {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val vulkan1.3 failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
    }
}

fn has_spirv_location_decoration(words: &[u32], location: u32) -> bool {
    let mut idx = 5usize;
    while idx < words.len() {
        let header = words[idx];
        let count = usize::try_from(header >> 16).unwrap_or(1);
        let op = header & 0xFFFF;
        if count == 0 || idx + count > words.len() {
            break;
        }
        if op == 71 && count >= 4 && words[idx + 2] == 30 && words[idx + 3] == location {
            return true;
        }
        idx += count;
    }
    false
}

fn build_linked_vs_ps_containers() -> (DecodedContainer, DecodedContainer) {
    let exp = |target: u8, en: u8, done: bool, vsrc: [u8; 4]| -> [u32; 2] {
        let w0 = (0x3Eu32 << 26)
            | (u32::from(done) << 11)
            | (u32::from(target & 0x3F) << 4)
            | u32::from(en & 0xF);
        [w0, u32::from_le_bytes(vsrc)]
    };
    let vintrp = |op: u8, vdst: u8, attr: u8, chan: u8, vsrc: u8| -> u32 {
        (0x32u32 << 26)
            | (u32::from(vdst) << 18)
            | (u32::from(op & 0x3) << 16)
            | (u32::from(attr & 0x3F) << 10)
            | (u32::from(chan & 0x3) << 8)
            | u32::from(vsrc)
    };
    let endpgm = 0xBF81_0000u32;

    let mut vs_words = Vec::new();
    vs_words.extend_from_slice(&exp(12, 0xF, false, [0, 0, 0, 0]));
    vs_words.extend_from_slice(&exp(32, 0xF, true, [0, 0, 0, 0]));
    vs_words.push(endpgm);
    let vs = DecodedContainer {
        stage: ShaderStage::Vertex,
        hw_stage: ShaderStage::Vertex,
        bytecode: words_to_bytes(&vs_words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 0,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: Some(VsStageContract {
                has_fetch_subroutine: false,
                fetch_sgpr: None,
                inputs: Vec::new(),
                outputs: vec![VsOutputAttr {
                    usage: 6,
                    row: 2,
                    param: 0,
                }],
            }),
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x11; 32],
    };

    let mut ps_words = Vec::new();
    ps_words.push(vintrp(1, 4, 0, 0, 1));
    ps_words.extend_from_slice(&exp(0, 0xF, true, [4, 4, 4, 4]));
    ps_words.push(endpgm);
    let ps = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(&ps_words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 0,
            input_vgpr_count: 2,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: Some(PsStageContract {
                interpolants: vec![PsInterpolantDesc {
                    usage: 6,
                    row: 2,
                    channel_mask: 0x0F,
                    attr: 0,
                    second_row: 0,
                    flags: 0x02,
                }],
                spi_ps_input_addr: 1 << 1,
                db_shader_control: 0,
                cb_shader_mask: 0x0F,
            }),
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x22; 32],
    };
    (vs, ps)
}

#[test]
fn vs_param0_row2_links_to_ps_attr0_row2_end_to_end_through_lift_and_spirv() {
    let mut store = uvr_registry_core::LayerStore::new();
    let store = uvr_shader_registry::register_all(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must register");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must register");
    };
    let (vs_container, ps_container) = build_linked_vs_ps_containers();

    let Ok(vs_ir) = lifter.lift(&vs_container, None) else {
        panic!("VS must lift");
    };
    let Ok(ps_ir) = lifter.lift(&ps_container, None) else {
        panic!("PS must lift");
    };
    assert!(
        vs_ir.blocks[0]
            .instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::StoreOutput { location: 2, .. }))
    );
    assert!(
        ps_ir.blocks[0]
            .instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::LoadInput { location: 2, .. }))
    );

    let target = default_target();
    let Ok(vs_spv) = emitter.emit(&vs_ir, &target) else {
        panic!("VS must emit SPIR-V");
    };
    let Ok(ps_spv) = emitter.emit(&ps_ir, &target) else {
        panic!("PS must emit SPIR-V");
    };
    let Ok(gs_spv) = emitter.emit_rectlist_geometry(&[RectListVaryingDesc {
        location: 2,
        scalar: ScalarType::F32,
        flat: false,
    }]) else {
        panic!("rectlist GS must emit SPIR-V");
    };

    validate_spirv_vulkan13(&vs_spv.words);
    validate_spirv_vulkan13(&ps_spv.words);
    validate_spirv_vulkan13(&gs_spv.words);
    assert!(has_spirv_location_decoration(&vs_spv.words, 2));
    assert!(has_spirv_location_decoration(&ps_spv.words, 2));
    assert!(has_spirv_location_decoration(&gs_spv.words, 2));
}
