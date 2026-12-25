// SPDX-License-Identifier: MIT

use std::ffi::OsStr;
use std::io::{ErrorKind, Write};
use std::process::{Command, Stdio};

use super::{ExportTarget, build_export_fragment_spirv, build_fullscreen_vertex_spirv};
use crate::image_export_compare_shaders::{
    CompareMirrorTarget, build_compare_mirror_compute_spirv,
};

fn validate_for_vulkan13(name: &str, words: &[u32]) {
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
        Err(err) if explicit_bin.is_none() && err.kind() == ErrorKind::NotFound => return,
        Err(err) => panic!("failed spawning {}: {err}", program.to_string_lossy()),
    };
    let Some(mut stdin) = child.stdin.take() else {
        panic!("spirv-val stdin pipe unavailable");
    };
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    if let Err(err) = stdin.write_all(&bytes) {
        panic!("failed writing {name} to spirv-val: {err}");
    }
    drop(stdin);
    match child.wait_with_output() {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val rejected {name}: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
    }
}

#[test]
fn every_export_shader_validates_for_vulkan_1_3() {
    let shaders = [
        ("fullscreen vertex", build_fullscreen_vertex_spirv()),
        (
            "depth export fragment",
            build_export_fragment_spirv(ExportTarget::Depth),
        ),
        (
            "color export fragment",
            build_export_fragment_spirv(ExportTarget::Color),
        ),
        (
            "compare mirror d32 compute",
            build_compare_mirror_compute_spirv(CompareMirrorTarget::D32Float),
        ),
        (
            "compare mirror d32 clamped compute",
            build_compare_mirror_compute_spirv(CompareMirrorTarget::D32FloatClamped),
        ),
        (
            "compare mirror d16 compute",
            build_compare_mirror_compute_spirv(CompareMirrorTarget::D16Unorm),
        ),
    ];
    for (name, assembled) in shaders {
        match assembled {
            Ok(words) => validate_for_vulkan13(name, &words),
            Err(err) => panic!("{name} must assemble: {err}"),
        }
    }
}
