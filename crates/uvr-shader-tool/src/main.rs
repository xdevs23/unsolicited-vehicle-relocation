// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io;
use std::num::ParseIntError;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::RegistryError;
use uvr_shader_core::{
    ContainerDecoderSlot, IsaLifterSlot, LoweringFeatureFlags, LoweringTarget, ShaderError,
    SpirvEmitterSlot,
};

#[derive(Debug)]
enum ArgError {
    MissingInput,
    DuplicateInput,
    MissingFlagValue {
        flag: &'static str,
    },
    MissingRequiredFlag {
        flag: &'static str,
    },
    NonUtf8FlagValue {
        flag: &'static str,
    },
    InvalidNumber {
        flag: &'static str,
        source: ParseIntError,
    },
    UnknownFlag {
        flag: String,
    },
}

impl fmt::Display for ArgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingInput => f.write_str("missing shader container path"),
            Self::DuplicateInput => f.write_str("expected only one shader container path"),
            Self::MissingFlagValue { flag } => write!(f, "missing value after {flag}"),
            Self::MissingRequiredFlag { flag } => {
                write!(f, "missing required flag {flag} for --emit-spirv")
            }
            Self::NonUtf8FlagValue { flag } => write!(f, "non-UTF-8 value for {flag}"),
            Self::InvalidNumber { flag, source } => {
                write!(f, "invalid integer value for {flag}: {source}")
            }
            Self::UnknownFlag { flag } => write!(f, "unknown argument {flag}"),
        }
    }
}

impl Error for ArgError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidNumber { source, .. } => Some(source),
            Self::MissingInput
            | Self::DuplicateInput
            | Self::MissingFlagValue { .. }
            | Self::MissingRequiredFlag { .. }
            | Self::NonUtf8FlagValue { .. }
            | Self::UnknownFlag { .. } => None,
        }
    }
}

#[derive(Debug)]
enum ToolError {
    Args(ArgError),
    ReadFile { path: PathBuf, source: io::Error },
    WriteFile { path: PathBuf, source: io::Error },
    Registry(RegistryError),
    NoDecoderRegistered,
    NoLifterRegistered,
    NoEmitterRegistered,
    Shader(ShaderError),
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Args(err) => write!(f, "{err}"),
            Self::ReadFile { path, source } => {
                write!(f, "failed to read {}: {source}", path.display())
            }
            Self::WriteFile { path, source } => {
                write!(f, "failed to write {}: {source}", path.display())
            }
            Self::Registry(err) => write!(f, "shader registry error: {err}"),
            Self::NoDecoderRegistered => f.write_str("no shader container decoder registered"),
            Self::NoLifterRegistered => f.write_str("no ISA lifter registered"),
            Self::NoEmitterRegistered => f.write_str("no SPIR-V emitter registered"),
            Self::Shader(err) => write!(f, "shader pipeline error: {err}"),
        }
    }
}

impl Error for ToolError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Args(err) => Some(err),
            Self::ReadFile { source, .. } | Self::WriteFile { source, .. } => Some(source),
            Self::Registry(err) => Some(err),
            Self::Shader(err) => Some(err),
            Self::NoDecoderRegistered | Self::NoLifterRegistered | Self::NoEmitterRegistered => {
                None
            }
        }
    }
}

struct EmitRequest {
    out_path: PathBuf,
    target: LoweringTarget,
}

struct CliOptions {
    input: PathBuf,
    emit: Option<EmitRequest>,
}

fn parse_u32_flag(
    iter: &mut impl Iterator<Item = OsString>,
    flag: &'static str,
) -> Result<u32, ToolError> {
    let raw = iter
        .next()
        .ok_or(ToolError::Args(ArgError::MissingFlagValue { flag }))?;
    let text = raw
        .to_str()
        .ok_or(ToolError::Args(ArgError::NonUtf8FlagValue { flag }))?;
    text.parse::<u32>()
        .map_err(|source| ToolError::Args(ArgError::InvalidNumber { flag, source }))
}

fn require_flag(value: Option<u32>, flag: &'static str) -> Result<u32, ToolError> {
    value.ok_or(ToolError::Args(ArgError::MissingRequiredFlag { flag }))
}

fn parse_args<I>(args: I) -> Result<CliOptions, ToolError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter();
    let mut input: Option<PathBuf> = None;
    let mut emit_spirv: Option<PathBuf> = None;
    let mut subgroup_size: Option<u32> = None;
    let mut subgroup_min: Option<u32> = None;
    let mut subgroup_max: Option<u32> = None;
    let mut max_shared_bytes: Option<u32> = None;
    let mut max_ubo_bytes: Option<u32> = None;
    let mut features = LoweringFeatureFlags::all();

    while let Some(arg) = iter.next() {
        if arg == "--emit-spirv" {
            let out = iter
                .next()
                .ok_or(ToolError::Args(ArgError::MissingFlagValue {
                    flag: "--emit-spirv",
                }))?;
            emit_spirv = Some(PathBuf::from(out));
        } else if arg == "--subgroup-size" {
            subgroup_size = Some(parse_u32_flag(&mut iter, "--subgroup-size")?);
        } else if arg == "--subgroup-min" {
            subgroup_min = Some(parse_u32_flag(&mut iter, "--subgroup-min")?);
        } else if arg == "--subgroup-max" {
            subgroup_max = Some(parse_u32_flag(&mut iter, "--subgroup-max")?);
        } else if arg == "--max-shared-bytes" {
            max_shared_bytes = Some(parse_u32_flag(&mut iter, "--max-shared-bytes")?);
        } else if arg == "--max-ubo-bytes" {
            max_ubo_bytes = Some(parse_u32_flag(&mut iter, "--max-ubo-bytes")?);
        } else if arg == "--no-fp16" {
            features.remove(LoweringFeatureFlags::FLOAT16);
        } else if arg == "--no-int16" {
            features.remove(LoweringFeatureFlags::INT16);
        } else if arg == "--no-demote" {
            features.remove(LoweringFeatureFlags::DEMOTE_TO_HELPER);
        } else if arg == "--no-sampler-heap" {
            features.remove(LoweringFeatureFlags::SAMPLER_HEAP_INDEXING);
        } else if arg == "--no-resource-heap" {
            features.remove(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
        } else if arg == "--no-bda" {
            features.remove(LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS);
        } else if arg.to_str().is_some_and(|s| s.starts_with("--")) {
            return Err(ToolError::Args(ArgError::UnknownFlag {
                flag: arg.to_string_lossy().into_owned(),
            }));
        } else if input.is_some() {
            return Err(ToolError::Args(ArgError::DuplicateInput));
        } else {
            input = Some(PathBuf::from(arg));
        }
    }

    let input = input.ok_or(ToolError::Args(ArgError::MissingInput))?;
    let emit = match emit_spirv {
        Some(out_path) => {
            let sg_size = require_flag(subgroup_size, "--subgroup-size")?;
            let sg_min = require_flag(subgroup_min, "--subgroup-min")?;
            let sg_max = require_flag(subgroup_max, "--subgroup-max")?;
            let shared_bytes = require_flag(max_shared_bytes, "--max-shared-bytes")?;
            let ubo_bytes = require_flag(max_ubo_bytes, "--max-ubo-bytes")?;
            Some(EmitRequest {
                out_path,
                target: LoweringTarget {
                    subgroup_size: sg_size,
                    subgroup_min_size: Some(sg_min),
                    subgroup_max_size: Some(sg_max),
                    max_compute_workgroup_subgroups: None,
                    max_compute_shared_memory_bytes: shared_bytes,
                    max_uniform_buffer_bytes: ubo_bytes,
                    subgroup_supported_stages: PipelineStageMask::all(),
                    subgroup_required_size_stages: PipelineStageMask::COMPUTE,
                    subgroup_quad_operations_in_all_stages: true,
                    subgroup_operations: SubgroupOperationFlags::all(),
                    subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
                        | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
                    features,
                },
            })
        }
        None => None,
    };

    Ok(CliOptions { input, emit })
}

fn write_spirv_words(path: &Path, words: &[u32]) -> Result<(), ToolError> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|source| ToolError::WriteFile {
        path: path.to_path_buf(),
        source,
    })
}

fn run(opts: &CliOptions) -> Result<(), ToolError> {
    let raw = fs::read(&opts.input).map_err(|source| ToolError::ReadFile {
        path: opts.input.clone(),
        source,
    })?;
    let store = uvr_shader_registry::build_store();
    let decoders = store
        .all::<ContainerDecoderSlot>()
        .map_err(ToolError::Registry)?;
    let lifters = store.all::<IsaLifterSlot>().map_err(ToolError::Registry)?;

    let mut decoded = None;
    let mut last_err = None;
    for decoder in decoders {
        match decoder.decode(&raw) {
            Ok(container) => {
                decoded = Some((decoder.format_name(), container));
                break;
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }
    let Some((format_name, container)) = decoded else {
        return match last_err {
            Some(err) => Err(ToolError::Shader(err)),
            None => Err(ToolError::NoDecoderRegistered),
        };
    };

    let Some(lifter) = lifters.first() else {
        return Err(ToolError::NoLifterRegistered);
    };
    let module = lifter.lift(&container, None).map_err(ToolError::Shader)?;

    let inst_count: usize = module.blocks.iter().map(|b| b.instructions.len()).sum();
    if let Some(emit) = &opts.emit {
        let emitters = store
            .all::<SpirvEmitterSlot>()
            .map_err(ToolError::Registry)?;
        let Some(emitter) = emitters.first() else {
            return Err(ToolError::NoEmitterRegistered);
        };
        let spv = emitter
            .emit(&module, &emit.target)
            .map_err(ToolError::Shader)?;
        write_spirv_words(&emit.out_path, &spv.words)?;
        let req_sg = spv
            .required_subgroup_size
            .map_or_else(|| String::from("none"), |v| v.to_string());
        println!(
            "format={format_name} stage={} hw_stage={} wave={} bindings={} blocks={} instructions={inst_count} spirv_words={} required_subgroup_size={req_sg} require_full_subgroups={} workgroup_x_divisor={}",
            module.stage,
            module.hw_stage,
            module.wave_size.lanes(),
            module.bindings.len(),
            module.blocks.len(),
            spv.words.len(),
            spv.require_full_subgroups,
            spv.workgroup_x_divisor
        );
    } else {
        println!(
            "format={format_name} stage={} hw_stage={} wave={} bindings={} blocks={} instructions={inst_count}",
            module.stage,
            module.hw_stage,
            module.wave_size.lanes(),
            module.bindings.len(),
            module.blocks.len()
        );
    }
    Ok(())
}

fn report_error(err: &ToolError) {
    eprintln!("uvr-shader-tool: {err}");
    let mut current = err.source();
    while let Some(cause) = current {
        eprintln!("  caused by: {cause}");
        current = cause.source();
    }
}

fn main() -> ExitCode {
    let opts = match parse_args(env::args_os().skip(1)) {
        Ok(opts) => opts,
        Err(err) => {
            report_error(&err);
            eprintln!(
                "usage: uvr-shader-tool <shader-container-path> [--emit-spirv <out.spv> --subgroup-size N --subgroup-min N --subgroup-max N --max-shared-bytes N --max-ubo-bytes N] [--no-fp16] [--no-int16] [--no-demote] [--no-sampler-heap] [--no-resource-heap] [--no-bda]"
            );
            return ExitCode::from(2);
        }
    };
    match run(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            report_error(&err);
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests_bvh_spirv;
#[cfg(test)]
mod tests_cfg_spirv;
#[cfg(test)]
mod tests_coherence_spirv;
#[cfg(test)]
mod tests_ds_sub_dword_spirv;
#[cfg(test)]
mod tests_ds_swizzle_spirv;
#[cfg(test)]
mod tests_dumped_shaders_spirv;
#[cfg(test)]
mod tests_gather_level_spirv;
#[cfg(test)]
mod tests_global_va_spirv;
#[cfg(test)]
mod tests_image_descriptor_words_spirv;
#[cfg(test)]
mod tests_light_cluster_spirv;
#[cfg(test)]
mod tests_mesh_spirv;
#[cfg(test)]
mod tests_sampler_heap_spirv;
#[cfg(test)]
mod tests_spirv_support;
#[cfg(test)]
mod tests_table_dispatch_spirv;
#[cfg(test)]
mod tests_texel_types_spirv;
#[cfg(test)]
mod tests_vintrp_vopc16_flat_spirv;
#[cfg(test)]
mod tests_vs_ps_stage_abi;
#[cfg(test)]
mod tests_wave64_fragment_spirv;

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::ffi::OsString;

    use crate::parse_args;

    fn os_args(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn requires_explicit_target_flags_when_emitting_spirv() {
        let Err(err) = parse_args(os_args(&["shader.dxbc", "--emit-spirv", "out.spv"])) else {
            panic!("missing target flags must fail");
        };
        assert!(err.to_string().contains("--subgroup-size"));
    }

    #[test]
    fn preserves_parse_int_error_in_error_source_chain() {
        let Err(err) = parse_args(os_args(&[
            "shader.dxbc",
            "--emit-spirv",
            "out.spv",
            "--subgroup-size",
            "not-a-number",
        ])) else {
            panic!("invalid integer flag must fail");
        };
        let Some(arg_err) = err.source() else {
            panic!("ToolError::Args must expose ArgError source");
        };
        assert!(arg_err.source().is_some());
    }

    #[test]
    fn no_resource_heap_flag_clears_resource_heap_feature() {
        let Ok(opts) = parse_args(os_args(&[
            "shader.dxbc",
            "--emit-spirv",
            "out.spv",
            "--subgroup-size",
            "32",
            "--subgroup-min",
            "16",
            "--subgroup-max",
            "32",
            "--max-shared-bytes",
            "65536",
            "--max-ubo-bytes",
            "65536",
            "--no-resource-heap",
        ])) else {
            panic!("--no-resource-heap args must parse");
        };
        let Some(emit) = opts.emit else {
            panic!("expected emit request");
        };
        assert!(!emit.target.supports_resource_heap_indexing());
        assert!(emit.target.supports_sampler_heap_indexing());
    }
}
