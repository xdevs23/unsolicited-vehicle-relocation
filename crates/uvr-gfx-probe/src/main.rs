// SPDX-License-Identifier: MIT

mod error;
#[forbid(unsafe_code)]
mod gpl_probe;
mod memory_probe;
mod report;
mod wayland;

use std::env;
use std::ffi::OsString;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use uvr_gfx_core::{
    ColorSpacePreference, DeviceOpenRequest, GraphicsBackendSlot, PresentPolicy, PresentTarget,
    SurfaceExtent, SurfaceHandleOwner, SwapchainConfig,
};

use crate::error::{ArgErrorKind, ProbeCliError};
use crate::gpl_probe::{ShaderProbePaths, run_shader_pipeline_probes};
use crate::memory_probe::run_memory_and_staging_probe;
use crate::report::print_probe_report;
use crate::wayland::WaylandWindow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurfaceMode {
    Headless,
    Wayland,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliConfig {
    mode: SurfaceMode,
    width: u32,
    height: u32,
    device_uuid: Option<[u8; 16]>,
    run_pipeline_cache_probe: bool,
    shaders: ShaderProbePaths,
}

fn parse_u32_arg<I>(iter: &mut I, flag: &'static str) -> Result<u32, ProbeCliError>
where
    I: Iterator<Item = OsString>,
{
    let raw = iter
        .next()
        .ok_or(ProbeCliError::Args(ArgErrorKind::MissingValue { flag }))?;
    let text = raw.to_string_lossy();
    text.parse::<u32>()
        .map_err(|source| ProbeCliError::Args(ArgErrorKind::InvalidNumber { flag, source }))
}

fn parse_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn parse_uuid(text: &str) -> Result<[u8; 16], ProbeCliError> {
    let bytes = text.as_bytes();
    if bytes.len() != 36
        || bytes[8] != b'-'
        || bytes[13] != b'-'
        || bytes[18] != b'-'
        || bytes[23] != b'-'
    {
        return Err(ProbeCliError::Args(ArgErrorKind::InvalidUuid {
            value: text.to_owned(),
        }));
    }

    let mut out = [0u8; 16];
    let mut out_idx = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            idx += 1;
            continue;
        }
        let Some(hi) = parse_hex_nibble(bytes[idx]) else {
            return Err(ProbeCliError::Args(ArgErrorKind::InvalidUuid {
                value: text.to_owned(),
            }));
        };
        let Some(lo) = parse_hex_nibble(bytes[idx + 1]) else {
            return Err(ProbeCliError::Args(ArgErrorKind::InvalidUuid {
                value: text.to_owned(),
            }));
        };
        out[out_idx] = (hi << 4) | lo;
        out_idx += 1;
        idx += 2;
    }

    Ok(out)
}

fn parse_uuid_arg<I>(iter: &mut I, flag: &'static str) -> Result<[u8; 16], ProbeCliError>
where
    I: Iterator<Item = OsString>,
{
    let raw = iter
        .next()
        .ok_or(ProbeCliError::Args(ArgErrorKind::MissingValue { flag }))?;
    parse_uuid(&raw.to_string_lossy())
}

fn parse_path_arg<I>(iter: &mut I, flag: &'static str) -> Result<PathBuf, ProbeCliError>
where
    I: Iterator<Item = OsString>,
{
    let raw = iter
        .next()
        .ok_or(ProbeCliError::Args(ArgErrorKind::MissingValue { flag }))?;
    Ok(PathBuf::from(raw))
}

fn parse_args<I>(args: I) -> Result<CliConfig, ProbeCliError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut config = CliConfig {
        mode: SurfaceMode::Headless,
        width: 640,
        height: 480,
        device_uuid: None,
        run_pipeline_cache_probe: true,
        shaders: ShaderProbePaths::default(),
    };

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--headless" {
            config.mode = SurfaceMode::Headless;
        } else if arg == "--wayland" {
            config.mode = SurfaceMode::Wayland;
        } else if arg == "--width" {
            config.width = parse_u32_arg(&mut iter, "--width")?;
        } else if arg == "--height" {
            config.height = parse_u32_arg(&mut iter, "--height")?;
        } else if arg == "--device-uuid" {
            config.device_uuid = Some(parse_uuid_arg(&mut iter, "--device-uuid")?);
        } else if arg == "--no-cache-probe" {
            config.run_pipeline_cache_probe = false;
        } else if arg == "--shader-vs" {
            config.shaders.vs = Some(parse_path_arg(&mut iter, "--shader-vs")?);
        } else if arg == "--shader-fs" {
            config.shaders.fs = Some(parse_path_arg(&mut iter, "--shader-fs")?);
        } else if arg == "--shader-cs" {
            config.shaders.cs = Some(parse_path_arg(&mut iter, "--shader-cs")?);
        } else if arg == "--cache-dir" {
            config.shaders.cache_dir = Some(parse_path_arg(&mut iter, "--cache-dir")?);
        } else if arg == "--disable-tier2" {
            config.shaders.enable_tier2 = false;
        } else {
            return Err(ProbeCliError::Args(ArgErrorKind::UnknownFlag {
                flag: arg.to_string_lossy().into_owned(),
            }));
        }
    }

    if config.shaders.vs.is_some() && config.shaders.fs.is_none() {
        return Err(ProbeCliError::Args(ArgErrorKind::MissingPairedFlag {
            present: "--shader-vs",
            missing: "--shader-fs",
        }));
    }
    if config.shaders.fs.is_some() && config.shaders.vs.is_none() {
        return Err(ProbeCliError::Args(ArgErrorKind::MissingPairedFlag {
            present: "--shader-fs",
            missing: "--shader-vs",
        }));
    }

    Ok(config)
}

fn execute_probe(config: &CliConfig) -> Result<(), ProbeCliError> {
    let store = uvr_gfx_registry::build_store();
    let backend = store
        .one::<GraphicsBackendSlot>()
        .map_err(ProbeCliError::Registry)?;

    let backend_name = backend.name();
    if !backend.is_available() {
        return Err(ProbeCliError::BackendUnavailable { name: backend_name });
    }

    let open_request = DeviceOpenRequest {
        preferred_device_uuid: config.device_uuid,
        enable_presentation: true,
        run_pipeline_cache_probe: config.run_pipeline_cache_probe,
    };
    let device = backend.open_device(&open_request)?;
    let budget_snapshot = device.refresh_memory_budgets()?;

    let requested_extent = SurfaceExtent::new(config.width, config.height)?;
    let (initial_info, recreated_info) = match config.mode {
        SurfaceMode::Headless => {
            let swapchain_config = SwapchainConfig {
                target: PresentTarget::Headless,
                extent: requested_extent,
                policy: PresentPolicy::MailboxPreferFifo,
                color_space: ColorSpacePreference::SrgbNonLinear,
                held_images: NonZeroU32::MIN,
            };
            let mut swapchain = device.create_swapchain(&swapchain_config)?;
            let initial = swapchain.info();
            let recreate_extent = SurfaceExtent {
                width: initial.extent.height,
                height: initial.extent.width,
            };
            let recreated = swapchain.recreate(recreate_extent)?;
            (initial, recreated)
        }
        SurfaceMode::Wayland => {
            let window = WaylandWindow::open()?;
            let extent = window.configured_extent().unwrap_or(requested_extent);
            let owner: Arc<dyn SurfaceHandleOwner> = window;
            let swapchain_config = SwapchainConfig {
                target: PresentTarget::Window(owner),
                extent,
                policy: PresentPolicy::MailboxPreferFifo,
                color_space: ColorSpacePreference::SrgbNonLinear,
                held_images: NonZeroU32::MIN,
            };
            let mut swapchain = device.create_swapchain(&swapchain_config)?;
            let initial = swapchain.info();
            let recreated = swapchain.recreate(initial.extent)?;
            (initial, recreated)
        }
    };

    let memory_summary = run_memory_and_staging_probe(device.as_ref())?;

    print_probe_report(
        backend_name,
        device.capabilities(),
        &budget_snapshot,
        initial_info,
        recreated_info,
        &memory_summary,
    );
    run_shader_pipeline_probes(Arc::clone(&device), &config.shaders)?;
    Ok(())
}

fn main() -> ExitCode {
    let config = match parse_args(env::args_os().skip(1)) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("uvr-gfx-probe: {err}");
            return ExitCode::from(2);
        }
    };

    match execute_probe(&config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("uvr-gfx-probe: {err}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use crate::gpl_probe::ShaderProbePaths;
    use crate::{CliConfig, SurfaceMode, parse_args};

    #[test]
    fn parses_cli_flags_for_headless_wayland_and_device_uuid() {
        let default_cfg = parse_args(Vec::<OsString>::new());
        assert_eq!(
            default_cfg.ok(),
            Some(CliConfig {
                mode: SurfaceMode::Headless,
                width: 640,
                height: 480,
                device_uuid: None,
                run_pipeline_cache_probe: true,
                shaders: ShaderProbePaths::default(),
            })
        );

        let args = [
            "--wayland",
            "--width",
            "1280",
            "--height",
            "720",
            "--device-uuid",
            "01234567-89ab-cdef-0123-456789abcdef",
            "--no-cache-probe",
            "--shader-vs",
            "/tmp/vs.dxbc",
            "--shader-fs",
            "/tmp/fs.dxbc",
            "--shader-cs",
            "/tmp/cs.dxbc",
            "--cache-dir",
            "/tmp/cache",
            "--disable-tier2",
        ]
        .into_iter()
        .map(OsString::from);
        let parsed = parse_args(args);
        assert_eq!(
            parsed.ok(),
            Some(CliConfig {
                mode: SurfaceMode::Wayland,
                width: 1280,
                height: 720,
                device_uuid: Some([
                    0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89,
                    0xab, 0xcd, 0xef,
                ]),
                run_pipeline_cache_probe: false,
                shaders: ShaderProbePaths {
                    vs: Some(PathBuf::from("/tmp/vs.dxbc")),
                    fs: Some(PathBuf::from("/tmp/fs.dxbc")),
                    cs: Some(PathBuf::from("/tmp/cs.dxbc")),
                    cache_dir: Some(PathBuf::from("/tmp/cache")),
                    enable_tier2: false,
                },
            })
        );

        let bad_uuid = parse_args(
            ["--device-uuid", "not-a-uuid"]
                .into_iter()
                .map(OsString::from),
        );
        assert!(bad_uuid.is_err());

        let unpaired_vs = parse_args(
            ["--shader-vs", "/tmp/vs.dxbc"]
                .into_iter()
                .map(OsString::from),
        );
        assert!(unpaired_vs.is_err());
    }
}
