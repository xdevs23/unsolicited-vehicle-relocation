// SPDX-License-Identifier: MIT

use std::num::NonZeroU32;
use std::sync::{Arc, Weak};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    ColorSpacePreference, GraphicsDevice, ImageHandle, PresentPolicy, PresentTarget,
    SubmissionTicket, SurfaceExtent, SurfaceHandleOwner, Swapchain, SwapchainConfig,
};
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_u64, read_unaligned};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::D3D12PresentPlaneParameters;
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::queue_com::notify_graphics_frame_boundary;
use crate::resource_materialize::{ensure_resource_backing_gpu, mark_resource_attachment_usage};
use crate::state::D3D12XInner;

pub(crate) struct CreatedSwapchain {
    pub(crate) swapchain: Box<dyn Swapchain>,
    pub(crate) surface_owner: Weak<dyn SurfaceHandleOwner>,
    pub(crate) used_fallback_extent: bool,
}

fn read_present_plane_resource(args: &[u64]) -> Option<u64> {
    let plane_count = arg_u32_at(args, 0).unwrap_or(0);
    let planes_ptr = args.get(1).copied().unwrap_or(0);
    if plane_count == 0 || planes_ptr == 0 {
        return None;
    }
    // SAFETY: Caller passed `pPlaneParameters` as `const D3D12PresentPlaneParameters *` with `plane_count` elements.
    let plane = unsafe { read_unaligned::<D3D12PresentPlaneParameters>(planes_ptr) }.ok()?;
    if plane.resource_count == 0 || plane.pp_resources == 0 {
        return None;
    }
    // SAFETY: `plane.pp_resources` points to `plane.resource_count` `ID3D12Resource *` COM proxy pointers.
    let res_ptr = unsafe { read_u64(plane.pp_resources) }.ok()?;
    // SAFETY: Non-null entry is a guest `ID3D12Resource` COM proxy.
    unsafe { read_com_proxy_handle(res_ptr, ComInterfaceId::D3D12Resource) }.ok()
}

fn create_swapchain_for_device(
    inner: &D3D12XInner,
    gpu_dev: &Arc<dyn GraphicsDevice>,
    fallback_width: u32,
    fallback_height: u32,
) -> Option<CreatedSwapchain> {
    let provider = match inner.current_present_surface_provider() {
        Ok(Some(provider)) => provider,
        Ok(None) => return None,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: PresentX failed reading surface provider: {err}");
            return None;
        }
    };
    let (target, configured_extent) = match provider.create_present_target() {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: PresentX surface creation failed: {err}");
            return None;
        }
    };
    let surface_owner = match &target {
        PresentTarget::Headless => return None,
        PresentTarget::Window(owner) => Arc::downgrade(owner),
    };
    let used_fallback_extent = configured_extent.is_none();
    let extent = match configured_extent {
        Some(ext) => ext,
        None => match SurfaceExtent::new(fallback_width, fallback_height) {
            Ok(ext) => ext,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: PresentX invalid fallback extent: {err}");
                return None;
            }
        },
    };
    let primary_cfg = SwapchainConfig {
        target: target.clone(),
        extent,
        policy: PresentPolicy::MailboxPreferFifo,
        color_space: ColorSpacePreference::UnormOnSrgbSurface,
        held_images: NonZeroU32::MIN,
    };
    match gpu_dev.create_swapchain(&primary_cfg) {
        Ok(sc) => {
            let info = sc.info();
            eprintln!(
                "uvr-hle-d3d12x: PresentX created swapchain extent={} format={} mode={} images={}",
                info.extent, info.format, info.present_mode, info.image_count
            );
            Some(CreatedSwapchain {
                swapchain: sc,
                surface_owner,
                used_fallback_extent,
            })
        }
        Err(primary_err) => {
            let fallback_cfg = SwapchainConfig {
                target,
                extent,
                policy: PresentPolicy::MailboxPreferFifo,
                color_space: ColorSpacePreference::SrgbNonLinear,
                held_images: NonZeroU32::MIN,
            };
            match gpu_dev.create_swapchain(&fallback_cfg) {
                Ok(sc) => {
                    let info = sc.info();
                    eprintln!(
                        "uvr-hle-d3d12x: PresentX created fallback swapchain extent={} format={} mode={} images={}",
                        info.extent, info.format, info.present_mode, info.image_count
                    );
                    Some(CreatedSwapchain {
                        swapchain: sc,
                        surface_owner,
                        used_fallback_extent,
                    })
                }
                Err(fallback_err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: PresentX swapchain creation failed (primary={primary_err}; fallback={fallback_err})"
                    );
                    None
                }
            }
        }
    }
}

pub(crate) fn create_eager_swapchain(
    inner: &D3D12XInner,
    gpu_dev: &Arc<dyn GraphicsDevice>,
) -> Option<CreatedSwapchain> {
    let mut created = create_swapchain_for_device(inner, gpu_dev, 1920, 1080)?;
    if let Err(err) = created.swapchain.present_clear() {
        eprintln!("uvr-hle-d3d12x: eager swapchain present_clear failed: {err}");
        return None;
    }
    Some(created)
}

struct PresentJob {
    gpu_dev: Arc<dyn GraphicsDevice>,
    swapchain: Option<Box<dyn Swapchain>>,
    swapchain_owner: Option<Weak<dyn SurfaceHandleOwner>>,
    eager_fallback_extent: bool,
    img: ImageHandle,
    res_w: u32,
    res_h: u32,
}

fn execute_present_job(
    inner: &D3D12XInner,
    dev_handle: u64,
    last_ticket: Option<SubmissionTicket>,
    mut job: PresentJob,
) {
    let mut init_failed = false;
    if job.swapchain.is_none() {
        match create_swapchain_for_device(inner, &job.gpu_dev, job.res_w, job.res_h) {
            Some(created) => {
                job.swapchain = Some(created.swapchain);
                job.swapchain_owner = Some(created.surface_owner);
                job.eager_fallback_extent = false;
            }
            None => {
                init_failed = true;
            }
        }
    }
    if let Some(sc) = job.swapchain.as_mut() {
        if job.eager_fallback_extent {
            let compositor_configured = job
                .swapchain_owner
                .as_ref()
                .and_then(Weak::upgrade)
                .and_then(|owner| owner.current_extent())
                .is_some();
            if !compositor_configured
                && let Ok(res_extent) = SurfaceExtent::new(job.res_w, job.res_h)
                && res_extent != sc.info().extent
                && let Err(err) = sc.recreate(res_extent)
            {
                eprintln!("uvr-hle-d3d12x: PresentX fallback extent recreate failed: {err}");
            }
            job.eager_fallback_extent = false;
        }
        let wait_slice: &[SubmissionTicket] = last_ticket.as_slice();
        if let Err(err) = sc.present_image(job.img, wait_slice) {
            eprintln!("uvr-hle-d3d12x: PresentX swapchain present_image failed: {err}");
        }
    }
    if let Ok(mut tables) = inner.lock_tables()
        && let Some(dev) = tables.devices.get_mut(&dev_handle)
    {
        dev.swapchain = job.swapchain;
        dev.swapchain_owner = job.swapchain_owner;
        dev.eager_fallback_extent = job.eager_fallback_extent;
        if init_failed {
            dev.swapchain_init_failed = true;
        }
    }
}

pub(crate) fn queue_present_x(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let present_res_handle = read_present_plane_resource(args);
    if let Some(res_h) = present_res_handle {
        {
            let mut tables = match inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_err(&err),
            };
            mark_resource_attachment_usage(&mut tables, res_h, false);
        }
        if let Err(err) = ensure_resource_backing_gpu(inner, res_h) {
            return com_err(&err);
        }
    }
    let (dev_handle, last_ticket, resolver, present_job) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some((dev_handle, last_ticket)) = tables
            .command_queues
            .get(&handle)
            .map(|q| (q.device_handle, q.last_ticket))
        else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let image_info: Option<(ImageHandle, u32, u32)> = present_res_handle
            .and_then(|res_h| tables.resources.get(&res_h))
            .and_then(|res| {
                res.gpu_image.map(|img| {
                    let w = u32::try_from(res.desc.width).unwrap_or(1).max(1);
                    let h = res.desc.height.max(1);
                    (img, w, h)
                })
            });
        let Some(dev) = tables.devices.get_mut(&dev_handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle: dev_handle });
        };
        dev.present_count = dev.present_count.saturating_add(1);
        let resolver = dev.pipeline_resolver.as_ref().map(Arc::clone);
        let present_job = match (dev.gpu_device.as_ref().map(Arc::clone), image_info) {
            (Some(gpu_dev), Some((img, res_w, res_h)))
                if dev.swapchain.is_some() || !dev.swapchain_init_failed =>
            {
                Some(PresentJob {
                    gpu_dev,
                    swapchain: dev.swapchain.take(),
                    swapchain_owner: dev.swapchain_owner.clone(),
                    eager_fallback_extent: dev.eager_fallback_extent,
                    img,
                    res_w,
                    res_h,
                })
            }
            _ => None,
        };
        (dev_handle, last_ticket, resolver, present_job)
    };

    if let Some(job) = present_job {
        execute_present_job(inner, dev_handle, last_ticket, job);
    }

    if let Some(resolver) = resolver {
        notify_graphics_frame_boundary(inner, dev_handle, resolver.as_ref(), last_ticket);
    }
    inner.record_dx_metric(DxMetricKind::Present, 1);
    inner.record_dx_trace(
        "PresentX",
        handle,
        args.first().copied().unwrap_or(0),
        present_res_handle.unwrap_or(0),
        0,
    );
    com_ok(HRESULT_S_OK)
}
