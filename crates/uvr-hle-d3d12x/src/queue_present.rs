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

use crate::abi::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12PresentPlaneParameters};
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::fence_cascade::dedup_tickets_by_role;
use crate::object_com::{com_err, com_ok};
use crate::queue_com::{notify_graphics_frame_boundary, resolve_pending_fence_waits};
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::state::{D3D12XInner, ObjectTables};
use crate::tables_msg::PreparedPresent;
use crate::uma_staging_pool::{
    destroy_uma_staging_buffer, drain_uma_chunk_staging_slots_on_device,
};

pub(crate) struct CreatedSwapchain {
    pub(crate) swapchain: Box<dyn Swapchain>,
    pub(crate) surface_owner: Weak<dyn SurfaceHandleOwner>,
    pub(crate) used_fallback_extent: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PresentRequest {
    plane_count: u64,
    present_res_handle: Option<u64>,
}

pub(crate) fn parse_present_x_args(args: &[u64]) -> PresentRequest {
    PresentRequest {
        plane_count: args.first().copied().unwrap_or(0),
        present_res_handle: read_present_plane_resource(args),
    }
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
    let provider = inner.current_present_surface_provider()?;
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

pub(crate) struct PresentJob {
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
    wait_tickets: &[SubmissionTicket],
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
        if let Err(err) = sc.present_image(job.img, wait_tickets) {
            eprintln!("uvr-hle-d3d12x: PresentX swapchain present_image failed: {err}");
        }
    }
    match inner.tables.restore_present_swapchain(
        dev_handle,
        job.swapchain,
        job.swapchain_owner,
        job.eager_fallback_extent,
        init_failed,
    ) {
        Ok(displaced) => drop(displaced),
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: PresentX failed restoring swapchain: {err}");
        }
    }
}

pub(crate) fn prepare_present_on_tables(
    tables: &mut ObjectTables,
    handle: u64,
    present_res_handle: Option<u64>,
    completed_write_seq: u64,
) -> Result<PreparedPresent, D3D12XError> {
    resolve_pending_fence_waits(tables, handle, completed_write_seq);
    let Some((dev_handle, last_ticket, wait_tickets)) =
        tables.command_queues.get(&handle).map(|q| {
            let waits = dedup_tickets_by_role(
                q.last_ticket
                    .into_iter()
                    .chain(q.last_tickets.iter().copied())
                    .chain(q.pending_waits.iter().copied()),
            );
            (q.device_handle, q.last_ticket, waits)
        })
    else {
        return Err(D3D12XError::UnknownHandle { handle });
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
    let present_queue_count = tables
        .command_queues
        .values()
        .filter(|q| {
            q.device_handle == dev_handle && q.desc.queue_type == D3D12_COMMAND_LIST_TYPE_DIRECT
        })
        .count()
        .max(1);
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return Err(D3D12XError::UnknownHandle { handle: dev_handle });
    };
    dev.present_count = dev.present_count.saturating_add(1);
    dev.raw_uma_heap_buffers.advance_frame();
    let obsolete_chunk_staging = if dev.chunk_staging_used_since_present {
        dev.chunk_staging_used_since_present = false;
        dev.quiet_presents_without_chunk_staging = 0;
        None
    } else {
        dev.quiet_presents_without_chunk_staging =
            dev.quiet_presents_without_chunk_staging.saturating_add(1);
        if dev.quiet_presents_without_chunk_staging >= present_queue_count {
            dev.quiet_presents_without_chunk_staging = 0;
            drain_uma_chunk_staging_slots_on_device(dev)
        } else {
            None
        }
    };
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
    Ok(PreparedPresent {
        dev_handle,
        last_ticket,
        wait_tickets,
        resolver,
        present_job,
        obsolete_chunk_staging,
    })
}

pub(crate) fn queue_present_x(
    inner: &D3D12XInner,
    handle: u64,
    request: PresentRequest,
) -> ComCallOutcome {
    let present_res_handle = request.present_res_handle;
    if let Some(res_h) = present_res_handle
        && let Err(err) = ensure_resource_backing_gpu(inner, res_h)
    {
        return com_err(&err);
    }
    let prepared = match inner.tables.prepare_present(handle, present_res_handle) {
        Ok(prepared) => prepared,
        Err(err) => return com_err(&err),
    };

    if let Some((gpu_dev, old_chunk_bufs)) = prepared.obsolete_chunk_staging {
        for buf in old_chunk_bufs {
            destroy_uma_staging_buffer(gpu_dev.as_ref(), buf);
        }
    }

    if let Some(job) = prepared.present_job {
        execute_present_job(inner, prepared.dev_handle, &prepared.wait_tickets, job);
    }

    if let Some(resolver) = prepared.resolver {
        notify_graphics_frame_boundary(
            inner,
            prepared.dev_handle,
            resolver.as_ref(),
            prepared.last_ticket,
        );
    }
    inner.record_dx_metric(DxMetricKind::Present, 1);
    inner.record_dx_trace(
        "PresentX",
        handle,
        request.plane_count,
        present_res_handle.unwrap_or(0),
        0,
    );
    com_ok(HRESULT_S_OK)
}
