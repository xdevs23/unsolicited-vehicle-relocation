// SPDX-License-Identifier: MIT

#[path = "image_write_overlay.rs"]
mod overlay;

use uvr_gfx_core::{ComponentSwizzle, ImageHandle, ImageViewSpec, PixelFormat};

pub(crate) use self::overlay::{ImageWriteOverlay, collect_submit_packed_float_overlay};
use crate::pso_enums::decode_dxgi_format;
use crate::resource_image::images_share_texel_grid;
use crate::state::{DeviceState, ObjectTables, ResourceState};
use crate::storage_companion::{
    CompanionPlane, companion_resource, needs_storage_companion, storage_image_resource,
    viewed_plane,
};

pub(crate) type BoundImage = (ImageHandle, Option<ImageViewSpec>);

const WHOLE_PACKED_FLOAT_VIEW: ImageViewSpec = ImageViewSpec {
    format: PixelFormat::Rgb9E5Ufloat,
    swizzle: [ComponentSwizzle::Identity; 4],
    base_mip: 0,
    mip_count: 0,
    base_layer: 0,
    layer_count: 0,
    view_kind: None,
};

const fn stencil_in_green(requested: ComponentSwizzle, lane: usize) -> ComponentSwizzle {
    match (requested, lane) {
        (ComponentSwizzle::G, _) | (ComponentSwizzle::Identity, 1) => ComponentSwizzle::R,
        (ComponentSwizzle::A | ComponentSwizzle::One, _) | (ComponentSwizzle::Identity, 3) => {
            ComponentSwizzle::One
        }
        _ => ComponentSwizzle::Zero,
    }
}

const fn stencil_companion_view(view: ImageViewSpec, is_uav: bool) -> ImageViewSpec {
    let [r, g, b, a] = view.swizzle;
    let swizzle = if is_uav {
        [ComponentSwizzle::Identity; 4]
    } else if view.format.is_stencil_plane_view() {
        [
            stencil_in_green(r, 0),
            stencil_in_green(g, 1),
            stencil_in_green(b, 2),
            stencil_in_green(a, 3),
        ]
    } else {
        view.swizzle
    };
    ImageViewSpec {
        format: PixelFormat::R8Uint,
        swizzle,
        ..view
    }
}

fn resolve_stencil_plane(
    tables: &ObjectTables,
    resource_handle: u64,
    is_uav: bool,
    view: ImageViewSpec,
) -> Option<BoundImage> {
    let companion_image = companion_resource(tables, resource_handle, CompanionPlane::Stencil)
        .and_then(|companion| tables.resources.get(&companion)?.gpu_image);
    match companion_image {
        Some(image) => Some((image, Some(stencil_companion_view(view, is_uav)))),
        None if is_uav => None,
        None => {
            let format = if view.format.is_stencil_plane_view() {
                PixelFormat::X16TypelessG8Uint
            } else {
                view.format
            };
            let image = tables.resources.get(&resource_handle)?.gpu_image?;
            Some((image, Some(ImageViewSpec { format, ..view })))
        }
    }
}

fn is_format_sibling(
    res: &ResourceState,
    other: &ResourceState,
    other_format: PixelFormat,
) -> bool {
    other.gpu_va == res.gpu_va
        && other.device_handle == res.device_handle
        && decode_dxgi_format(other.desc.format) == other_format
        && images_share_texel_grid(&res.desc, &other.desc)
}

fn format_siblings<'a>(
    tables: &'a ObjectTables,
    dev: &'a DeviceState,
    res: &'a ResourceState,
    sibling_format: PixelFormat,
) -> impl Iterator<Item = (u64, &'a ResourceState)> {
    dev.resources_by_gpu_va
        .get(&res.gpu_va)
        .filter(|_| res.gpu_va != 0)
        .into_iter()
        .flatten()
        .filter_map(move |&handle| {
            let other = tables.resources.get(&handle)?;
            is_format_sibling(res, other, sibling_format).then_some((handle, other))
        })
}

fn resolve_packed_float_sibling(
    tables: &ObjectTables,
    resource_handle: u64,
    view: Option<ImageViewSpec>,
    overlay: Option<&ImageWriteOverlay>,
) -> Option<BoundImage> {
    let res = tables.resources.get(&resource_handle)?;
    if decode_dxgi_format(res.desc.format) != PixelFormat::Rgb9E5Ufloat {
        return None;
    }
    let requested = view.unwrap_or(WHOLE_PACKED_FLOAT_VIEW);
    if !matches!(
        requested.format,
        PixelFormat::Unknown | PixelFormat::Rgb9E5Ufloat
    ) {
        return None;
    }
    let dev = tables.devices.get(&res.device_handle)?;
    let own_write_seq = res.gpu_image.map_or(0, |img| {
        overlay.map_or_else(
            || dev.image_sync.get(&img).map_or(0, |s| s.last_write_seq),
            |ov| ov.last_write_seq(dev, img),
        )
    });
    let image = format_siblings(tables, dev, res, PixelFormat::R32Uint)
        .filter_map(|(handle, sibling)| {
            let img = sibling.gpu_image?;
            let sib_gpu_seq = overlay.map_or_else(
                || dev.image_sync.get(&img).map_or(0, |s| s.last_gpu_write_seq),
                |ov| ov.last_gpu_write_seq(dev, img),
            );
            (sib_gpu_seq > own_write_seq).then_some((sib_gpu_seq, handle, img))
        })
        .max_by_key(|&(seq, handle, _)| (seq, handle))
        .map(|(_, _, img)| img)?;
    Some((
        image,
        Some(ImageViewSpec {
            format: PixelFormat::Rgb9E5Ufloat,
            ..requested
        }),
    ))
}

#[must_use]
pub(crate) fn is_redirected_to_r32_sibling(tables: &ObjectTables, resource_handle: u64) -> bool {
    resolve_packed_float_sibling(tables, resource_handle, None, None).is_some()
}

#[must_use]
pub(crate) fn packed_float_siblings_of(
    tables: &ObjectTables,
    dev: &DeviceState,
    res: &ResourceState,
) -> Vec<u64> {
    if decode_dxgi_format(res.desc.format) != PixelFormat::R32Uint {
        return Vec::new();
    }
    format_siblings(tables, dev, res, PixelFormat::Rgb9E5Ufloat)
        .map(|(handle, _)| handle)
        .collect()
}

#[must_use]
pub(crate) fn resolve_redirected_image_with_overlay(
    tables: &ObjectTables,
    resource_handle: u64,
    is_uav: bool,
    view: Option<ImageViewSpec>,
    overlay: Option<&ImageWriteOverlay>,
) -> Option<BoundImage> {
    if let Some(stencil_view) = view
        && viewed_plane(tables, resource_handle, Some(stencil_view.format))
            == CompanionPlane::Stencil
    {
        resolve_stencil_plane(tables, resource_handle, is_uav, stencil_view)
    } else if is_uav {
        None
    } else {
        resolve_packed_float_sibling(tables, resource_handle, view, overlay)
    }
}

#[must_use]
pub(crate) fn resolve_bound_image_with_overlay(
    tables: &ObjectTables,
    resource_handle: u64,
    is_uav: bool,
    view: Option<ImageViewSpec>,
    overlay: Option<&ImageWriteOverlay>,
) -> Option<BoundImage> {
    if let Some(redirected) =
        resolve_redirected_image_with_overlay(tables, resource_handle, is_uav, view, overlay)
    {
        return Some(redirected);
    }
    let bound = if is_uav {
        let view_format = view.map(|spec| spec.format);
        let plane = viewed_plane(tables, resource_handle, view_format);
        let resolved = storage_image_resource(tables, resource_handle, view_format);
        if resolved == resource_handle && needs_storage_companion(tables, resource_handle, plane) {
            return None;
        }
        resolved
    } else {
        resource_handle
    };
    let image = tables.resources.get(&bound)?.gpu_image?;
    let view = view.map(|spec| {
        let spec = if is_uav {
            spec.with_identity_swizzle()
        } else {
            spec
        };
        if bound != resource_handle && spec.format.is_depth_stencil() {
            ImageViewSpec {
                format: PixelFormat::Unknown,
                ..spec
            }
        } else {
            spec
        }
    });
    Some((image, view))
}
