// SPDX-License-Identifier: MIT

use std::cmp::Ordering;
use std::collections::HashMap;

use uvr_gfx_core::PixelFormat;

use crate::abi::{D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc, effective_mip_levels};
use crate::pso_enums::decode_dxgi_format;
use crate::state::{ResourceState, StorageCompanionMap};
use crate::va_map::GpuVaMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TSharpShape {
    pub dimension: u32,
    pub width: u64,
    pub height: u32,
    pub mip_levels: u32,
    pub depth_or_layers: u32,
    pub format: Option<PixelFormat>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DescriptorVaQuery {
    pub gpu_va: u64,
    pub image_shape: Option<TSharpShape>,
}

impl DescriptorVaQuery {
    pub(super) const fn buffer(gpu_va: u64) -> Self {
        Self {
            gpu_va,
            image_shape: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedVaTarget {
    pub resource_handle: u64,
    pub offset: u64,
    pub byte_size: u64,
    pub is_image: bool,
    pub resource_format: PixelFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatFit {
    Mismatch,
    Compatible,
    Exact,
}

impl FormatFit {
    const fn rank(self) -> u8 {
        match self {
            Self::Mismatch => 0,
            Self::Compatible => 1,
            Self::Exact => 2,
        }
    }

    const fn is_compatible(self) -> bool {
        !matches!(self, Self::Mismatch)
    }

    fn classify(tsharp: Option<PixelFormat>, resource: PixelFormat) -> Self {
        let Some(tsharp) = tsharp.filter(|&fmt| fmt != PixelFormat::Unknown) else {
            return Self::Exact;
        };
        if resource == PixelFormat::Unknown {
            return Self::Mismatch;
        }
        if is_exact_format_match(tsharp, resource) {
            return Self::Exact;
        }
        if is_compatible_format(tsharp, resource) {
            return Self::Compatible;
        }
        Self::Mismatch
    }
}

impl Ord for FormatFit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
    }
}

impl PartialOrd for FormatFit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn is_exact_format_match(tsharp: PixelFormat, resource: PixelFormat) -> bool {
    tsharp == resource
        || resource.srgb_unorm_sibling() == Some(tsharp)
        || matches!(
            (tsharp, resource),
            (
                PixelFormat::Rgba8Unorm | PixelFormat::Rgba8UnormSrgb,
                PixelFormat::Bgra8Unorm | PixelFormat::Bgra8UnormSrgb,
            ) | (
                PixelFormat::Bgra8Unorm | PixelFormat::Bgra8UnormSrgb,
                PixelFormat::Rgba8Unorm | PixelFormat::Rgba8UnormSrgb,
            ) | (PixelFormat::R8Unorm, PixelFormat::A8Unorm)
                | (PixelFormat::A8Unorm, PixelFormat::R8Unorm)
        )
}

fn is_compatible_format(tsharp: PixelFormat, resource: PixelFormat) -> bool {
    (tsharp.byte_size().is_some() && tsharp.byte_size() == resource.byte_size())
        || matches!(
            (tsharp, resource),
            (PixelFormat::Bc4Unorm, PixelFormat::Bc4Snorm)
                | (PixelFormat::Bc4Snorm, PixelFormat::Bc4Unorm)
                | (PixelFormat::Bc5Unorm, PixelFormat::Bc5Snorm)
                | (PixelFormat::Bc5Snorm, PixelFormat::Bc5Unorm)
                | (PixelFormat::Bc6hUf16, PixelFormat::Bc6hSf16)
                | (PixelFormat::Bc6hSf16, PixelFormat::Bc6hUf16)
                | (
                    PixelFormat::R24UnormX8Typeless | PixelFormat::X24TypelessG8Uint,
                    PixelFormat::D24UnormS8Uint,
                )
                | (
                    PixelFormat::R32FloatX8X24Typeless | PixelFormat::X32TypelessG8X24Uint,
                    PixelFormat::D32FloatS8X24Uint,
                )
                | (
                    PixelFormat::R16UnormX8Typeless | PixelFormat::X16TypelessG8Uint,
                    PixelFormat::D16UnormS8Uint,
                )
        )
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct ShapeFit {
    contains_subresources: bool,
    matches_extent: bool,
    matches_mip_levels: bool,
    format_match: FormatFit,
}

impl ShapeFit {
    fn new(shape: TSharpShape, desc: &D3D12ResourceDesc) -> Self {
        let mip_levels = effective_mip_levels(desc).max(1);
        let depth_or_layers = u32::from(desc.depth_or_array_size.max(1));
        Self {
            contains_subresources: shape.dimension == desc.dimension
                && shape.mip_levels <= mip_levels
                && shape.depth_or_layers <= depth_or_layers,
            matches_extent: shape.width == desc.width && shape.height == desc.height.max(1),
            matches_mip_levels: shape.mip_levels == mip_levels,
            format_match: FormatFit::classify(shape.format, decode_dxgi_format(desc.format)),
        }
    }
    const fn is_exact(&self) -> bool {
        self.contains_subresources
            && self.matches_extent
            && self.matches_mip_levels
            && self.format_match.is_compatible()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DescriptorVaResolver<'a> {
    pub va_map: &'a GpuVaMap,
    pub resources: &'a HashMap<u64, ResourceState>,
    pub companions: &'a StorageCompanionMap,
}

impl DescriptorVaResolver<'_> {
    fn best_image_at(self, gpu_va: u64, shape: TSharpShape) -> Option<(u64, bool)> {
        self.va_map
            .entries_at(gpu_va)
            .filter_map(|(entry, is_committed)| {
                let handle = entry.resource_handle;
                let res = self.resources.get(&handle)?;
                (res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
                    && self.companions.owner_of(handle).is_none())
                .then(|| (ShapeFit::new(shape, &res.desc), is_committed, handle))
            })
            .max()
            .map(|(fit, _, handle)| (handle, fit.is_exact()))
    }

    pub(crate) fn resolve_with_exactness(
        self,
        query: DescriptorVaQuery,
    ) -> Option<(ResolvedVaTarget, bool)> {
        let image = query
            .image_shape
            .and_then(|shape| self.best_image_at(query.gpu_va, shape));
        let (resource_handle, offset, entry_size, exact_shape_match) =
            if let Some((handle, is_exact)) = image {
                (handle, 0, 0, is_exact)
            } else {
                let (entry, offset) = self.va_map.resolve(query.gpu_va)?;
                let handle = self
                    .companions
                    .owner_of(entry.resource_handle)
                    .unwrap_or(entry.resource_handle);
                (handle, offset, entry.size, query.image_shape.is_none())
            };
        let (byte_size, is_image, resource_format) = self.resources.get(&resource_handle).map_or(
            (entry_size, false, PixelFormat::Unknown),
            |res| {
                (
                    res.byte_size,
                    res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER,
                    decode_dxgi_format(res.desc.format),
                )
            },
        );
        Some((
            ResolvedVaTarget {
                resource_handle,
                offset,
                byte_size,
                is_image,
                resource_format,
            },
            exact_shape_match,
        ))
    }

    pub(crate) fn resolve(self, query: DescriptorVaQuery) -> Option<ResolvedVaTarget> {
        self.resolve_with_exactness(query).map(|(target, _)| target)
    }
}
