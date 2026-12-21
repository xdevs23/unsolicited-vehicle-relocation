// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};
use std::sync::Weak;

use uvr_gfx_core::{PixelFormat, SurfaceFormatKind};

use crate::abi::D3D12Luid;
use crate::error::D3D12XError;
use crate::guids::{Guid, IID_IUNKNOWN};
use crate::pso_enums::{decode_dxgi_format, encode_dxgi_format};
use crate::state::{DeviceState, ObjectMeta};

pub const IID_IDXGI_OBJECT: Guid = Guid::new(
    0xAEC2_2FB8,
    0x76F3,
    0x4639,
    [0x9B, 0xE0, 0x28, 0xEB, 0x43, 0xA6, 0x7A, 0x2E],
);

pub const IID_IDXGI_DEVICE: Guid = Guid::new(
    0x54EC_77FA,
    0x1377,
    0x44E6,
    [0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C],
);

pub const IID_IDXGI_DEVICE1: Guid = Guid::new(
    0x77DB_970F,
    0x6276,
    0x48BA,
    [0xBA, 0x28, 0x07, 0x01, 0x43, 0xB4, 0x39, 0x2C],
);

pub const IID_IDXGI_ADAPTER: Guid = Guid::new(
    0x2411_E7E1,
    0x12AC,
    0x4CCF,
    [0xBD, 0x14, 0x97, 0x98, 0xE8, 0x53, 0x4D, 0xC0],
);

pub const IID_IDXGI_ADAPTER1: Guid = Guid::new(
    0x2903_8F61,
    0x3839,
    0x4626,
    [0x91, 0xFD, 0x08, 0x68, 0x79, 0x01, 0x1A, 0x05],
);

pub const IID_IDXGI_OUTPUT: Guid = Guid::new(
    0xAE02_EEDB,
    0xC735,
    0x4690,
    [0x8D, 0x52, 0x5A, 0x8D, 0xC2, 0x02, 0x13, 0xAA],
);

pub const DXGI_DEVICE_QI_IIDS: &[Guid] = &[IID_IDXGI_OBJECT, IID_IDXGI_DEVICE, IID_IDXGI_DEVICE1];

pub const DXGI_DEVICE_IIDS: &[Guid] = &[IID_IDXGI_OBJECT, IID_IDXGI_DEVICE, IID_IDXGI_DEVICE1];

pub const DXGI_ADAPTER_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_IDXGI_OBJECT,
    IID_IDXGI_ADAPTER,
    IID_IDXGI_ADAPTER1,
];

pub const DXGI_OUTPUT_IIDS: &[Guid] = &[IID_IUNKNOWN, IID_IDXGI_OBJECT, IID_IDXGI_OUTPUT];

pub const DEFAULT_MAX_FRAME_LATENCY: u32 = 3;

const DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE: u32 = 1;
const DXGI_MODE_ROTATION_UNSPECIFIED: u32 = 0;
const DXGI_MODE_ROTATION_IDENTITY: u32 = 1;
const PRIMARY_DISPLAY_NAME: &str = r"\\.\DISPLAY1";

pub struct DxgiDeviceState {
    pub device_handle: u64,
    pub ref_count: usize,
}

pub struct DxgiAdapterState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub ref_count: usize,
}

pub struct DxgiOutputState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub ref_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DxgiModeDesc {
    pub width: u32,
    pub height: u32,
    pub refresh_rate_num: u32,
    pub refresh_rate_den: u32,
    pub format: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DxgiModeDescX {
    pub width: u32,
    pub height: u32,
    pub refresh_rate_num: u32,
    pub refresh_rate_den: u32,
    pub format: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DxgiAdapterDesc {
    pub description: [u16; 128],
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub dedicated_video_memory: u64,
    pub dedicated_system_memory: u64,
    pub shared_system_memory: u64,
    pub adapter_luid: D3D12Luid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DxgiAdapterDesc1 {
    pub description: [u16; 128],
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub dedicated_video_memory: u64,
    pub dedicated_system_memory: u64,
    pub shared_system_memory: u64,
    pub adapter_luid: D3D12Luid,
    pub flags: u32,
    pub pad: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DxgiOutputDesc {
    pub device_name: [u16; 32],
    pub desktop_left: i32,
    pub desktop_top: i32,
    pub desktop_right: i32,
    pub desktop_bottom: i32,
    pub attached_to_desktop: i32,
    pub rotation: u32,
    pub monitor: u64,
}

const _: () = {
    assert!(size_of::<DxgiModeDesc>() == 28);
    assert!(offset_of!(DxgiModeDesc, refresh_rate_num) == 8);
    assert!(offset_of!(DxgiModeDesc, format) == 16);
    assert!(size_of::<DxgiModeDescX>() == 32);
    assert!(offset_of!(DxgiModeDescX, refresh_rate_num) == 8);
    assert!(offset_of!(DxgiModeDescX, flags) == 28);
    assert!(size_of::<DxgiAdapterDesc>() == 304);
    assert!(offset_of!(DxgiAdapterDesc, vendor_id) == 256);
    assert!(offset_of!(DxgiAdapterDesc, dedicated_video_memory) == 272);
    assert!(offset_of!(DxgiAdapterDesc, adapter_luid) == 296);
    assert!(size_of::<DxgiAdapterDesc1>() == 312);
    assert!(offset_of!(DxgiAdapterDesc1, flags) == 304);
    assert!(size_of::<DxgiOutputDesc>() == 96);
    assert!(offset_of!(DxgiOutputDesc, desktop_left) == 64);
    assert!(offset_of!(DxgiOutputDesc, attached_to_desktop) == 80);
    assert!(offset_of!(DxgiOutputDesc, monitor) == 88);
};

#[must_use]
pub(crate) fn encode_utf16_fixed<const N: usize>(text: &str) -> [u16; N] {
    let mut out = [0u16; N];
    let limit = N.saturating_sub(1);
    let mut written = 0usize;
    let mut buf = [0u16; 2];
    for ch in text.chars() {
        let encoded = ch.encode_utf16(&mut buf);
        let Some(end) = written.checked_add(encoded.len()) else {
            break;
        };
        if end > limit {
            break;
        }
        out[written..end].copy_from_slice(encoded);
        written = end;
    }
    out
}

#[must_use]
pub fn output_extent_for_device(dev: &DeviceState) -> Option<(u32, u32)> {
    let extent = dev
        .swapchain_owner
        .as_ref()
        .and_then(Weak::upgrade)
        .and_then(|owner| owner.current_extent())
        .or_else(|| dev.swapchain.as_ref().map(|sc| sc.info().extent))?;
    Some((extent.width.get(), extent.height.get()))
}

#[must_use]
pub fn build_adapter_desc(dev: &DeviceState) -> DxgiAdapterDesc {
    let adapter_luid = dev.luid;
    let Some(gpu) = dev.gpu_device.as_ref() else {
        return DxgiAdapterDesc {
            description: [0; 128],
            vendor_id: 0,
            device_id: 0,
            sub_sys_id: 0,
            revision: 0,
            dedicated_video_memory: 0,
            dedicated_system_memory: 0,
            shared_system_memory: 0,
            adapter_luid,
        };
    };
    let caps = gpu.capabilities();
    let mut dedicated_video_memory = 0u64;
    let mut shared_system_memory = 0u64;
    for heap in &caps.memory_heaps {
        if heap.device_local {
            dedicated_video_memory = dedicated_video_memory.saturating_add(heap.size_bytes);
        } else {
            shared_system_memory = shared_system_memory.saturating_add(heap.size_bytes);
        }
    }
    DxgiAdapterDesc {
        description: encode_utf16_fixed(&caps.device_name),
        vendor_id: caps.vendor_id,
        device_id: caps.device_id,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory,
        dedicated_system_memory: 0,
        shared_system_memory,
        adapter_luid,
    }
}

#[must_use]
pub fn build_adapter_desc1(dev: &DeviceState) -> DxgiAdapterDesc1 {
    let base = build_adapter_desc(dev);
    DxgiAdapterDesc1 {
        description: base.description,
        vendor_id: base.vendor_id,
        device_id: base.device_id,
        sub_sys_id: base.sub_sys_id,
        revision: base.revision,
        dedicated_video_memory: base.dedicated_video_memory,
        dedicated_system_memory: base.dedicated_system_memory,
        shared_system_memory: base.shared_system_memory,
        adapter_luid: base.adapter_luid,
        flags: 0,
        pad: 0,
    }
}

pub fn build_output_desc(dev: &DeviceState) -> Result<DxgiOutputDesc, D3D12XError> {
    let Some((width, height)) = output_extent_for_device(dev) else {
        return Ok(DxgiOutputDesc {
            device_name: [0; 32],
            desktop_left: 0,
            desktop_top: 0,
            desktop_right: 0,
            desktop_bottom: 0,
            attached_to_desktop: 0,
            rotation: DXGI_MODE_ROTATION_UNSPECIFIED,
            monitor: 0,
        });
    };
    let desktop_right = i32::try_from(width).map_err(|_| D3D12XError::InvalidArgument)?;
    let desktop_bottom = i32::try_from(height).map_err(|_| D3D12XError::InvalidArgument)?;
    Ok(DxgiOutputDesc {
        device_name: encode_utf16_fixed(PRIMARY_DISPLAY_NAME),
        desktop_left: 0,
        desktop_top: 0,
        desktop_right,
        desktop_bottom,
        attached_to_desktop: 1,
        rotation: DXGI_MODE_ROTATION_IDENTITY,
        monitor: 1,
    })
}

fn resolve_display_mode_format(dev: &DeviceState, enum_format: u32) -> Option<u32> {
    if enum_format == encode_dxgi_format(PixelFormat::Unknown) {
        let surface_format = dev
            .swapchain
            .as_ref()
            .map_or(PixelFormat::Bgra8Unorm, |sc| match sc.info().format {
                SurfaceFormatKind::B8G8R8A8Srgb => PixelFormat::Bgra8UnormSrgb,
                SurfaceFormatKind::R8G8B8A8Unorm => PixelFormat::Rgba8Unorm,
                SurfaceFormatKind::R8G8B8A8Srgb => PixelFormat::Rgba8UnormSrgb,
                SurfaceFormatKind::B8G8R8A8Unorm | SurfaceFormatKind::Other(_) => {
                    PixelFormat::Bgra8Unorm
                }
            });
        return Some(encode_dxgi_format(surface_format));
    }
    let decoded = decode_dxgi_format(enum_format);
    let supported_scanout = matches!(
        decoded,
        PixelFormat::Rgba16Float
            | PixelFormat::Rgb10A2Unorm
            | PixelFormat::Rgba8Unorm
            | PixelFormat::Rgba8UnormSrgb
            | PixelFormat::Bgra8Unorm
            | PixelFormat::Bgra8UnormSrgb
    );
    if supported_scanout && encode_dxgi_format(decoded) == enum_format {
        Some(enum_format)
    } else {
        None
    }
}

#[must_use]
pub fn display_modes_for_device(dev: &DeviceState, enum_format: u32) -> Vec<DxgiModeDescX> {
    let Some((width, height)) = output_extent_for_device(dev) else {
        return Vec::new();
    };
    let Some(format) = resolve_display_mode_format(dev, enum_format) else {
        return Vec::new();
    };
    vec![DxgiModeDescX {
        width,
        height,
        refresh_rate_num: 0,
        refresh_rate_den: 1,
        format,
        scanline_ordering: DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE,
        scaling: 0,
        flags: 0,
    }]
}

impl DxgiModeDescX {
    #[must_use]
    pub const fn to_base_desc(self) -> DxgiModeDesc {
        DxgiModeDesc {
            width: self.width,
            height: self.height,
            refresh_rate_num: self.refresh_rate_num,
            refresh_rate_den: self.refresh_rate_den,
            format: self.format,
            scanline_ordering: self.scanline_ordering,
            scaling: self.scaling,
        }
    }
}
