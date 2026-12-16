// SPDX-License-Identifier: MIT

use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

pub use raw_window_handle::{DisplayHandle, WindowHandle};
use uvr_registry_core::Capability;

use crate::error::{GfxError, PresentationFailureKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SurfaceExtent {
    pub width: NonZeroU32,
    pub height: NonZeroU32,
}

impl SurfaceExtent {
    pub fn new(width: u32, height: u32) -> Result<Self, GfxError> {
        let Some(width) = NonZeroU32::new(width) else {
            return Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::InvalidExtent,
            });
        };
        let Some(height) = NonZeroU32::new(height) else {
            return Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::InvalidExtent,
            });
        };
        Ok(Self { width, height })
    }
}

impl fmt::Display for SurfaceExtent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentPolicy {
    Fifo,
    MailboxPreferFifo,
    ImmediatePreferFifo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorSpacePreference {
    SrgbNonLinear,
    UnormOnSrgbSurface,
}

pub trait SurfaceHandleOwner: Send + Sync {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, GfxError>;
    fn window_handle(&self) -> Result<WindowHandle<'_>, GfxError>;
    fn current_extent(&self) -> Option<SurfaceExtent> {
        None
    }
}

pub trait PresentSurfaceProvider: Send + Sync {
    fn create_present_target(&self) -> Result<(PresentTarget, Option<SurfaceExtent>), GfxError>;
}

pub struct PresentSurfaceProviderSlot;

impl Capability for PresentSurfaceProviderSlot {
    type Object = Arc<dyn PresentSurfaceProvider>;
}

pub trait PresentSurfaceProviderConsumer: Send + Sync {
    fn attach_present_surface_provider(&self, provider: Arc<dyn PresentSurfaceProvider>);
}

pub struct PresentSurfaceProviderConsumerSlot;

impl Capability for PresentSurfaceProviderConsumerSlot {
    type Object = Box<dyn PresentSurfaceProviderConsumer>;
}

#[derive(Clone)]
pub enum PresentTarget {
    Headless,
    Window(Arc<dyn SurfaceHandleOwner>),
}

impl fmt::Debug for PresentTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Headless => f.write_str("Headless"),
            Self::Window(_) => f.write_str("Window(..)"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SwapchainConfig {
    pub target: PresentTarget,
    pub extent: SurfaceExtent,
    pub policy: PresentPolicy,
    pub color_space: ColorSpacePreference,
    pub held_images: NonZeroU32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceFormatKind {
    B8G8R8A8Srgb,
    B8G8R8A8Unorm,
    R8G8B8A8Srgb,
    R8G8B8A8Unorm,
    Other(i32),
}

impl fmt::Display for SurfaceFormatKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::B8G8R8A8Srgb => f.write_str("B8G8R8A8_SRGB"),
            Self::B8G8R8A8Unorm => f.write_str("B8G8R8A8_UNORM"),
            Self::R8G8B8A8Srgb => f.write_str("R8G8B8A8_SRGB"),
            Self::R8G8B8A8Unorm => f.write_str("R8G8B8A8_UNORM"),
            Self::Other(raw) => write!(f, "OTHER({raw})"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentModeKind {
    Fifo,
    Mailbox,
    Immediate,
    FifoRelaxed,
    Other(i32),
}

impl fmt::Display for PresentModeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fifo => f.write_str("FIFO"),
            Self::Mailbox => f.write_str("MAILBOX"),
            Self::Immediate => f.write_str("IMMEDIATE"),
            Self::FifoRelaxed => f.write_str("FIFO_RELAXED"),
            Self::Other(raw) => write!(f, "OTHER({raw})"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwapchainInfo {
    pub extent: SurfaceExtent,
    pub image_count: u32,
    pub format: SurfaceFormatKind,
    pub present_mode: PresentModeKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceOpenRequest {
    pub preferred_device_uuid: Option<[u8; 16]>,
    pub enable_presentation: bool,
    pub run_pipeline_cache_probe: bool,
}
