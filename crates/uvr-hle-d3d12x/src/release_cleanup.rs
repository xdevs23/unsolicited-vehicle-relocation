// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, ResourceHeapSetHandle, ResourceHeapUpdate,
    SamplerHeapSetHandle,
};

use crate::state::DeviceState;

pub(crate) struct ResourceGpuCleanup {
    pub(crate) device: Arc<dyn GraphicsDevice>,
    pub(crate) heap_clears: Vec<(u64, ResourceHeapSetHandle, Vec<ResourceHeapUpdate>)>,
    pub(crate) buffer: Option<BufferHandle>,
    pub(crate) image: Option<ImageHandle>,
}

impl ResourceGpuCleanup {
    pub(crate) fn destroy(&self) -> Vec<(u64, Vec<u32>)> {
        let mut cleared = Vec::new();
        for (heap_handle, set_handle, updates) in &self.heap_clears {
            match self.device.update_resource_heap_set(*set_handle, updates) {
                Ok(()) => {
                    cleared.push((*heap_handle, updates.iter().map(|u| u.index).collect()));
                }
                Err(err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: clear GPU resource heap slots on Release failed: {err}"
                    );
                }
            }
        }
        if let Some(buf_handle) = self.buffer
            && let Err(err) = self.device.destroy_buffer(buf_handle)
        {
            eprintln!("uvr-hle-d3d12x: destroy GPU buffer on Release failed: {err}");
        }
        if let Some(img_handle) = self.image
            && let Err(err) = self.device.destroy_image(img_handle)
        {
            eprintln!("uvr-hle-d3d12x: destroy GPU image on Release failed: {err}");
        }
        cleared
    }
}

pub(crate) enum ReleaseCleanup {
    Resources(Vec<ResourceGpuCleanup>),
    DescriptorHeapSet {
        device: Arc<dyn GraphicsDevice>,
        sampler_handle: Option<SamplerHeapSetHandle>,
        resource_handle: Option<ResourceHeapSetHandle>,
    },
    Device {
        dev: Box<DeviceState>,
        placed_resources: Vec<ResourceGpuCleanup>,
    },
}

impl ReleaseCleanup {
    pub(crate) fn run(self) -> Vec<(u64, Vec<u32>)> {
        match self {
            Self::Resources(cleanups) => cleanups
                .iter()
                .flat_map(ResourceGpuCleanup::destroy)
                .collect(),
            Self::DescriptorHeapSet {
                device,
                sampler_handle,
                resource_handle,
            } => {
                if let Some(handle) = sampler_handle
                    && let Err(err) = device.destroy_sampler_heap_set(handle)
                {
                    eprintln!(
                        "uvr-hle-d3d12x: destroy GPU sampler heap set on Release failed: {err}"
                    );
                }
                if let Some(handle) = resource_handle
                    && let Err(err) = device.destroy_resource_heap_set(handle)
                {
                    eprintln!(
                        "uvr-hle-d3d12x: destroy GPU resource heap set on Release failed: {err}"
                    );
                }
                drop(device);
                Vec::new()
            }
            Self::Device {
                mut dev,
                placed_resources,
            } => {
                let mut cleared = Vec::new();
                for cleanup in &placed_resources {
                    cleared.extend(cleanup.destroy());
                }
                dev.destroy_uma_staging();
                drop(dev);
                cleared
            }
        }
    }
}
