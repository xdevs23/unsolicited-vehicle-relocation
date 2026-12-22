// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Duration;

use uvr_registry_core::Capability;

use crate::pipeline::PipelineKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudActivityState {
    CompilingShaders,
    StreamingIo,
    Rendering,
    GpuBusy,
    Idle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HudShaderCompileProgress {
    pub kind: PipelineKind,
    pub digest_prefix: [u8; 4],
    pub batch_index: u32,
    pub batch_total: u32,
    pub elapsed: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HudMissingApiEntry {
    pub label: String,
    pub count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HudOverlaySnapshot {
    pub activity: HudActivityState,
    pub fps: f64,
    pub frame_ms: f64,
    pub submits_per_s: f64,
    pub draws_per_s: f64,
    pub dispatches_per_s: f64,
    pub pso_count: u64,
    pub resource_count: u64,
    pub shaders_compiled: u64,
    pub shaders_cache_hits: u64,
    pub shaders_failed: u64,
    pub shaders_compiling: u64,
    pub active_shader_compile: Option<HudShaderCompileProgress>,
    pub uma_upload_bytes_per_s: f64,
    pub io_read_iops: f64,
    pub io_read_bytes_per_s: f64,
    pub io_write_iops: f64,
    pub io_write_bytes_per_s: f64,
    pub io_inflight: u64,
    pub decomp_in_bytes_per_s: f64,
    pub decomp_out_bytes_per_s: f64,
    pub active_file: Option<(String, u64)>,
    pub missing_api_unique: u64,
    pub missing_api_total: u64,
    pub top_missing_apis: Vec<HudMissingApiEntry>,
}

pub trait HudOverlayProvider: Send + Sync {
    fn is_visible(&self) -> bool;
    fn set_visible(&self, visible: bool);
    fn poll_snapshot(&self) -> Option<HudOverlaySnapshot>;
}

pub trait HudOverlayConsumer: Send + Sync {
    fn attach_hud_overlay_provider(&self, provider: Arc<dyn HudOverlayProvider>);
}

pub struct HudOverlayConsumerSlot;

impl Capability for HudOverlayConsumerSlot {
    type Object = Arc<dyn HudOverlayConsumer>;
}
