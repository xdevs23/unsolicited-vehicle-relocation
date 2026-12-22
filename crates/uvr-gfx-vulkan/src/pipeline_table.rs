// SPDX-License-Identifier: MIT

mod actor;
mod bundles;
mod cache_ops;
mod commands;
mod pin;
mod scheduler;
mod scheduler_export;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;
use uvr_actor::{ActorHandle, Intake, spawn};
use uvr_gfx_core::{
    CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary, DrawVariantKey, GfxActorRole,
    GpuCapabilities, GpuFeatureFlags, PipelineErrorKind, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode,
    PipelineStateDescriptor, SubmissionTicket,
};

use self::actor::{PipelineTableActor, PipelineTableCommand};
use self::bundles::{PipelineBundleReader, PipelineBundleTable};
use self::cache_ops::{
    CacheDeltaExportPin, CacheExportPin, import_pipeline_cache_batch_with,
    import_pipeline_cache_with, merge_pipeline_cache_blobs_with,
};
use self::pin::{BuildPinCacheMode, PipelineBuildPin, pipe_err};
use crate::error::VulkanError;
use crate::pipeline_build::{
    PipelineBuildContext, create_raw_compute_pipeline, create_raw_gpl_library,
    create_raw_linked_graphics_pipeline, create_raw_monolithic_graphics_pipeline,
    resolve_effective_pipeline_formats,
};
use crate::pipeline_layout::{
    PipelineBundle, create_raw_pipeline_layout, depth_stencil_writes_attachment,
    destroy_set_layouts,
};
use crate::pipeline_retire::ReadyPipelineDestroys;
use crate::probe_queries::FormatSupport;
use crate::sync::CompletionEngine;

pub struct PipelineTable {
    format_support: FormatSupport,
    creation_feedback: bool,
    cache_control: bool,
    use_viewport_with_count: bool,
    bundles: PipelineBundleReader,
    retired_count: Arc<AtomicUsize>,
    actor: ActorHandle<PipelineTableCommand>,
}

impl PipelineTable {
    pub fn new(
        format_support: FormatSupport,
        creation_feedback: bool,
        cache_control: bool,
        use_viewport_with_count: bool,
    ) -> Result<Self, VulkanError> {
        let bundles = PipelineBundleTable::new();
        let bundles_reader = bundles.reader();
        let retired_count = Arc::new(AtomicUsize::new(0));
        let actor_impl =
            PipelineTableActor::new(bundles, Arc::clone(&retired_count), cache_control);
        let actor =
            spawn("uvr-gfx-pipelines", Intake::unbounded(), actor_impl).map_err(|source| {
                VulkanError::ActorSpawn {
                    actor: GfxActorRole::PipelineTable,
                    source,
                }
            })?;
        Ok(Self {
            format_support,
            creation_feedback,
            cache_control,
            use_viewport_with_count,
            bundles: bundles_reader,
            retired_count,
            actor,
        })
    }

    const fn build_pin_cache_mode(&self) -> BuildPinCacheMode {
        if self.cache_control {
            BuildPinCacheMode::TwoTier {
                creation_feedback: self.creation_feedback,
            }
        } else {
            BuildPinCacheMode::Legacy
        }
    }

    pub fn export_pipeline_cache(&self, device: &ash::Device) -> Result<Vec<u8>, VulkanError> {
        let mut lease = CacheExportPin::acquire(&self.actor, device)?;
        lease.export()
    }

    pub fn export_pipeline_cache_delta(
        &self,
        device: &ash::Device,
    ) -> Result<Option<Vec<u8>>, VulkanError> {
        if !self.cache_control {
            return Ok(None);
        }
        let Some(mut lease) = CacheDeltaExportPin::acquire(&self.actor, device)? else {
            return Ok(Some(Vec::new()));
        };
        lease.export_delta().map(Some)
    }

    pub fn import_pipeline_cache(
        &self,
        device: &ash::Device,
        data: &[u8],
    ) -> Result<(), VulkanError> {
        import_pipeline_cache_with(&self.actor, device, data)
    }

    pub fn import_pipeline_cache_batch(
        &self,
        device: &ash::Device,
        blobs: &[&[u8]],
    ) -> Result<(), VulkanError> {
        import_pipeline_cache_batch_with(&self.actor, device, blobs)
    }

    pub fn merge_pipeline_cache_blobs(
        device: &ash::Device,
        blobs: &[&[u8]],
    ) -> Result<Option<Vec<u8>>, VulkanError> {
        merge_pipeline_cache_blobs_with(device, blobs)
    }

    pub fn note_submission(
        &self,
        touched: &[PipelineHandle],
        ticket: SubmissionTicket,
    ) -> Result<(), VulkanError> {
        if touched.is_empty() {
            return Ok(());
        }
        self.actor
            .tell(PipelineTableCommand::NoteSubmission {
                touched: touched.to_vec(),
                ticket,
            })
            .map_err(|_| VulkanError::actor_stopped(GfxActorRole::PipelineTable))
    }

    pub fn drain_retired(
        &self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<(), VulkanError> {
        if self.retired_count.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let probe = completion.probe();
        let ready = self
            .actor
            .ask(|reply| PipelineTableCommand::DrainRetired { probe, reply })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))??;
        ready.destroy_all(device);
        Ok(())
    }

    pub fn create_pipeline_layout(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, VulkanError> {
        let (layout, set_layouts) = create_raw_pipeline_layout(device, caps, desc)?;
        let insert_res = self
            .actor
            .ask(|reply| PipelineTableCommand::InsertLayout {
                layout,
                set_layouts: set_layouts.clone(),
                bindings: desc.bindings.clone(),
                push_constant_bytes: desc.push_constant_bytes,
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))
            .and_then(|inner| inner);
        if insert_res.is_err() {
            // SAFETY: Newly created layout was never exposed to callers and is not referenced.
            unsafe {
                device.destroy_pipeline_layout(layout, None);
            }
            destroy_set_layouts(device, &set_layouts);
        }
        insert_res
    }

    pub fn retire_pipeline_layout(
        &self,
        completion: &CompletionEngine,
        handle: PipelineLayoutHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError> {
        let probe = completion.probe();
        self.actor
            .ask(|reply| PipelineTableCommand::RetireLayout {
                probe,
                handle,
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))?
    }

    pub fn create_graphics_pipeline_library(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        part: &PipelineLibraryPart,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, VulkanError> {
        if !caps
            .features
            .contains(GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY)
        {
            return Err(pipe_err(
                PipelineErrorKind::GraphicsPipelineLibraryUnavailable,
            ));
        }
        if !caps.features.contains(GpuFeatureFlags::DYNAMIC_RENDERING) {
            return Err(pipe_err(PipelineErrorKind::DynamicRenderingUnavailable));
        }
        let mut pin = PipelineBuildPin::acquire(
            &self.actor,
            device,
            self.build_pin_cache_mode(),
            layout_handle,
            &[],
        )?;
        let vk_layout = pin.vk_layout();
        let ctx = PipelineBuildContext {
            device,
            caps,
            format_support: self.format_support,
            creation_feedback: self.creation_feedback,
            use_viewport_with_count: self.use_viewport_with_count,
        };
        let raw = create_raw_gpl_library(&ctx, part, vk_layout, &mut pin)?;
        let writes_depth_stencil = match part {
            PipelineLibraryPart::FragmentShader {
                depth_stencil,
                depth_format,
                ..
            } => depth_stencil_writes_attachment(depth_stencil, *depth_format),
            _ => false,
        };
        let insert_res = self
            .actor
            .ask(|reply| PipelineTableCommand::InsertLibrary {
                pipeline: raw.pipeline,
                writes_depth_stencil,
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))
            .and_then(|inner| inner)
            .map(|handle| CreatedPipelineLibrary {
                handle,
                driver_cache_hit: raw.driver_cache_hit,
            });
        if insert_res.is_err() {
            // SAFETY: Newly created library failed registration and is unreferenced.
            unsafe {
                device.destroy_pipeline(raw.pipeline, None);
            }
        }
        drop(pin);
        insert_res
    }

    pub fn destroy_pipeline_library(
        &self,
        device: &ash::Device,
        handle: PipelineLibraryHandle,
    ) -> Result<(), VulkanError> {
        let ready = self
            .actor
            .ask(|reply| PipelineTableCommand::RetireLibrary { handle, reply })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))??;
        ready.destroy_all(device);
        Ok(())
    }

    fn register_pipeline(
        &self,
        device: &ash::Device,
        pipeline: vk::Pipeline,
        layout_handle: PipelineLayoutHandle,
        writes_depth_stencil: bool,
    ) -> Result<PipelineHandle, VulkanError> {
        let insert_res = self
            .actor
            .ask(|reply| PipelineTableCommand::RegisterPipeline {
                pipeline,
                layout_handle,
                writes_depth_stencil,
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))
            .and_then(|inner| inner);
        if insert_res.is_err() {
            // SAFETY: Newly created pipeline failed registration and is unreferenced.
            unsafe {
                device.destroy_pipeline(pipeline, None);
            }
        }
        insert_res
    }

    pub fn lookup_pipeline_bundle(
        &self,
        handle: PipelineHandle,
    ) -> Result<Arc<PipelineBundle>, VulkanError> {
        self.bundles
            .get(handle)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineHandle { handle }))
    }

    pub fn link_graphics_pipeline(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        libraries: &[PipelineLibraryHandle],
        layout_handle: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, VulkanError> {
        if !caps
            .features
            .contains(GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY)
        {
            return Err(pipe_err(
                PipelineErrorKind::GraphicsPipelineLibraryUnavailable,
            ));
        }
        if libraries.is_empty() {
            return Err(pipe_err(PipelineErrorKind::EmptyLibraryList));
        }
        let cache_mode = match mode {
            PipelineLinkMode::FastLink => BuildPinCacheMode::None,
            PipelineLinkMode::LinkTimeOptimized => self.build_pin_cache_mode(),
        };
        let mut pin =
            PipelineBuildPin::acquire(&self.actor, device, cache_mode, layout_handle, libraries)?;
        let raw = pin.build_with_cache(|cache, extra_flags, vk_layout, vk_libs| {
            create_raw_linked_graphics_pipeline(
                device,
                cache,
                extra_flags,
                vk_libs,
                vk_layout,
                mode,
                self.creation_feedback,
            )
        })?;
        let result = self
            .register_pipeline(
                device,
                raw.pipeline,
                layout_handle,
                pin.writes_depth_stencil(),
            )
            .map(|handle| CreatedPipeline {
                handle,
                driver_cache_hit: raw.driver_cache_hit,
            });
        drop(pin);
        result
    }

    pub fn create_monolithic_graphics_pipeline(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout_handle: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, VulkanError> {
        if !caps.features.contains(GpuFeatureFlags::DYNAMIC_RENDERING) {
            return Err(pipe_err(PipelineErrorKind::DynamicRenderingUnavailable));
        }
        if stages.is_empty() {
            return Err(pipe_err(PipelineErrorKind::EmptyStageMask));
        }
        let mut pin = PipelineBuildPin::acquire(
            &self.actor,
            device,
            self.build_pin_cache_mode(),
            layout_handle,
            &[],
        )?;
        let vk_layout = pin.vk_layout();
        let ctx = PipelineBuildContext {
            device,
            caps,
            format_support: self.format_support,
            creation_feedback: self.creation_feedback,
            use_viewport_with_count: self.use_viewport_with_count,
        };
        let raw = create_raw_monolithic_graphics_pipeline(
            &ctx, desc, variant, stages, vk_layout, &mut pin,
        )?;
        let (_, effective_depth) = resolve_effective_pipeline_formats(caps, desc, variant);
        let writes_depth_stencil =
            depth_stencil_writes_attachment(&desc.depth_stencil, effective_depth);
        let result = self
            .register_pipeline(device, raw.pipeline, layout_handle, writes_depth_stencil)
            .map(|handle| CreatedPipeline {
                handle,
                driver_cache_hit: raw.driver_cache_hit,
            });
        drop(pin);
        result
    }

    pub fn create_compute_pipeline(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        stage: &CompiledShaderStage,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, VulkanError> {
        let mut pin = PipelineBuildPin::acquire(
            &self.actor,
            device,
            self.build_pin_cache_mode(),
            layout_handle,
            &[],
        )?;
        let vk_layout = pin.vk_layout();
        let raw = create_raw_compute_pipeline(
            device,
            caps,
            stage,
            vk_layout,
            self.creation_feedback,
            &mut pin,
        )?;
        let result = self
            .register_pipeline(device, raw.pipeline, layout_handle, false)
            .map(|handle| CreatedPipeline {
                handle,
                driver_cache_hit: raw.driver_cache_hit,
            });
        drop(pin);
        result
    }

    pub fn retire_pipeline(
        &self,
        completion: &CompletionEngine,
        handle: PipelineHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError> {
        let probe = completion.probe();
        self.actor
            .ask(|reply| PipelineTableCommand::RetirePipeline {
                probe,
                handle,
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))?
    }

    pub fn destroy_all(&self, device: &ash::Device) {
        let ready = match self
            .actor
            .ask(|reply| PipelineTableCommand::DestroyAll { reply })
        {
            Ok(ready) => Some(ready),
            Err(err) => {
                eprintln!("uvr-gfx-vulkan: pipeline table destroy_all request failed: {err}");
                None
            }
        };
        if let Err(err) = self.actor.stop_and_wait() {
            eprintln!("uvr-gfx-vulkan: pipeline table actor stop wait failed: {err}");
        }
        if let Some(ready) = ready {
            ready.destroy_all(device);
        }
    }
}
