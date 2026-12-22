// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary, DrawVariantKey, GfxError,
    PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle, PipelineLibraryHandle,
    PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor,
};

use crate::device::VulkanDevice;
use crate::pipeline_table::PipelineTable;

impl VulkanDevice {
    pub(crate) fn create_pipeline_layout_op(
        &self,
        desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError> {
        self.inner
            .pipelines()
            .create_pipeline_layout(self.inner.raw(), self.inner.capabilities(), desc)
            .map_err(GfxError::from)
    }

    pub(crate) fn destroy_pipeline_layout_op(
        &self,
        handle: PipelineLayoutHandle,
    ) -> Result<(), GfxError> {
        let ready = self
            .inner
            .pipelines()
            .retire_pipeline_layout(self.inner.completion(), handle)
            .map_err(GfxError::from)?;
        ready.destroy_all(self.inner.raw());
        Ok(())
    }

    pub(crate) fn create_graphics_pipeline_library_op(
        &self,
        part: &PipelineLibraryPart,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        self.inner
            .pipelines()
            .create_graphics_pipeline_library(
                self.inner.raw(),
                self.inner.capabilities(),
                part,
                layout,
            )
            .map_err(GfxError::from)
    }

    pub(crate) fn destroy_pipeline_library_op(
        &self,
        handle: PipelineLibraryHandle,
    ) -> Result<(), GfxError> {
        self.inner
            .pipelines()
            .destroy_pipeline_library(self.inner.raw(), handle)
            .map_err(GfxError::from)
    }

    pub(crate) fn link_graphics_pipeline_op(
        &self,
        libraries: &[PipelineLibraryHandle],
        layout: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner
            .pipelines()
            .link_graphics_pipeline(
                self.inner.raw(),
                self.inner.capabilities(),
                libraries,
                layout,
                mode,
            )
            .map_err(GfxError::from)
    }

    pub(crate) fn create_monolithic_graphics_pipeline_op(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner
            .pipelines()
            .create_monolithic_graphics_pipeline(
                self.inner.raw(),
                self.inner.capabilities(),
                desc,
                variant,
                stages,
                layout,
            )
            .map_err(GfxError::from)
    }

    pub(crate) fn create_compute_pipeline_op(
        &self,
        stage: &CompiledShaderStage,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner
            .pipelines()
            .create_compute_pipeline(self.inner.raw(), self.inner.capabilities(), stage, layout)
            .map_err(GfxError::from)
    }

    pub(crate) fn destroy_pipeline_op(&self, handle: PipelineHandle) -> Result<(), GfxError> {
        let ready = self
            .inner
            .pipelines()
            .retire_pipeline(self.inner.completion(), handle)
            .map_err(GfxError::from)?;
        ready.destroy_all(self.inner.raw());
        Ok(())
    }

    pub(crate) fn export_pipeline_cache_op(&self) -> Result<Vec<u8>, GfxError> {
        self.inner
            .pipelines()
            .export_pipeline_cache(self.inner.raw())
            .map_err(GfxError::from)
    }

    pub(crate) fn export_pipeline_cache_delta_op(&self) -> Result<Option<Vec<u8>>, GfxError> {
        self.inner
            .pipelines()
            .export_pipeline_cache_delta(self.inner.raw())
            .map_err(GfxError::from)
    }

    pub(crate) fn import_pipeline_cache_op(&self, data: &[u8]) -> Result<(), GfxError> {
        self.inner
            .pipelines()
            .import_pipeline_cache(self.inner.raw(), data)
            .map_err(GfxError::from)
    }

    pub(crate) fn import_pipeline_cache_batch_op(&self, blobs: &[&[u8]]) -> Result<(), GfxError> {
        self.inner
            .pipelines()
            .import_pipeline_cache_batch(self.inner.raw(), blobs)
            .map_err(GfxError::from)
    }

    pub(crate) fn merge_pipeline_cache_blobs_op(
        &self,
        blobs: &[&[u8]],
    ) -> Result<Option<Vec<u8>>, GfxError> {
        PipelineTable::merge_pipeline_cache_blobs(self.inner.raw(), blobs).map_err(GfxError::from)
    }
}
