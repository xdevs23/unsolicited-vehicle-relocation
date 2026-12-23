// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    GraphicsBackend, GraphicsBackendConsumer, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PresentSurfaceProvider, PresentSurfaceProviderConsumer,
    ShaderTelemetryConsumer, ShaderTelemetrySource,
};
use uvr_runtime_core::{
    CarrierHost, CarrierHostConsumer, GuestClock, GuestClockConsumer, PhysicalPageStore,
    PhysicalPageStoreConsumer, SurfaceLayoutCalculator, SurfaceLayoutCalculatorConsumer,
    TelemetryConsumer, TelemetrySink,
};

use crate::D3D12XModule;

impl GraphicsBackendConsumer for D3D12XModule {
    fn attach_graphics_backend(&self, backend: Arc<dyn GraphicsBackend>) {
        self.inner.attach_backend(backend);
    }
}

impl PresentSurfaceProviderConsumer for D3D12XModule {
    fn attach_present_surface_provider(&self, provider: Arc<dyn PresentSurfaceProvider>) {
        self.inner.attach_present_surface_provider(provider);
    }
}

impl PipelineResolverFactoryConsumer for D3D12XModule {
    fn attach_pipeline_resolver_factory(&self, factory: Arc<dyn PipelineResolverFactory>) {
        self.inner.attach_pipeline_resolver_factory(factory);
    }
}

impl ShaderTelemetrySource for D3D12XModule {
    fn attach_telemetry_consumer(&self, consumer: Arc<dyn ShaderTelemetryConsumer>) {
        self.inner.attach_telemetry_consumer(consumer);
    }
}

impl CarrierHostConsumer for D3D12XModule {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        self.inner.attach_carrier_host(host);
    }
}

impl GuestClockConsumer for D3D12XModule {
    fn attach_guest_clock(&self, clock: Arc<dyn GuestClock>) {
        self.inner.services.attach_guest_clock(clock);
    }
}

impl SurfaceLayoutCalculatorConsumer for D3D12XModule {
    fn attach_surface_layout_calculator(&self, calc: Arc<dyn SurfaceLayoutCalculator>) {
        self.inner.attach_surface_layout_calculator(calc);
    }
}

impl PhysicalPageStoreConsumer for D3D12XModule {
    fn attach_physical_page_store(&self, store: Arc<dyn PhysicalPageStore>) {
        self.inner.attach_physical_page_store(store);
    }
}

impl TelemetryConsumer for D3D12XModule {
    fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        self.inner.attach_runtime_telemetry(sink);
    }
}
