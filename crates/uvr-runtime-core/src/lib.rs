// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

pub mod api;
pub mod audio;
pub mod carrier;
pub mod error;
pub mod feature_toggle;
pub mod fence;
pub mod guest_clock;
pub mod input;
pub mod io_stream;
pub mod memory;
pub mod submit_detail;
pub mod surface;
pub mod telemetry;

pub use api::{
    ApiModule, ApiModuleSlot, ApiStatus, CallOutcome, ComCallOutcome, ComCallbackRequest,
    ComDispatcher, ComDispatcherSlot, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
    GuestCallbackResult, HostFreeRequest, MAX_GUEST_CALLBACK_ARGS, SymbolKey,
};
pub use audio::{
    AudioBackend, AudioBackendConsumer, AudioBackendConsumerSlot, AudioBackendSlot, AudioBuffer,
    AudioDemandCadence, AudioDemandListener, AudioDemandSource, AudioFormat, AudioPacing,
    OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ,
};
pub use carrier::{
    CarrierHost, CarrierHostConsumer, CarrierHostConsumerSlot, CarrierVmError, EventLane,
    GPU_VA_40BIT_LIMIT, UMA_VA_LIMIT, VaReserveMode,
};
pub use error::{AudioBackendFailure, RuntimeError};
pub use feature_toggle::feature_enabled_for_disable_env;
pub use fence::{
    FenceSignalError, FenceSignalSink, FenceSignalSinkConsumer, FenceSignalSinkConsumerSlot,
    FenceSignalSinkSlot,
};
pub use guest_clock::{
    CompileStallGuard, GuestClock, GuestClockConsumer, GuestClockConsumerSlot,
    GuestClockStallReason,
};
pub use input::{KeyboardInputSink, KeyboardInputSlot};
pub use io_stream::{
    BcPackFormat, DecompressionCodec, IoStreamer, StreamCompletion, StreamPriority, StreamRequest,
};
pub use memory::{
    AddressSpace, AddressSpaceSlot, AliasedVirtualRangesVersioned, MappedVirtualRanges,
    MemoryProtect, MemoryRegionInfo, PageMappingBatch, PageMappingRange, PhysicalPageStore,
    PhysicalPageStoreConsumer, PhysicalPageStoreConsumerSlot, PhysicalPageStoreSlot,
    WrittenVirtualRanges,
};
pub use submit_detail::{SubmitDetail, SubmitSubStage};
pub use surface::{
    LinearSubresourcePitch, SurfaceDesc, SurfaceLayout, SurfaceLayoutCalculator,
    SurfaceLayoutCalculatorConsumer, SurfaceLayoutCalculatorConsumerSlot,
    SurfaceLayoutCalculatorSlot, SwizzleMode, TEXTURE_LAYOUT_SWIZZLE_BASE,
};
pub use telemetry::{
    AudioPlaybackTelemetry, DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent,
    MissingApiKind, ShaderCompileActivity, ShaderCompileKind, SubmitStage, TelemetryConsumer,
    TelemetryConsumerSlot, TelemetrySink, UmaSyncCounter, UmaUploadSource,
};

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::io;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::{
        AddressSpace, ApiModule, ApiStatus, AudioBackend, AudioBackendConsumer, BcPackFormat,
        CarrierHost, CarrierHostConsumer, ComCallOutcome, ComDispatcher, ComInvokeContext,
        ComInvokeOutcome, DecompressionCodec, FenceSignalSink, FenceSignalSinkConsumer, GuestClock,
        GuestClockConsumer, IoStreamer, KeyboardInputSink, PhysicalPageStore,
        PhysicalPageStoreConsumer, RuntimeError, SurfaceLayoutCalculator,
        SurfaceLayoutCalculatorConsumer, SymbolKey, TelemetryConsumer, TelemetrySink,
        feature_enabled_for_disable_env,
    };

    #[test]
    fn api_status_codes_are_distinct_and_ordered() {
        assert_eq!(ApiStatus::Ok.code(), 0);
        assert_eq!(ApiStatus::NotImplemented.code(), -1);
        assert_eq!(ApiStatus::InvalidArgument.code(), -2);
        assert_eq!(ApiStatus::OutOfMemory.code(), -3);
        assert_eq!(ApiStatus::IoFailure.code(), -4);
        assert_eq!(ApiStatus::Fault.code(), -5);
        assert!(ApiStatus::Fault.to_string().contains("-5"));
    }

    #[test]
    fn runtime_error_preserves_io_source_and_formats_variants() {
        let io_err = RuntimeError::from(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"));
        assert!(io_err.source().is_some());
        assert!(io_err.to_string().contains("pipe closed"));

        let api_err = RuntimeError::Api {
            module: "kernel",
            status: ApiStatus::NotImplemented,
        };
        assert!(api_err.source().is_none());
        assert!(api_err.to_string().contains("kernel"));

        let codec_err = RuntimeError::UnsupportedCodec {
            codec: DecompressionCodec::BlockCompressed,
        };
        assert!(codec_err.to_string().contains("block-compressed"));
        assert_eq!(BcPackFormat::Bc1.to_string(), "bc1");
        assert_eq!(BcPackFormat::Bc3.to_string(), "bc3");
        assert_eq!(BcPackFormat::Bc4.to_string(), "bc4");
        assert_eq!(BcPackFormat::Bc5.to_string(), "bc5");
        assert_eq!(BcPackFormat::Bc6h.to_string(), "bc6h");
        assert_eq!(BcPackFormat::Bc7.to_string(), "bc7");
        assert_eq!(
            DecompressionCodec::BcPack(BcPackFormat::Bc5).to_string(),
            "bcpack-bc5"
        );
        assert_eq!(
            DecompressionCodec::ZlibThenBcPack {
                format: BcPackFormat::Bc7,
                intermediate_len: 1024,
            }
            .to_string(),
            "zlib+bcpack-bc7"
        );
    }

    #[test]
    fn runtime_traits_are_object_safe() {
        fn assert_object_safe<T: ?Sized + Send + Sync>() {}

        assert_object_safe::<dyn ApiModule>();
        assert_object_safe::<dyn ComDispatcher>();
        assert_object_safe::<dyn AddressSpace>();
        assert_object_safe::<dyn IoStreamer>();
        assert_object_safe::<dyn SurfaceLayoutCalculator>();
        assert_object_safe::<dyn SurfaceLayoutCalculatorConsumer>();
        assert_object_safe::<dyn AudioBackend>();
        assert_object_safe::<dyn AudioBackendConsumer>();
        assert_object_safe::<dyn CarrierHost>();
        assert_object_safe::<dyn CarrierHostConsumer>();
        assert_object_safe::<dyn FenceSignalSink>();
        assert_object_safe::<dyn FenceSignalSinkConsumer>();
        assert_object_safe::<dyn GuestClock>();
        assert_object_safe::<dyn GuestClockConsumer>();
        assert_object_safe::<dyn PhysicalPageStore>();
        assert_object_safe::<dyn PhysicalPageStoreConsumer>();
        assert_object_safe::<dyn TelemetrySink>();
        assert_object_safe::<dyn TelemetryConsumer>();
        assert_object_safe::<dyn KeyboardInputSink>();

        let by_name = SymbolKey::Name(String::from("ExportedFn"));
        let by_ord = SymbolKey::Ordinal(7);
        assert_ne!(by_name, by_ord);
    }

    #[test]
    fn disable_env_flag_turns_features_off_only_for_truthy_values() {
        for keeps_enabled in [None, Some(""), Some("0"), Some("false"), Some("FALSE")] {
            assert!(feature_enabled_for_disable_env(keeps_enabled));
        }
        for disables in ["1", "true", "TRUE", " True ", "yes", "YES", " on ", "ON"] {
            assert!(!feature_enabled_for_disable_env(Some(disables)));
        }
    }

    #[test]
    fn default_com_dispatcher_methods_delegate_and_reject_unexpected_alloc_result() {
        struct StubDispatcher {
            released: AtomicU64,
        }

        impl ComDispatcher for StubDispatcher {
            fn handles_interface(&self, iface_id: u32) -> bool {
                iface_id == 1
            }

            fn invoke_com(
                &self,
                iface_id: u32,
                handle: u64,
                slot: u16,
                args: &[u64],
            ) -> ComCallOutcome {
                ComCallOutcome {
                    status: ApiStatus::Ok,
                    return_value: u64::from(iface_id)
                        + handle
                        + u64::from(slot)
                        + u64::try_from(args.len()).unwrap_or(0),
                    created_object: None,
                }
            }

            fn release_com(&self, iface_id: u32, handle: u64) {
                self.released
                    .store(u64::from(iface_id) + handle, Ordering::Release);
            }
        }

        let stub = StubDispatcher {
            released: AtomicU64::new(0),
        };
        assert_eq!(
            stub.invoke_com_with_context(
                1,
                10,
                2,
                &[99],
                ComInvokeContext {
                    has_host_allocator: true,
                    host_alloc_result: None,
                    com_alloc_result: None,
                    guest_callback_result: None,
                },
            ),
            ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::Ok,
                return_value: 14,
                created_object: None,
            })
        );
        assert_eq!(
            stub.invoke_com_with_context(
                1,
                10,
                2,
                &[],
                ComInvokeContext {
                    has_host_allocator: true,
                    host_alloc_result: Some(0x1000),
                    com_alloc_result: None,
                    guest_callback_result: None,
                },
            ),
            ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            })
        );
        assert_eq!(
            stub.invoke_com_with_context(
                1,
                10,
                2,
                &[],
                ComInvokeContext {
                    has_host_allocator: false,
                    host_alloc_result: None,
                    com_alloc_result: Some(0x2000),
                    guest_callback_result: None,
                },
            ),
            ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            })
        );
        assert_eq!(stub.release_com_with_free(1, 42), None);
        assert_eq!(stub.released.load(Ordering::Acquire), 43);
    }
}
