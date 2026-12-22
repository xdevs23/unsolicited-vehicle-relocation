// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/registry.rs"));

#[cfg(test)]
mod tests {
    use uvr_gfx_core::{PipelineResolverFactoryConsumerSlot, PresentSurfaceProviderConsumerSlot};
    use uvr_runtime_core::{
        AddressSpaceSlot, ApiModuleSlot, AudioBackendConsumerSlot, AudioBackendSlot,
        CarrierHostConsumerSlot, ComDispatcherSlot, FenceSignalSinkConsumerSlot,
        FenceSignalSinkSlot, PhysicalPageStoreConsumerSlot, PhysicalPageStoreSlot,
        SurfaceLayoutCalculatorConsumerSlot, SurfaceLayoutCalculatorSlot, TelemetryConsumerSlot,
    };

    use crate::build_store;

    #[test]
    fn builds_hle_store_with_registered_implementations() {
        let store = build_store();
        let expected = [
            "d3d12_xs.dll",
            "xmem.dll",
            "xcrdapi.dll",
            "xg_xs.dll",
            "gameinput.dll",
            "api-ms-win-core-psm-appnotify-l1-1-0.dll",
            "api-ms-win-core-psm-appnotify-l1-1-1.dll",
            "twinapi.appcore.dll",
            "xgameruntime.dll",
            "acphal.dll",
            "xapu.dll",
            "chad.dll",
            "xaudio2_9.dll",
            "mmdevapi.dll",
        ];
        assert_eq!(
            store.all::<ApiModuleSlot>().map(|v| v.len()),
            Ok(expected.len())
        );
        assert_eq!(store.all::<AddressSpaceSlot>().map(|v| v.len()), Ok(1));
        assert_eq!(store.all::<ComDispatcherSlot>().map(|v| v.len()), Ok(8));
        assert_eq!(
            store.all::<SurfaceLayoutCalculatorSlot>().map(|v| v.len()),
            Ok(1)
        );
        assert_eq!(
            store
                .all::<SurfaceLayoutCalculatorConsumerSlot>()
                .map(|v| v.len()),
            Ok(1)
        );
        assert_eq!(store.all::<AudioBackendSlot>().map(|v| v.len()), Ok(1));
        assert_eq!(
            store.all::<AudioBackendConsumerSlot>().map(|v| v.len()),
            Ok(2)
        );
        assert_eq!(
            store.all::<CarrierHostConsumerSlot>().map(|v| v.len()),
            Ok(5)
        );
        assert_eq!(store.all::<FenceSignalSinkSlot>().map(|v| v.len()), Ok(1));
        assert_eq!(
            store.all::<FenceSignalSinkConsumerSlot>().map(|v| v.len()),
            Ok(1)
        );
        assert_eq!(
            store
                .all::<PipelineResolverFactoryConsumerSlot>()
                .map(|v| v.len()),
            Ok(1)
        );
        assert_eq!(
            store
                .all::<PresentSurfaceProviderConsumerSlot>()
                .map(|v| v.len()),
            Ok(1)
        );
        assert_eq!(store.all::<PhysicalPageStoreSlot>().map(|v| v.len()), Ok(1));
        assert_eq!(
            store
                .all::<PhysicalPageStoreConsumerSlot>()
                .map(|v| v.len()),
            Ok(2)
        );
        assert_eq!(store.all::<TelemetryConsumerSlot>().map(|v| v.len()), Ok(4));
        let modules = match store.all::<ApiModuleSlot>() {
            Ok(modules) => modules,
            Err(err) => panic!("failed to read ApiModuleSlot: {err}"),
        };
        let names: Vec<&str> = modules.iter().map(|m| m.dll_name()).collect();
        for dll in expected {
            assert!(names.contains(&dll), "missing HLE module {dll}");
        }
    }
}
