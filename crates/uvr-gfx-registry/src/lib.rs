// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/registry.rs"));

#[cfg(test)]
mod tests {
    use uvr_gfx_core::{GraphicsBackendSlot, HudOverlayConsumerSlot, PresentSurfaceProviderSlot};

    use crate::build_store;

    #[test]
    fn builds_graphics_store_with_registered_vulkan_backend() {
        let store = build_store();
        assert_eq!(store.all::<GraphicsBackendSlot>().map(|v| v.len()), Ok(1));
        assert_eq!(
            store.all::<PresentSurfaceProviderSlot>().map(|v| v.len()),
            Ok(1)
        );
        assert_eq!(
            store.all::<HudOverlayConsumerSlot>().map(|v| v.len()),
            Ok(1)
        );
    }
}
