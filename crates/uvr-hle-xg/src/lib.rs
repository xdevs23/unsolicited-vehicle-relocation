// SPDX-License-Identifier: MIT

mod abi;
mod com;
mod error;
mod format;
mod layout;
mod layout_abi;
mod layout_tiled;
mod subresource_copy;
mod swizzle;
mod swizzle_detile;
mod swizzle_eq;
mod swizzle_lut;
#[cfg(test)]
mod tests;
mod tile_mode;

use std::sync::Arc;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{ApiModuleSlot, ComDispatcherSlot, SurfaceLayoutCalculatorSlot};

pub use abi::{
    XG_DIM_BUFFER, XG_DIM_TEXTURE1D, XG_DIM_TEXTURE2D, XG_DIM_TEXTURE3D, XG_DLL_NAME,
    XG_PLANE_USAGE_DEFAULT, XG_PLANE_USAGE_DEPTH, XG_PLANE_USAGE_STENCIL,
    XG_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE, XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
    XG_TEXTURE_LAYOUT_ROW_MAJOR, XG_TEXTURE_LAYOUT_SWIZZLE_BASE, XG_TEXTURE_LAYOUT_UNKNOWN,
    XgMipLevelLayout, XgPackedMipInfo, XgPlaneLayout, XgResourceLayout, XgSubresourceTiling,
    XgTextureDesc, XgTileShape,
};
pub use com::XgModule;
pub use error::XgError;
pub use format::FormatInfo;
pub use layout::{
    ComputedTextureLayout, MipLayout, PlaneLayout, TextureLayoutParams, compute_texture_layout,
};
pub use layout_abi::{compute_surface_layout, suggest_swizzle_mode};
pub use swizzle::{
    SubresourceCopyPlan, for_each_subresource_copy_span, prepare_subresource_copy,
    texel_element_offset_bytes,
};
pub use tile_mode::{
    TILE_4K_BYTES, TILE_64K_BYTES, TILE_256B_BYTES, TileBlockSize, TileExtent, TileMode,
    TileSwizzlePattern, XG_SWIZZLE_4KB_D, XG_SWIZZLE_4KB_D_X, XG_SWIZZLE_4KB_R, XG_SWIZZLE_4KB_R_X,
    XG_SWIZZLE_4KB_S, XG_SWIZZLE_4KB_S_X, XG_SWIZZLE_4KB_Z, XG_SWIZZLE_4KB_Z_X, XG_SWIZZLE_64KB_D,
    XG_SWIZZLE_64KB_D_T, XG_SWIZZLE_64KB_D_X, XG_SWIZZLE_64KB_R, XG_SWIZZLE_64KB_R_T,
    XG_SWIZZLE_64KB_R_X, XG_SWIZZLE_64KB_S, XG_SWIZZLE_64KB_S_T, XG_SWIZZLE_64KB_S_X,
    XG_SWIZZLE_64KB_Z, XG_SWIZZLE_64KB_Z_T, XG_SWIZZLE_64KB_Z_X, XG_SWIZZLE_256B_D,
    XG_SWIZZLE_256B_R, XG_SWIZZLE_256B_S, XG_SWIZZLE_LINEAR, XG_SWIZZLE_VAR_D_X,
    XG_SWIZZLE_VAR_R_X, XG_SWIZZLE_VAR_S_X, XG_SWIZZLE_VAR_Z_X,
};

pub fn register(store: &mut LayerStore) {
    let module = XgModule::new();
    store.register::<ApiModuleSlot>(Box::new(module.clone()));
    store.register::<ComDispatcherSlot>(Box::new(module.clone()));
    store.register::<SurfaceLayoutCalculatorSlot>(Arc::new(module));
}
