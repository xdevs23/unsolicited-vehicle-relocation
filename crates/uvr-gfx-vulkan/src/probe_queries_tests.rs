// SPDX-License-Identifier: MIT

use ash::vk;

use super::{RawQueriedFeatures, collect_core_feature_mask, collect_extension_feature_mask};
use crate::mapping::SupportedFeatureMask;

#[test]
fn probes_geometry_shader_sample_rate_shading_and_shader_draw_parameters() {
    let mut raw = RawQueriedFeatures::default();
    raw.core.geometry_shader = vk::TRUE;
    raw.core.sample_rate_shading = vk::TRUE;
    raw.vk11.shader_draw_parameters = vk::TRUE;

    let mask_v12 = collect_core_feature_mask(&raw, true, false);
    assert!(mask_v12.contains(SupportedFeatureMask::GEOMETRY_SHADER));
    assert!(mask_v12.contains(SupportedFeatureMask::SAMPLE_RATE_SHADING));
    assert!(mask_v12.contains(SupportedFeatureMask::SHADER_DRAW_PARAMETERS));

    let mask_v10 = collect_core_feature_mask(&raw, false, false);
    assert!(mask_v10.contains(SupportedFeatureMask::GEOMETRY_SHADER));
    assert!(mask_v10.contains(SupportedFeatureMask::SAMPLE_RATE_SHADING));
    assert!(!mask_v10.contains(SupportedFeatureMask::SHADER_DRAW_PARAMETERS));

    let empty = collect_core_feature_mask(&RawQueriedFeatures::default(), true, true);
    assert!(!empty.contains(SupportedFeatureMask::GEOMETRY_SHADER));
    assert!(!empty.contains(SupportedFeatureMask::SAMPLE_RATE_SHADING));
    assert!(!empty.contains(SupportedFeatureMask::SHADER_DRAW_PARAMETERS));
}

#[test]
fn probes_dynamic_rendering_unused_attachments_feature() {
    let mut raw = RawQueriedFeatures::default();
    raw.unused_attachments.dynamic_rendering_unused_attachments = vk::TRUE;

    let mask = collect_extension_feature_mask(&raw);
    assert!(mask.contains(SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS));

    let empty = collect_extension_feature_mask(&RawQueriedFeatures::default());
    assert!(!empty.contains(SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS));
}
