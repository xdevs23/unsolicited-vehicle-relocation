// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    IndexStripCut, InputElementSummary, PipelineTopologyClass, PixelFormat, PrimitiveTopology,
};

use crate::pipeline_state::build_vertex_input_data;

#[test]
fn build_vertex_input_data_uses_shader_location_and_chains_append_aligned_offsets() {
    let elem = |name: &str, format: PixelFormat, loc: u32| InputElementSummary {
        semantic_name: String::from(name),
        semantic_index: 0,
        format,
        input_slot: 0,
        aligned_byte_offset: None,
        per_instance: false,
        instance_step_rate: 0,
        shader_location: Some(loc),
    };
    let reordered = [
        elem("POSITION", PixelFormat::Rgb32Float, 0),
        elem("COLOR", PixelFormat::Rgba8Unorm, 2),
        elem("TEXCOORD", PixelFormat::Rg32Float, 1),
    ];
    let vi = match build_vertex_input_data(
        &reordered,
        &[],
        PipelineTopologyClass::Triangle,
        PrimitiveTopology::TriangleList,
        IndexStripCut::Disabled,
    ) {
        Ok(vi) => vi,
        Err(err) => panic!("reordered vertex input build failed: {err}"),
    };
    let locs_and_offsets: Vec<(u32, u32)> = vi
        .attributes
        .iter()
        .map(|attr| (attr.location, attr.offset))
        .collect();
    assert_eq!(locs_and_offsets, vec![(0, 0), (2, 12), (1, 16)]);
    assert_eq!(vi.bindings[0].stride, 24);
}
