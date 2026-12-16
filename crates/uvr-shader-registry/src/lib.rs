// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/registry.rs"));

#[cfg(test)]
mod tests {
    use uvr_shader_core::{
        ContainerDecoderSlot, IsaLifterSlot, PipelineCompilerSlot, SpirvEmitterSlot,
    };

    use crate::build_store;

    #[test]
    fn registers_decoder_lifter_and_spirv_emitter_in_shader_store() {
        let store = build_store();
        assert_eq!(store.all::<ContainerDecoderSlot>().map(|v| v.len()), Ok(1));
        assert_eq!(store.all::<IsaLifterSlot>().map(|v| v.len()), Ok(1));
        assert_eq!(store.all::<SpirvEmitterSlot>().map(|v| v.len()), Ok(1));
        assert_eq!(store.all::<PipelineCompilerSlot>().map(|v| v.len()), Ok(1));
    }
}
