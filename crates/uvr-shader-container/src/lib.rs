// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod console_container;
mod console_xbch;
mod dxbc;
mod fssm_mesh;
mod fssm_stage_data;
mod fssm_user_data;
mod io;
mod psv0;
mod rts0;
mod xdat;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_console_container;
#[cfg(test)]
mod tests_console_container_errors;
#[cfg(test)]
mod tests_fssm_mesh;
#[cfg(test)]
mod tests_fssm_stage_data;
#[cfg(test)]
mod tests_fssm_user_data;
#[cfg(test)]
mod tests_isg1;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    ContainerDecoder, ContainerDecoderSlot, ContainerErrorKind, DecodedContainer, ShaderError,
};

use crate::io::{XDAT_MAGIC, invalid};

struct ShaderContainerDecoder;

impl ContainerDecoder for ShaderContainerDecoder {
    fn format_name(&self) -> &'static str {
        "dxbc-xdat"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let magic = raw
            .get(0..4)
            .ok_or_else(|| invalid(0, ContainerErrorKind::TruncatedHeader))?;
        let content_digest = *blake3::hash(raw).as_bytes();
        if magic == b"DXBC" {
            dxbc::decode_dxbc(raw, content_digest)
        } else if magic == XDAT_MAGIC {
            xdat::decode_xdat(raw, 0, content_digest)
        } else {
            Err(invalid(0, ContainerErrorKind::InvalidMagic))
        }
    }

    fn estimate_bytecode_bytes(&self, raw: &[u8]) -> Option<u64> {
        let magic = raw.get(0..4)?;
        if magic == b"DXBC" {
            dxbc::estimate_dxbc_bytecode_bytes(raw)
        } else if magic == XDAT_MAGIC {
            xdat::estimate_xdat_bytecode_bytes(raw)
        } else {
            None
        }
    }
}

pub fn register(store: &mut LayerStore) {
    store.register::<ContainerDecoderSlot>(Box::new(ShaderContainerDecoder));
}
