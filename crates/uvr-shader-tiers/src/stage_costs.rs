// SPDX-License-Identifier: MIT

use uvr_actor::PublishedMap;
use uvr_gfx_core::{ContentDigest, StageBytecodeOwned, StageBytecodeRef};
use uvr_shader_core::ShaderStageTools;

#[must_use]
pub(crate) fn estimate_stage_bytes(tools: &ShaderStageTools, bytes: &[u8]) -> Option<u64> {
    tools
        .decoders
        .iter()
        .find_map(|decoder| decoder.estimate_bytecode_bytes(bytes))
        .or_else(|| u64::try_from(bytes.len()).ok())
}

pub(crate) struct StageCostIndex {
    isa_bytes: PublishedMap<ContentDigest, u64>,
}

impl StageCostIndex {
    pub(crate) fn new() -> Self {
        Self {
            isa_bytes: PublishedMap::new(),
        }
    }

    pub(crate) fn known(&self, stage_digest: ContentDigest) -> Option<u64> {
        self.isa_bytes.get(&stage_digest).map(|bytes| *bytes)
    }

    fn estimate_slice(
        &self,
        tools: &ShaderStageTools,
        digest: ContentDigest,
        bytes: &[u8],
    ) -> Option<u64> {
        if let Some(known) = self.known(digest) {
            return Some(known);
        }
        let estimated = estimate_stage_bytes(tools, bytes)?;
        drop(self.isa_bytes.insert(digest, estimated));
        Some(estimated)
    }

    pub(crate) fn estimate(
        &self,
        tools: &ShaderStageTools,
        stages: &[StageBytecodeOwned],
    ) -> Option<u64> {
        stages
            .iter()
            .filter_map(|stage| self.estimate_slice(tools, stage.digest, &stage.bytes))
            .reduce(u64::saturating_add)
    }

    pub(crate) fn estimate_refs(
        &self,
        tools: &ShaderStageTools,
        stages: &[StageBytecodeRef<'_>],
    ) -> Option<u64> {
        stages
            .iter()
            .filter_map(|stage| self.estimate_slice(tools, stage.digest, stage.bytes))
            .reduce(u64::saturating_add)
    }
}
