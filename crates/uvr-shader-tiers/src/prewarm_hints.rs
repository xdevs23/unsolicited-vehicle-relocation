// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, PixelFormat, PrimitiveTopology, ShaderStage,
    ShaderTelemetryConsumer, ShaderTouchEvent,
};
use uvr_profile_core::{
    HintBatch, HostHeadroom, Observation, ProfileActuator, ProfileHint, ProfileObserver,
    ProfileObserverConsumer, ProfileStream,
};
use uvr_runtime_core::{TelemetryConsumer, TelemetrySink};

use crate::cache_types::PipelineCacheKind;
use crate::keys::{compute_pipeline_key_for_digest, graphics_pipeline_key_for_digest};
use crate::resolver::Tier1PipelineResolver;
use crate::worker::CompileKey;

pub const SHADER_PIPELINE_STREAM_NAME: &str = "shader-pipeline";

pub const SHADER_PIPELINE_STREAM: ProfileStream = ProfileStream {
    name: SHADER_PIPELINE_STREAM_NAME,
    locator_version: 1,
};

const PREDICTED_RANK_HIGH_BIT: u64 = 1u64 << 63;
const PREDICTED_RANK_SCORE_MASK: u64 = PREDICTED_RANK_HIGH_BIT - 1;
const SHADER_STALL_COST_NS: u64 = 1_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShaderPipelineLocator {
    pub(crate) pipeline_digest: [u8; 32],
    pub(crate) topology_tag: (u8, u8),
    pub(crate) index_format_tag: u16,
    pub(crate) dsv_format_tag: u16,
    pub(crate) vertex_strides: Vec<u32>,
    pub(crate) rtv_format_tags: Vec<u16>,
    pub(crate) stages: Vec<(u8, [u8; 32])>,
}

#[must_use]
pub(crate) fn encode_shader_pipeline_locator(loc: &ShaderPipelineLocator) -> Option<Box<[u8]>> {
    let stride_count = u16::try_from(loc.vertex_strides.len()).ok()?;
    let rtv_count = u16::try_from(loc.rtv_format_tags.len()).ok()?;
    let stage_count = u8::try_from(loc.stages.len()).ok()?;
    let cap = 32
        + 2
        + 2
        + 2
        + 2
        + usize::from(stride_count) * 4
        + 2
        + usize::from(rtv_count) * 2
        + 1
        + usize::from(stage_count) * 33;
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&loc.pipeline_digest);
    out.push(loc.topology_tag.0);
    out.push(loc.topology_tag.1);
    out.extend_from_slice(&loc.index_format_tag.to_le_bytes());
    out.extend_from_slice(&loc.dsv_format_tag.to_le_bytes());
    out.extend_from_slice(&stride_count.to_le_bytes());
    for &stride in &loc.vertex_strides {
        out.extend_from_slice(&stride.to_le_bytes());
    }
    out.extend_from_slice(&rtv_count.to_le_bytes());
    for &fmt in &loc.rtv_format_tags {
        out.extend_from_slice(&fmt.to_le_bytes());
    }
    out.push(stage_count);
    for &(rank, digest) in &loc.stages {
        out.push(rank);
        out.extend_from_slice(&digest);
    }
    Some(out.into_boxed_slice())
}

#[must_use]
pub(crate) fn decode_shader_pipeline_locator(bytes: &[u8]) -> Option<ShaderPipelineLocator> {
    let mut pos = 0usize;
    let read_exact = |pos: &mut usize, n: usize| -> Option<&[u8]> {
        let end = pos.checked_add(n)?;
        let slice = bytes.get(*pos..end)?;
        *pos = end;
        Some(slice)
    };
    let pipeline_digest: [u8; 32] = read_exact(&mut pos, 32)?.try_into().ok()?;
    let topo = read_exact(&mut pos, 2)?;
    let topology_tag = (topo[0], topo[1]);
    let index_format_tag = u16::from_le_bytes(read_exact(&mut pos, 2)?.try_into().ok()?);
    let dsv_format_tag = u16::from_le_bytes(read_exact(&mut pos, 2)?.try_into().ok()?);
    let stride_count = usize::from(u16::from_le_bytes(
        read_exact(&mut pos, 2)?.try_into().ok()?,
    ));
    if bytes.len().saturating_sub(pos) < stride_count.saturating_mul(4) {
        return None;
    }
    let mut vertex_strides = Vec::with_capacity(stride_count);
    for _ in 0..stride_count {
        vertex_strides.push(u32::from_le_bytes(
            read_exact(&mut pos, 4)?.try_into().ok()?,
        ));
    }
    let rtv_count = usize::from(u16::from_le_bytes(
        read_exact(&mut pos, 2)?.try_into().ok()?,
    ));
    if bytes.len().saturating_sub(pos) < rtv_count.saturating_mul(2) {
        return None;
    }
    let mut rtv_format_tags = Vec::with_capacity(rtv_count);
    for _ in 0..rtv_count {
        rtv_format_tags.push(u16::from_le_bytes(
            read_exact(&mut pos, 2)?.try_into().ok()?,
        ));
    }
    let stage_count = usize::from(read_exact(&mut pos, 1)?[0]);
    if bytes.len().saturating_sub(pos) != stage_count.saturating_mul(33) {
        return None;
    }
    let mut stages = Vec::with_capacity(stage_count);
    for _ in 0..stage_count {
        let rank = read_exact(&mut pos, 1)?[0];
        let digest: [u8; 32] = read_exact(&mut pos, 32)?.try_into().ok()?;
        stages.push((rank, digest));
    }
    Some(ShaderPipelineLocator {
        pipeline_digest,
        topology_tag,
        index_format_tag,
        dsv_format_tag,
        vertex_strides,
        rtv_format_tags,
        stages,
    })
}

#[must_use]
pub(crate) fn shader_touch_to_observation(event: &ShaderTouchEvent) -> Option<Observation> {
    let rtv_format_tags: Vec<u16> = event
        .variant_key
        .bound_rtv_formats
        .iter()
        .map(|fmt| fmt.tag())
        .collect();
    let stages: Vec<(u8, [u8; 32])> = event
        .stage_digests
        .iter()
        .map(|(stage, digest)| (stage.rank(), *digest.as_bytes()))
        .collect();
    let loc = ShaderPipelineLocator {
        pipeline_digest: *event.pipeline_digest.as_bytes(),
        topology_tag: event.variant_key.primitive_topology.tag(),
        index_format_tag: event.variant_key.index_format.tag(),
        dsv_format_tag: event.variant_key.bound_dsv_format.tag(),
        vertex_strides: event.variant_key.vertex_strides.clone(),
        rtv_format_tags,
        stages,
    };
    let locator_bytes = encode_shader_pipeline_locator(&loc)?;
    let mut key_hasher = blake3::Hasher::new();
    let h = key_hasher
        .update(b"uvr-shader-obs-v1")
        .update(&locator_bytes);
    let digest = h.finalize();
    let b = digest.as_bytes();
    let key = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    Some(Observation {
        stream: SHADER_PIPELINE_STREAM,
        key,
        locator: Some(locator_bytes),
        at_ns: 0,
        stall_cost_ns: SHADER_STALL_COST_NS,
        work_bytes: 0,
    })
}

#[must_use]
pub(crate) fn headroom_allows_shader_boost(headroom: HostHeadroom) -> bool {
    headroom.idle_cores >= 1 && !headroom.mem_psi_elevated
}

#[must_use]
pub(crate) fn score_to_boost_rank(score: u64) -> u64 {
    PREDICTED_RANK_HIGH_BIT | score.min(PREDICTED_RANK_SCORE_MASK)
}

fn decode_variant_key(loc: &ShaderPipelineLocator) -> Option<DrawVariantKey> {
    let primitive_topology = PrimitiveTopology::from_tag(loc.topology_tag.0, loc.topology_tag.1)?;
    let index_format = PixelFormat::from_tag(loc.index_format_tag)?;
    let bound_dsv_format = PixelFormat::from_tag(loc.dsv_format_tag)?;
    let mut bound_rtv_formats = Vec::with_capacity(loc.rtv_format_tags.len());
    for &tag in &loc.rtv_format_tags {
        bound_rtv_formats.push(PixelFormat::from_tag(tag)?);
    }
    Some(DrawVariantKey {
        primitive_topology,
        vertex_strides: loc.vertex_strides.clone(),
        index_format,
        bound_rtv_formats,
        bound_dsv_format,
    })
}

pub(crate) struct DecodedHintBoosts {
    pub(crate) key_boosts: Vec<(CompileKey, u64)>,
    pub(crate) digest_boosts: Vec<(ContentDigest, u64)>,
}

pub(crate) fn decode_hint_boosts(hints: &[ProfileHint]) -> DecodedHintBoosts {
    let mut key_boosts = Vec::with_capacity(hints.len());
    let mut digest_boosts = Vec::with_capacity(hints.len());
    for hint in hints {
        let Some(loc) = decode_shader_pipeline_locator(&hint.locator) else {
            continue;
        };
        let rank = score_to_boost_rank(hint.score);
        let pipeline_digest = ContentDigest::from_bytes(loc.pipeline_digest);
        digest_boosts.push((pipeline_digest, rank));

        let mut found_compute = false;
        for &(stage_rank, stage_bytes) in &loc.stages {
            if ShaderStage::from_rank(stage_rank) == Some(ShaderStage::Compute) {
                let cs_digest = ContentDigest::from_bytes(stage_bytes);
                let pipe_key = compute_pipeline_key_for_digest(pipeline_digest, cs_digest);
                key_boosts.push((
                    CompileKey::Pipeline(PipelineCacheKind::Compute, pipe_key),
                    rank,
                ));
                found_compute = true;
            }
        }
        if !found_compute
            && let Some(variant) = decode_variant_key(&loc)
            && let Ok(pipe_key) = graphics_pipeline_key_for_digest(pipeline_digest, &variant)
        {
            key_boosts.push((
                CompileKey::Pipeline(PipelineCacheKind::Graphics, pipe_key),
                rank,
            ));
        }
    }
    DecodedHintBoosts {
        key_boosts,
        digest_boosts,
    }
}

pub(crate) type CompileTelemetrySlot = Arc<ConsistentCell<Option<Arc<dyn TelemetrySink>>>>;

pub(crate) struct ShaderPrewarmHub {
    resolvers: ConsistentCell<Vec<Weak<Tier1PipelineResolver>>>,
    observer: ConsistentCell<Option<Arc<dyn ProfileObserver>>>,
    observer_attached: AtomicBool,
    telemetry: CompileTelemetrySlot,
}

impl ShaderPrewarmHub {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            resolvers: ConsistentCell::new(Vec::new()),
            observer: ConsistentCell::new(None),
            observer_attached: AtomicBool::new(false),
            telemetry: Arc::new(ConsistentCell::new(None)),
        }
    }

    pub(crate) fn register_resolver(&self, weak: Weak<Tier1PipelineResolver>) {
        if let Some(sink) = self.telemetry.read().as_ref().map(Arc::clone)
            && let Some(resolver) = weak.upgrade()
        {
            resolver.attach_telemetry(sink);
        }
        self.resolvers.modify(|current| {
            let mut next: Vec<Weak<Tier1PipelineResolver>> = current
                .iter()
                .filter(|handle| handle.upgrade().is_some())
                .cloned()
                .collect();
            next.push(weak);
            (next, ())
        });
    }

    fn prune_dead_resolvers(&self) {
        self.resolvers.modify(|current| {
            let next: Vec<Weak<Tier1PipelineResolver>> = current
                .iter()
                .filter(|handle| handle.upgrade().is_some())
                .cloned()
                .collect();
            (next, ())
        });
    }
}

impl TelemetryConsumer for ShaderPrewarmHub {
    fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        let attached = self.telemetry.modify(|current| match current {
            Some(existing) => (Some(Arc::clone(existing)), false),
            None => (Some(Arc::clone(&sink)), true),
        });
        if !attached {
            return;
        }
        for weak in self.resolvers.read().to_vec() {
            if let Some(resolver) = weak.upgrade() {
                resolver.attach_telemetry(Arc::clone(&sink));
            }
        }
    }
}

impl ProfileObserverConsumer for ShaderPrewarmHub {
    fn attach_profile_observer(&self, observer: Arc<dyn ProfileObserver>) {
        let attached = self.observer.modify(|current| match current {
            Some(existing) => (Some(Arc::clone(existing)), false),
            None => (Some(observer), true),
        });
        if attached {
            self.observer_attached.store(true, Ordering::Release);
        }
    }
}

impl ShaderTelemetryConsumer for ShaderPrewarmHub {
    fn record_shader_touch(&self, event: &ShaderTouchEvent) {
        if !self.observer_attached.load(Ordering::Relaxed) {
            return;
        }
        let Some(observer) = self.observer.read().as_ref().map(Arc::clone) else {
            return;
        };
        if let Some(obs) = shader_touch_to_observation(event) {
            observer.observe(obs);
        }
    }
}

impl ProfileActuator for ShaderPrewarmHub {
    fn stream(&self) -> ProfileStream {
        SHADER_PIPELINE_STREAM
    }

    fn accepts_headroom(&self, headroom: HostHeadroom) -> bool {
        headroom_allows_shader_boost(headroom)
    }

    fn apply(&self, hints: HintBatch) {
        if hints.hints.is_empty() || !headroom_allows_shader_boost(hints.headroom) {
            return;
        }
        let DecodedHintBoosts {
            key_boosts,
            digest_boosts,
        } = decode_hint_boosts(&hints.hints);
        if key_boosts.is_empty() && digest_boosts.is_empty() {
            return;
        }
        let handles = self.resolvers.read().to_vec();
        let mut saw_dead = false;
        for weak in handles {
            let Some(resolver) = weak.upgrade() else {
                saw_dead = true;
                continue;
            };
            if !key_boosts.is_empty() && resolver.worker.boost_ranks(key_boosts.clone()).is_err() {
                saw_dead = true;
                continue;
            }
            if !digest_boosts.is_empty()
                && resolver
                    .worker
                    .boost_pipeline_digests(digest_boosts.clone())
                    .is_err()
            {
                saw_dead = true;
            }
        }
        if saw_dead {
            self.prune_dead_resolvers();
        }
    }
}
