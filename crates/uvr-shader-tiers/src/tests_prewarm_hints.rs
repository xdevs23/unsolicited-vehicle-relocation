// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroUsize;
use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{
    ContentDigest, DrawSequence, DrawVariantKey, GraphicsDevice, PipelineKind,
    PipelineResolverConfig, PipelineStageMask, PixelFormat, PrimitiveTopology, ShaderStage,
    ShaderTelemetryConsumer, ShaderTelemetryConsumerSlot, ShaderTouchEvent, StageBytecodeRef,
};
use uvr_profile_core::{
    HintBatch, HostHeadroom, Observation, ProfileActuator, ProfileActuatorSlot, ProfileHint,
    ProfileObserver, ProfileObserverConsumer, ProfileObserverConsumerSlot,
};
use uvr_registry_core::LayerStore;

use crate::cache_types::PipelineCacheKind;
use crate::keys::{compute_pipeline_key_for_digest, graphics_pipeline_key_for_digest};
use crate::prewarm_hints::{
    SHADER_PIPELINE_STREAM, ShaderPipelineLocator, ShaderPrewarmHub,
    decode_shader_pipeline_locator, encode_shader_pipeline_locator,
};
use crate::register;
use crate::registration_backlog::{RegistrationBacklog, RegistrationEntry, RegistrationTier};
use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{build_tools, make_graphics_desc, owned_stages};
use crate::tests_mock::MockDevice;
use crate::worker::{CompileJob, CompileKey, CompilePriority, CompileWorkerPool, HeadroomRegime};

fn open_headroom() -> HostHeadroom {
    HostHeadroom {
        idle_cores: 2,
        cpu_psi_elevated: false,
        io_psi_elevated: false,
        mem_psi_elevated: false,
        mem_available_bytes: 4 * 1024 * 1024 * 1024,
    }
}

fn make_order_job(
    order: &Arc<ConsistentCell<Vec<u8>>>,
    key: CompileKey,
    pipeline_digest: Option<ContentDigest>,
    priority: CompilePriority,
    tag: u8,
    rank: u64,
) -> CompileJob {
    let log = Arc::clone(order);
    CompileJob {
        key,
        pipeline_digest,
        priority,
        secondary_rank: rank,
        tertiary_rank: 0,
        tier2_key: None,
        counts_as_prewarm_pipeline: priority == CompilePriority::ObservedPrewarm,
        estimated_cost: None,
        work: Box::new(move || {
            log.modify(|cur| {
                let mut next = cur.clone();
                next.push(tag);
                (next, ())
            });
            None
        }),
    }
}

struct RecordingObserver {
    events: ConsistentCell<Vec<Observation>>,
}

impl RecordingObserver {
    fn new() -> Self {
        Self {
            events: ConsistentCell::new(Vec::new()),
        }
    }

    fn snapshot(&self) -> Vec<Observation> {
        self.events.read().to_vec()
    }
}

impl ProfileObserver for RecordingObserver {
    fn observe(&self, obs: Observation) {
        self.events.modify(|cur| {
            let mut next = cur.clone();
            next.push(obs);
            (next, ())
        });
    }
}

#[test]
fn boost_ranks_and_pipeline_digests_promote_pending_pipeline_and_pso_stages_jobs() {
    let (device, _) = MockDevice::new(true);
    let pool = match CompileWorkerPool::spawn_with_workers(
        device as Arc<dyn GraphicsDevice>,
        NonZeroUsize::MIN,
    ) {
        Ok(p) => p,
        Err(err) => panic!("spawn_with_workers failed: {err}"),
    };
    assert!(pool.set_regime(HeadroomRegime::Tight).is_ok());

    let order = Arc::new(ConsistentCell::new(Vec::<u8>::new()));
    let key_a = CompileKey::Pipeline(
        PipelineCacheKind::Compute,
        ContentDigest::from_bytes([0x11; 32]),
    );
    let key_b = CompileKey::Pipeline(
        PipelineCacheKind::Compute,
        ContentDigest::from_bytes([0x22; 32]),
    );
    let key_c = CompileKey::Pipeline(
        PipelineCacheKind::Compute,
        ContentDigest::from_bytes([0x33; 32]),
    );
    let stage_a = CompileKey::PsoStages(ContentDigest::from_bytes([0x41; 32]));
    let stage_b = CompileKey::PsoStages(ContentDigest::from_bytes([0x42; 32]));
    let pso_digest_a = ContentDigest::from_bytes([0x51; 32]);
    let pso_digest_b = ContentDigest::from_bytes([0x52; 32]);

    assert!(
        pool.enqueue(make_order_job(
            &order,
            key_a,
            None,
            CompilePriority::ObservedPrewarm,
            1,
            100,
        ))
        .is_ok()
    );
    assert!(
        pool.enqueue(make_order_job(
            &order,
            key_b,
            None,
            CompilePriority::ObservedPrewarm,
            2,
            90,
        ))
        .is_ok()
    );
    assert!(
        pool.enqueue(make_order_job(
            &order,
            key_c,
            None,
            CompilePriority::ObservedPrewarm,
            3,
            80,
        ))
        .is_ok()
    );
    assert!(
        pool.enqueue(make_order_job(
            &order,
            stage_a,
            Some(pso_digest_a),
            CompilePriority::PsoRegistrationWarm,
            10,
            10,
        ))
        .is_ok()
    );
    assert!(
        pool.enqueue(make_order_job(
            &order,
            stage_b,
            Some(pso_digest_b),
            CompilePriority::PsoRegistrationWarm,
            20,
            5,
        ))
        .is_ok()
    );

    assert!(pool.boost_ranks(vec![(key_c, 1_000)]).is_ok());
    assert!(
        pool.boost_pipeline_digests(vec![(pso_digest_b, 2_000)])
            .is_ok()
    );
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    assert!(pool.flush_and_drain().is_ok());

    assert_eq!(order.read().to_vec(), vec![3, 1, 2, 20, 10]);
}

#[test]
fn registration_backlog_o1_promote_keys_and_digests_preserve_order_and_cancel() {
    let mut backlog = RegistrationBacklog::default();

    let make_entry = |tag: u8, tier: RegistrationTier| {
        let d_a = ContentDigest::from_bytes([tag; 32]);
        let d_b = ContentDigest::from_bytes([tag.wrapping_add(1); 32]);
        let mut desc = make_graphics_desc(tag, false, d_a, d_b);
        desc.pipeline_digest = ContentDigest::from_bytes([tag.wrapping_add(0x80); 32]);
        desc.kind = match tier {
            RegistrationTier::Compute => PipelineKind::Compute,
            RegistrationTier::Mesh => PipelineKind::Mesh,
            RegistrationTier::Graphics => PipelineKind::Graphics,
        };
        desc.stages = PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT;
        let stages = owned_stages(&[StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: d_a,
            bytes: &[1, tag],
        }]);
        let key = match tier {
            RegistrationTier::Compute => CompileKey::Pipeline(PipelineCacheKind::Compute, d_a),
            RegistrationTier::Mesh | RegistrationTier::Graphics => CompileKey::PsoStages(d_a),
        };
        RegistrationEntry {
            key,
            tier,
            desc: Arc::new(desc),
            stages,
            estimated_cost: None,
        }
    };

    let c1 = make_entry(1, RegistrationTier::Compute);
    let c2 = make_entry(2, RegistrationTier::Compute);
    let c3 = make_entry(3, RegistrationTier::Compute);
    let c2_key = c2.key;
    let c3_key = c3.key;
    assert!(backlog.push(c1));
    assert!(backlog.push(c2));
    assert!(backlog.push(c3));

    let g1 = make_entry(10, RegistrationTier::Graphics);
    let g2 = make_entry(11, RegistrationTier::Graphics);
    let g3 = make_entry(12, RegistrationTier::Graphics);
    let g2_digest = g2.desc.pipeline_digest;
    let g3_digest = g3.desc.pipeline_digest;
    let g2_key = g2.key;
    assert!(backlog.push(g1));
    assert!(backlog.push(g2));
    assert!(backlog.push(g3));

    backlog.promote_keys(&[c3_key, c2_key]);
    backlog.promote_pipeline_digests(&[g2_digest, g3_digest]);
    assert_eq!(backlog.cancel(g2_key), Some(RegistrationTier::Graphics));

    assert_eq!(
        backlog
            .pop_for_priority(CompilePriority::PsoRegistrationWarm)
            .map(|e| e.key),
        Some(c3_key)
    );
    assert_eq!(
        backlog
            .pop_for_priority(CompilePriority::PsoRegistrationWarm)
            .map(|e| e.key),
        Some(c2_key)
    );
    assert_eq!(
        backlog
            .pop_for_priority(CompilePriority::SpeculativeGraphicsStageWarm)
            .map(|e| e.desc.pipeline_digest),
        Some(g3_digest)
    );
}

#[test]
fn prewarm_hub_registers_slots_forwards_telemetry_and_rejects_oversized_locator() {
    let mut store = LayerStore::new();
    register(&mut store);
    assert_eq!(store.all::<ProfileActuatorSlot>().map(|v| v.len()), Ok(1));
    assert_eq!(
        store.all::<ProfileObserverConsumerSlot>().map(|v| v.len()),
        Ok(1)
    );
    assert_eq!(
        store.all::<ShaderTelemetryConsumerSlot>().map(|v| v.len()),
        Ok(1)
    );

    let oversized = ShaderPipelineLocator {
        pipeline_digest: [0xEE; 32],
        topology_tag: (3, 0),
        index_format_tag: 1,
        dsv_format_tag: 1,
        vertex_strides: Vec::new(),
        rtv_format_tags: Vec::new(),
        stages: vec![(0, [0x01; 32]); 256],
    };
    assert_eq!(encode_shader_pipeline_locator(&oversized), None);

    let hub = ShaderPrewarmHub::new();
    assert_eq!(hub.stream(), SHADER_PIPELINE_STREAM);
    let touch = ShaderTouchEvent {
        pipeline_digest: ContentDigest::from_bytes([0x5A; 32]),
        variant_key: DrawVariantKey {
            primitive_topology: PrimitiveTopology::TriangleList,
            vertex_strides: vec![32],
            index_format: PixelFormat::R16Uint,
            bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
            bound_dsv_format: PixelFormat::D32Float,
        },
        stages: PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT,
        stage_digests: vec![
            (ShaderStage::Vertex, ContentDigest::from_bytes([0x5B; 32])),
            (ShaderStage::Fragment, ContentDigest::from_bytes([0x5C; 32])),
        ],
        draw_sequence: DrawSequence::default(),
    };
    hub.record_shader_touch(&touch);
    let recorder = Arc::new(RecordingObserver::new());
    hub.attach_profile_observer(Arc::clone(&recorder) as Arc<dyn ProfileObserver>);
    hub.record_shader_touch(&touch);
    let events = recorder.snapshot();
    assert_eq!(events.len(), 1);
    assert!(
        events[0]
            .locator
            .as_deref()
            .and_then(decode_shader_pipeline_locator)
            .is_some_and(|loc| loc.pipeline_digest == [0x5A; 32])
    );
}

fn make_signaling_order_job(
    order: &Arc<ConsistentCell<Vec<u8>>>,
    key: CompileKey,
    pipeline_digest: Option<ContentDigest>,
    priority: CompilePriority,
    tag: u8,
    rank: u64,
    done_tx: uvr_actor::ReplySender<()>,
) -> CompileJob {
    let log = Arc::clone(order);
    CompileJob {
        key,
        pipeline_digest,
        priority,
        secondary_rank: rank,
        tertiary_rank: 0,
        tier2_key: None,
        counts_as_prewarm_pipeline: false,
        estimated_cost: None,
        work: Box::new(move || {
            log.modify(|cur| {
                let mut next = cur.clone();
                next.push(tag);
                (next, ())
            });
            done_tx.send(());
            None
        }),
    }
}

fn build_graphics_hint(pipe_digest: ContentDigest, variant: &DrawVariantKey) -> ProfileHint {
    let loc = ShaderPipelineLocator {
        pipeline_digest: *pipe_digest.as_bytes(),
        topology_tag: variant.primitive_topology.tag(),
        index_format_tag: variant.index_format.tag(),
        dsv_format_tag: variant.bound_dsv_format.tag(),
        vertex_strides: variant.vertex_strides.clone(),
        rtv_format_tags: variant.bound_rtv_formats.iter().map(|f| f.tag()).collect(),
        stages: vec![(ShaderStage::Vertex.rank(), [0xCC; 32])],
    };
    let Some(locator_bytes) = encode_shader_pipeline_locator(&loc) else {
        panic!("expected valid shader locator");
    };
    ProfileHint {
        key: 77,
        locator: locator_bytes,
        score: 5000,
        lead_ns: 10_000,
    }
}

#[test]
fn prewarm_hub_boosts_decoded_compute_and_graphics_hints_under_open_headroom() {
    let (device, _) = MockDevice::new(true);
    let (tools, _counters) = build_tools();
    let resolver = match Tier1PipelineResolver::new(
        device as Arc<dyn GraphicsDevice>,
        Arc::new(tools),
        &PipelineResolverConfig {
            enable_tier2: false,
            cache_dir: None,
            async_graphics_compile: false,
        },
    ) {
        Ok(r) => Arc::new(r),
        Err(err) => panic!("Tier1PipelineResolver::new failed: {err}"),
    };
    let pool = &resolver.worker;
    assert!(pool.set_regime(HeadroomRegime::Tight).is_ok());

    let hub = ShaderPrewarmHub::new();
    hub.register_resolver(Arc::downgrade(&resolver));

    let pipe_digest_a = ContentDigest::from_bytes([0xA1; 32]);
    let cs_digest_a = ContentDigest::from_bytes([0xB1; 32]);
    let key_a = CompileKey::Pipeline(
        PipelineCacheKind::Compute,
        compute_pipeline_key_for_digest(pipe_digest_a, cs_digest_a),
    );

    let pipe_digest_b = ContentDigest::from_bytes([0xA2; 32]);
    let variant_b = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        vertex_strides: vec![16],
        index_format: PixelFormat::R16Uint,
        bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
        bound_dsv_format: PixelFormat::D32Float,
    };
    let gfx_key_b = match graphics_pipeline_key_for_digest(pipe_digest_b, &variant_b) {
        Ok(k) => CompileKey::Pipeline(PipelineCacheKind::Graphics, k),
        Err(err) => panic!("graphics_pipeline_key_for_digest failed: {err}"),
    };

    let order = Arc::new(ConsistentCell::new(Vec::<u8>::new()));
    let (done_b_tx, done_b_rx) = uvr_actor::reply_channel();
    assert!(
        pool.enqueue(make_order_job(
            &order,
            key_a,
            Some(pipe_digest_a),
            CompilePriority::ObservedPrewarm,
            1,
            (u64::MAX >> 1) - 1,
        ))
        .is_ok()
    );
    assert!(
        pool.enqueue(make_signaling_order_job(
            &order,
            gfx_key_b,
            Some(pipe_digest_b),
            CompilePriority::ObservedPrewarm,
            2,
            (u64::MAX >> 1) - 2,
            done_b_tx,
        ))
        .is_ok()
    );

    let hint_b = build_graphics_hint(pipe_digest_b, &variant_b);
    let tight = HostHeadroom {
        mem_psi_elevated: true,
        ..open_headroom()
    };
    hub.apply(HintBatch {
        hints: vec![hint_b.clone()],
        headroom: tight,
    });
    hub.apply(HintBatch {
        hints: vec![hint_b],
        headroom: open_headroom(),
    });
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    assert!(done_b_rx.recv().is_ok());
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(order.read().to_vec(), vec![2, 1]);
}
