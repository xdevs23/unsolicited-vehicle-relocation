// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::{
    Actor, ActorHandle, ConsistentCell, Flow, Intake, ReplySender, reply_channel, spawn,
};
use uvr_gfx_core::{
    ContentDigest, GpuFeatureFlags, PipelineKind, PipelineResolver, PipelineResolverConfig,
    PipelineStageMask, PipelineStateDescriptor, ShaderStage, StageBytecodeOwned, StageBytecodeRef,
};
use uvr_shader_core::{
    FragmentOutputTypes, IrModule, LoweringProfile, ShaderError, SpirvBinary, SpirvEmitter,
};

use crate::cache_types::PipelineCacheKind;
use crate::keys::{compute_pipeline_key, pso_stage_set_key, stage_cache_key};
use crate::registration_backlog::{RegistrationBacklog, RegistrationEntry, RegistrationTier};
use crate::resolver::Tier1PipelineResolver;
use crate::tests_boot_prewarm::while_workers_fenced;
use crate::tests_fixtures::{
    SampleGraphicsInput, TempCacheDir, build_tools, gpl_features, make_graphics_desc, owned_stages,
    sample_compute_input, sample_identity,
};
use crate::tests_mock::MockDevice;
use crate::tests_prewarm::resolver_stats;
use crate::worker::{CompileKey, CompilePriority, HeadroomRegime};

fn digest_of(bytes: &[u8]) -> ContentDigest {
    ContentDigest::from_bytes(*blake3::hash(bytes).as_bytes())
}

fn make_mesh_registration(tag: u16) -> (Arc<PipelineStateDescriptor>, Vec<StageBytecodeOwned>) {
    let ms_bytes = [5u8, (tag & 0xFF) as u8, ((tag >> 8) & 0xFF) as u8];
    let fs_bytes = [2u8, 0x41, (tag & 0xFF) as u8];
    let ms_digest = digest_of(&ms_bytes);
    let fs_digest = digest_of(&fs_bytes);
    let mut desc = make_graphics_desc((tag & 0xFF) as u8, false, ms_digest, fs_digest);
    desc.kind = PipelineKind::Mesh;
    desc.stages = PipelineStageMask::MESH | PipelineStageMask::FRAGMENT;
    desc.stage_digests = vec![
        (ShaderStage::Mesh, ms_digest),
        (ShaderStage::Fragment, fs_digest),
    ];
    let mut pso_bytes = [0u8; 32];
    pso_bytes[0..2].copy_from_slice(&tag.to_le_bytes());
    pso_bytes[2] = 0x55;
    desc.pipeline_digest = ContentDigest::from_bytes(pso_bytes);
    let stages = owned_stages(&[
        StageBytecodeRef {
            stage: ShaderStage::Mesh,
            digest: ms_digest,
            bytes: &ms_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ]);
    (Arc::new(desc), stages)
}

fn make_unique_graphics_registration(
    tag: u16,
    shared_stage_id: u16,
) -> (Arc<PipelineStateDescriptor>, Vec<StageBytecodeOwned>) {
    let vs_bytes = [
        1u8,
        (shared_stage_id & 0xFF) as u8,
        ((shared_stage_id >> 8) & 0xFF) as u8,
    ];
    let fs_bytes = [
        2u8,
        (shared_stage_id & 0xFF) as u8,
        ((shared_stage_id >> 8) & 0xFF) as u8,
    ];
    let vs_digest = digest_of(&vs_bytes);
    let fs_digest = digest_of(&fs_bytes);
    let mut desc = make_graphics_desc((tag & 0xFF) as u8, false, vs_digest, fs_digest);
    let mut pso_bytes = [0u8; 32];
    pso_bytes[0..2].copy_from_slice(&tag.to_le_bytes());
    pso_bytes[2] = 0x77;
    desc.pipeline_digest = ContentDigest::from_bytes(pso_bytes);
    let stages = owned_stages(&[
        StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: vs_digest,
            bytes: &vs_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ]);
    (Arc::new(desc), stages)
}

struct EmitTargetActor {
    target_count: usize,
    seen: usize,
    waiter: Option<ReplySender<()>>,
}

impl Actor for EmitTargetActor {
    type Message = ();

    fn handle(&mut self, (): ()) -> Flow {
        self.seen = self.seen.saturating_add(1);
        if self.seen >= self.target_count
            && let Some(tx) = self.waiter.take()
        {
            tx.send(());
        }
        Flow::Continue
    }
}

struct StageOrderEmitter {
    order: ConsistentCell<Vec<ShaderStage>>,
    emits: Arc<AtomicUsize>,
    notify: ActorHandle<()>,
}

impl SpirvEmitter for StageOrderEmitter {
    fn emit_with_profile(
        &self,
        module: &IrModule,
        _: &LoweringProfile,
    ) -> Result<SpirvBinary, ShaderError> {
        self.order.modify(|cur| {
            let mut next = cur.clone();
            next.push(module.stage);
            (next, ())
        });
        assert!(self.emits.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        assert!(self.notify.tell(()).is_ok());
        Ok(SpirvBinary {
            stage: module.stage,
            words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
            image_component_types: BTreeMap::new(),
            image_view_kinds: BTreeMap::new(),
        })
    }
}

fn spawn_emit_waiter(target_count: usize) -> (ActorHandle<()>, uvr_actor::ReplyReceiver<()>) {
    let (tx, rx) = reply_channel();
    let actor = spawn(
        "test-backlog-emit-notify",
        Intake::unbounded(),
        EmitTargetActor {
            target_count,
            seen: 0,
            waiter: Some(tx),
        },
    )
    .unwrap_or_else(|err| panic!("spawn emit waiter failed: {err}"));
    (actor, rx)
}

fn stage_set_digest(
    desc: &PipelineStateDescriptor,
    stages: &[StageBytecodeOwned],
) -> ContentDigest {
    pso_stage_set_key(
        desc.root_argument_layout.as_ref(),
        desc.blend.uses_dual_src_blend(),
        FragmentOutputTypes::from_pixel_formats(&desc.color_formats),
        stages.iter().map(|s| (s.stage, s.digest)),
    )
    .unwrap_or_else(|err| panic!("pso_stage_set_key failed: {err}"))
}

#[test]
fn backlog_retains_500_plus_psos_dedups_stage_sets_and_orders_tiers() {
    let mut backlog = RegistrationBacklog::default();
    let mut accepted = 0usize;
    for idx in 0u16..512 {
        let shared_id = idx % 128;
        let (desc, stages) = make_unique_graphics_registration(idx, shared_id);
        let stage_set = stage_set_digest(&desc, &stages);
        if backlog.push(RegistrationEntry {
            key: CompileKey::PsoStages(stage_set),
            tier: RegistrationTier::Graphics,
            desc,
            stages,
        }) {
            accepted += 1;
        }
    }
    assert_eq!(accepted, 128);

    for idx in 0u16..4 {
        let (desc, stages) = make_mesh_registration(idx);
        let stage_set = stage_set_digest(&desc, &stages);
        assert!(backlog.push(RegistrationEntry {
            key: CompileKey::PsoStages(stage_set),
            tier: RegistrationTier::Mesh,
            desc,
            stages,
        }));
    }

    let _cs = push_compute_backlog(&mut backlog, 0x21);

    let first_compute = backlog.pop_for_priority(CompilePriority::PsoRegistrationWarm);
    assert_eq!(
        first_compute.map(|e| e.tier),
        Some(RegistrationTier::Compute)
    );
    assert!(
        backlog
            .pop_for_priority(CompilePriority::PsoRegistrationWarm)
            .is_none()
    );

    let mut popped_tiers = Vec::new();
    while let Some(entry) = backlog.pop_for_priority(CompilePriority::SpeculativeGraphicsStageWarm)
    {
        popped_tiers.push(entry.tier);
    }
    assert_eq!(popped_tiers.len(), 132);
    assert!(
        popped_tiers[..4]
            .iter()
            .all(|&t| t == RegistrationTier::Mesh)
    );
    assert!(
        popped_tiers[4..]
            .iter()
            .all(|&t| t == RegistrationTier::Graphics)
    );
    assert!(backlog.is_empty());
}

#[test]
fn resolver_dispatches_compute_mesh_graphics_in_order_and_yields_on_tight() {
    let id = sample_identity(0xE9, 1);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: true,
    };
    let (dev, _) = MockDevice::with_identity(gpl_features() | GpuFeatureFlags::MESH_SHADERS, id);
    let (mut tools, _) = build_tools();
    let order = ConsistentCell::new(Vec::<ShaderStage>::new());
    let emits = Arc::new(AtomicUsize::new(0));
    let (notify, done_rx) = spawn_emit_waiter(5);
    tools.emitter = Box::new(StageOrderEmitter {
        order: order.clone(),
        emits: Arc::clone(&emits),
        notify,
    });
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };
    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Tight)
            .is_ok()
    );

    let (gfx_desc, gfx_stages) = make_unique_graphics_registration(10, 10);
    let (mesh_desc, mesh_stages) = make_mesh_registration(11);
    let (cs_desc2, cs_bytes2, cs_digest2) = sample_compute_input(0x22);
    resolver.hint_pipeline_registered(&gfx_desc, &gfx_stages);
    resolver.hint_pipeline_registered(&mesh_desc, &mesh_stages);
    resolver.hint_pipeline_registered(
        &Arc::new(cs_desc2),
        &owned_stages(&[StageBytecodeRef {
            stage: ShaderStage::Compute,
            digest: cs_digest2,
            bytes: &cs_bytes2,
        }]),
    );

    while_workers_fenced(&resolver.worker, 1, 0xD0, || {
        assert_eq!(emits.load(Ordering::SeqCst), 0);
    });

    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    assert_eq!(done_rx.recv(), Ok(()));
    assert!(resolver.flush_and_persist_cache().is_ok());

    let observed_order = order.read().clone();
    assert_eq!(observed_order.len(), 5);
    assert_eq!(observed_order[0], ShaderStage::Compute);
    assert_eq!(observed_order[1], ShaderStage::Mesh);
    assert_eq!(observed_order[2], ShaderStage::Fragment);
    assert_eq!(observed_order[3], ShaderStage::Vertex);
    assert_eq!(observed_order[4], ShaderStage::Fragment);
}

#[test]
fn cancel_key_removes_pending_compute_backlog_entry_and_updates_prewarm_queued() {
    let id = sample_identity(0xE9, 3);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: true,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let (tools, counts) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };
    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Tight)
            .is_ok()
    );

    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(0x33);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };
    let cs_key = compute_pipeline_key(&cs_desc, cs_digest);
    resolver.hint_pipeline_registered(&Arc::new(cs_desc.clone()), &owned_stages(&[cs_stage]));
    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Tight)
            .is_ok()
    );
    assert_eq!(resolver_stats(&resolver).prewarm_queued, 1);

    let pipeline = match resolver.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("resolve_compute failed: {err}"),
    };
    assert!(!pipeline.cache_hit);
    assert!(resolver.flush_and_persist_cache().is_ok());
    assert_eq!(counters.snapshot().compute_created, 1);
    assert_eq!(counts.emits.load(Ordering::SeqCst), 1);
    assert_eq!(resolver_stats(&resolver).prewarm_queued, 0);
    assert_eq!(resolver_stats(&resolver).prewarm_completed, 0);
    assert_eq!(
        resolver
            .worker
            .cancel_key(CompileKey::Pipeline(PipelineCacheKind::Compute, cs_key)),
        Ok(())
    );
}

#[test]
fn background_registration_warm_skips_lifted_ram_and_persists_stages_for_zero_lift_cold_start() {
    let temp = TempCacheDir::new("prewarm_disk_stage_zero_lift");
    let id = sample_identity(0xE9, 2);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: true,
    };
    let gfx = SampleGraphicsInput::new(0x5A);
    let stages = gfx.stages();

    let (warm_dev, _) = MockDevice::with_identity(gpl_features(), id);
    let (mut warm_tools, warm_counts) = build_tools();
    let order = ConsistentCell::new(Vec::<ShaderStage>::new());
    let emits = Arc::new(AtomicUsize::new(0));
    let (notify, done_rx) = spawn_emit_waiter(2);
    warm_tools.emitter = Box::new(StageOrderEmitter {
        order,
        emits: Arc::clone(&emits),
        notify,
    });
    let warm = match Tier1PipelineResolver::new(warm_dev, Arc::new(warm_tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("warm resolver failed: {err}"),
    };
    assert!(
        warm.apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    warm.hint_pipeline_registered(&Arc::new(gfx.desc.clone()), &owned_stages(&stages));
    assert_eq!(done_rx.recv(), Ok(()));
    assert!(warm.flush_and_persist_cache().is_ok());
    assert_eq!(warm_counts.lifts.load(Ordering::SeqCst), 2);
    assert_eq!(emits.load(Ordering::SeqCst), 2);
    for stage in &stages {
        let skey = match stage_cache_key(
            stage.stage,
            stage.digest,
            gfx.desc.root_argument_layout.as_ref(),
        ) {
            Ok(k) => k,
            Err(err) => panic!("stage_cache_key failed: {err}"),
        };
        assert!(matches!(warm.cache.get_lifted_stage(skey), Ok(None)));
    }
    drop(warm);

    let (fresh_dev, fresh_counters) = MockDevice::with_identity(gpl_features(), id);
    let (fresh_tools, fresh_counts) = build_tools();
    let fresh = match Tier1PipelineResolver::new(fresh_dev, Arc::new(fresh_tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("fresh resolver failed: {err}"),
    };
    let resolved = match fresh.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve_graphics failed: {err}"),
    };
    assert!(!resolved.cache_hit);
    assert_eq!(fresh_counts.lifts.load(Ordering::SeqCst), 0);
    assert_eq!(fresh_counts.emits.load(Ordering::SeqCst), 0);
    assert_eq!(fresh_counters.snapshot().fast_links, 1);
    assert_eq!(resolver_stats(&fresh).prewarm_completed, 0);
}

fn push_compute_backlog(
    backlog: &mut RegistrationBacklog,
    tag: u8,
) -> (CompileKey, Arc<PipelineStateDescriptor>) {
    let (desc, bytes, digest) = sample_compute_input(tag);
    let arc = Arc::new(desc);
    let key = CompileKey::Pipeline(
        PipelineCacheKind::Compute,
        compute_pipeline_key(&arc, digest),
    );
    let stages = owned_stages(&[StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest,
        bytes: &bytes,
    }]);
    assert!(backlog.push(RegistrationEntry {
        key,
        tier: RegistrationTier::Compute,
        desc: Arc::clone(&arc),
        stages,
    }));
    (key, arc)
}

#[test]
fn cancel_drops_compute_and_graphics_backlog_descriptors_immediately_before_pop() {
    let mut backlog = RegistrationBacklog::default();
    let (cs_key1, cs_arc1) = push_compute_backlog(&mut backlog, 0x41);
    let (cs_key2, cs_arc2) = push_compute_backlog(&mut backlog, 0x42);

    let (gfx_arc1, gfx_stages1) = make_unique_graphics_registration(0x51, 0x51);
    let (gfx_arc2, gfx_stages2) = make_unique_graphics_registration(0x52, 0x52);
    let gfx_key1 = CompileKey::PsoStages(ContentDigest::from_bytes([0x51; 32]));
    let gfx_key2 = CompileKey::PsoStages(ContentDigest::from_bytes([0x52; 32]));
    for (key, arc, stages) in [
        (gfx_key1, &gfx_arc1, gfx_stages1),
        (gfx_key2, &gfx_arc2, gfx_stages2),
    ] {
        assert!(backlog.push(RegistrationEntry {
            key,
            tier: RegistrationTier::Graphics,
            desc: Arc::clone(arc),
            stages,
        }));
    }

    assert_eq!(
        (Arc::strong_count(&cs_arc1), Arc::strong_count(&gfx_arc1)),
        (2, 2)
    );
    assert_eq!(backlog.cancel(cs_key1), Some(RegistrationTier::Compute));
    assert_eq!(backlog.cancel(gfx_key1), Some(RegistrationTier::Graphics));
    assert_eq!(
        (Arc::strong_count(&cs_arc1), Arc::strong_count(&gfx_arc1)),
        (1, 1)
    );
    assert_eq!(
        (Arc::strong_count(&cs_arc2), Arc::strong_count(&gfx_arc2)),
        (2, 2)
    );
    assert_eq!(
        backlog
            .pop_for_priority(CompilePriority::PsoRegistrationWarm)
            .map(|e| e.key),
        Some(cs_key2)
    );
    assert_eq!(
        backlog
            .pop_for_priority(CompilePriority::SpeculativeGraphicsStageWarm)
            .map(|e| e.key),
        Some(gfx_key2)
    );
    assert!(backlog.is_empty());
}
