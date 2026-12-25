// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{
    PipelineResolver, PipelineStageMask, PipelineTier, PipelineTimestampSample,
    QueueCapabilityFlags, QueueFamilyInfo, QueueRole, ShaderStage, StageBytecodeRef,
    SubgroupControlFlags, SubgroupOperationFlags, SubmissionTicket, TimelinePoint,
};
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, ContainerDecoder, DecodedContainer, IrBlock, IrInst, IrModule,
    IrOp, IrType, IsaLifter, LoopControlPolicy, LoweringProfile, RegisterContract,
    RelaxedPrecisionMode, ResourceBinding, ResourceKind, ScalarType, ShaderError, ShaderStageTools,
    SpirvBinary, SpirvEmitter, StageSubgroupWidth, ValueId, WaveSize,
};

use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{
    SampleGraphicsInput, gpl_features, mock_gpu_capabilities, sample_compute_input,
    sample_identity, tier2_test_config,
};
use crate::tests_mock::{MockDevice, MockTicketMode};
use crate::worker::HeadroomRegime;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EmittedProfileRecord {
    pub(crate) stage: ShaderStage,
    pub(crate) inst_count: usize,
    pub(crate) profile: LoweringProfile,
}

struct OptimizableDecoder;
impl ContainerDecoder for OptimizableDecoder {
    fn format_name(&self) -> &'static str {
        "opt-stub"
    }
    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            Some(2) => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        };
        Ok(DecodedContainer {
            stage,
            hw_stage: stage,
            bytecode: raw.to_vec(),
            bindings: vec![ResourceBinding::new(
                0,
                0,
                ResourceKind::StorageBuffer,
                BindingCount::Fixed(1),
            )],
            register_contract: RegisterContract {
                user_sgpr_count: 4,
                input_vgpr_count: 2,
                wave_size: WaveSize::Wave32,
                workgroup_size: [64, 1, 1],
                workgroup_id_enables: [false; 3],
                interpolants: Vec::new(),
                vertex_inputs: Vec::new(),
                fragment_attr_locations: Vec::new(),
                mesh: None,
                ps_stage: None,
                vs_stage: None,
            },
            user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

struct OptimizableLifter;
impl IsaLifter for OptimizableLifter {
    fn lift(
        &self,
        container: &DecodedContainer,
        root_layout: Option<&uvr_shader_core::RootArgumentLayout>,
    ) -> Result<IrModule, ShaderError> {
        let insts = vec![
            IrInst {
                result: Some(ValueId(0)),
                result_type: IrType::Scalar(ScalarType::U32),
                op: IrOp::Const { bits: 7 },
            },
            IrInst {
                result: Some(ValueId(1)),
                result_type: IrType::Scalar(ScalarType::U32),
                op: IrOp::Const { bits: 5 },
            },
            IrInst {
                result: Some(ValueId(2)),
                result_type: IrType::Scalar(ScalarType::U32),
                op: IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: ValueId(0),
                    rhs: ValueId(1),
                },
            },
            IrInst {
                result: Some(ValueId(3)),
                result_type: IrType::Scalar(ScalarType::U32),
                op: IrOp::Binary {
                    op: BinaryOp::Mul,
                    lhs: ValueId(2),
                    rhs: ValueId(1),
                },
            },
            IrInst {
                result: None,
                result_type: IrType::Void,
                op: IrOp::BufferStore {
                    buffer: uvr_shader_core::ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: ValueId(2),
                    predicate: None,
                    coherent: false,
                },
            },
            IrInst {
                result: None,
                result_type: IrType::Void,
                op: IrOp::Return,
            },
        ];
        Ok(IrModule {
            stage: container.stage,
            hw_stage: container.hw_stage,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            entry_block: BlockId(0),
            bindings: container.bindings.clone(),
            root_argument_layout: root_layout.cloned().unwrap_or_default(),
            mesh: None,
            fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
            code_data: None,
            blocks: vec![IrBlock {
                id: BlockId(0),
                instructions: insts,
            }],
        })
    }
}

struct RecordingEmitter {
    records: Arc<ConsistentCell<Vec<EmittedProfileRecord>>>,
}

impl SpirvEmitter for RecordingEmitter {
    fn emit_with_profile(
        &self,
        module: &IrModule,
        profile: &LoweringProfile,
    ) -> Result<SpirvBinary, ShaderError> {
        let inst_count: usize = module.blocks.iter().map(|b| b.instructions.len()).sum();
        self.records.modify(|cur| {
            let mut next = cur.clone();
            next.push(EmittedProfileRecord {
                stage: module.stage,
                inst_count,
                profile: *profile,
            });
            (next, ())
        });
        let word_tag = u32::try_from(inst_count).unwrap_or(u32::MAX);
        let width_tag = match profile.subgroup.stage_width(module.stage) {
            StageSubgroupWidth::Auto => 0,
            StageSubgroupWidth::PreferWidth(w) => w,
        };
        Ok(SpirvBinary {
            stage: module.stage,
            words: vec![0x0723_0203, 0x0001_0500, word_tag, width_tag, 0],
            entry_point: String::from("main"),
            required_subgroup_size: match profile.subgroup.stage_width(module.stage) {
                StageSubgroupWidth::Auto => None,
                StageSubgroupWidth::PreferWidth(w) => Some(w),
            },
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
            image_component_types: BTreeMap::new(),
            image_view_kinds: BTreeMap::new(),
        })
    }
}

pub(crate) fn build_recording_tools() -> (
    Arc<ShaderStageTools>,
    Arc<ConsistentCell<Vec<EmittedProfileRecord>>>,
) {
    let records = Arc::new(ConsistentCell::new(Vec::new()));
    let tools = Arc::new(ShaderStageTools {
        decoders: vec![Box::new(OptimizableDecoder)],
        lifter: Box::new(OptimizableLifter),
        emitter: Box::new(RecordingEmitter {
            records: Arc::clone(&records),
        }),
    });
    (tools, records)
}

pub(crate) fn timestamp_caps(gpl: bool, wave64_compute: bool) -> uvr_gfx_core::GpuCapabilities {
    let features = if gpl {
        gpl_features()
    } else {
        uvr_gfx_core::GpuFeatureFlags::TIMELINE_SEMAPHORE
            | uvr_gfx_core::GpuFeatureFlags::DYNAMIC_RENDERING
    };
    let mut caps = mock_gpu_capabilities(features, sample_identity(0xC1, 7));
    caps.queue_families = vec![QueueFamilyInfo {
        family_index: 0,
        capabilities: QueueCapabilityFlags::GRAPHICS
            | QueueCapabilityFlags::COMPUTE
            | QueueCapabilityFlags::TRANSFER,
        queue_count: 1,
        timestamp_valid_bits: 36,
        min_image_transfer_granularity: [1, 1, 1],
    }];
    if wave64_compute {
        caps.subgroup.size = 32;
        caps.subgroup.min_size = Some(32);
        caps.subgroup.max_size = Some(64);
        caps.subgroup.required_size_stages = PipelineStageMask::COMPUTE;
        caps.subgroup.operations = SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT;
        caps.subgroup.controls = SubgroupControlFlags::SIZE_CONTROL;
    } else {
        caps.subgroup.min_size = Some(32);
        caps.subgroup.max_size = Some(32);
        caps.subgroup.controls = SubgroupControlFlags::empty();
    }
    caps
}

pub(crate) fn ticket(point: u64) -> SubmissionTicket {
    let Some(nz) = NonZeroU64::new(point) else {
        panic!("ticket point must be non-zero");
    };
    SubmissionTicket {
        role: QueueRole::Graphics,
        point: TimelinePoint::new(nz),
    }
}

pub(crate) fn drain_to_swap(
    resolver: &Tier1PipelineResolver,
    latest_ticket: Option<SubmissionTicket>,
) {
    let drain = match resolver.worker.flush_and_drain() {
        Ok(d) => d,
        Err(err) => panic!("flush_and_drain failed: {err}"),
    };
    let outcome = match resolver.cache.finish_frame_boundary(
        resolver.next_frame_index(),
        HashSet::new(),
        drain,
        Vec::new(),
        latest_ticket,
    ) {
        Ok(o) => o,
        Err(err) => panic!("finish_frame_boundary failed: {err}"),
    };
    if !outcome.followup_tier2_jobs.is_empty() {
        let env = resolver.tier2_build_env();
        for job in outcome.followup_tier2_jobs {
            resolver
                .worker
                .enqueue_optional_tier2(&env, Some(Box::new(job)));
        }
    }
}

#[test]
fn tier2_reoptimizes_ssa_ir_and_relowers_graphics_and_compute_with_lowering_profile() {
    let (device, counters) = MockDevice::new(true);
    counters.update(|g| g.ticket_mode = MockTicketMode::Explicit(HashSet::new()));
    let (tools, records) = build_recording_tools();
    let resolver = match Tier1PipelineResolver::new(device, tools, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(81);
    let gfx_stages = gfx.stages();
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(82);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };

    let g1 = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &gfx_stages) {
        Ok(r) => r,
        Err(err) => panic!("gfx resolve 1 failed: {err}"),
    };
    let c1 = match resolver.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("compute resolve 1 failed: {err}"),
    };
    assert_eq!(g1.tier, PipelineTier::Tier1FastLinked);
    assert_eq!(c1.tier, PipelineTier::Tier1Monolithic);

    assert!(
        resolver
            .resolve_graphics(&gfx.desc, &gfx.variant, &gfx_stages)
            .is_ok()
    );
    assert!(resolver.resolve_compute(&cs_desc, cs_stage).is_ok());

    let retire_ticket = ticket(20);
    drain_to_swap(&resolver, Some(retire_ticket));

    let g2 = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &gfx_stages) {
        Ok(r) => r,
        Err(err) => panic!("gfx resolve after swap failed: {err}"),
    };
    let c2 = match resolver.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("compute resolve after swap failed: {err}"),
    };
    assert_eq!(g2.tier, PipelineTier::Tier2Optimized);
    assert_eq!(c2.tier, PipelineTier::Tier2Optimized);
    assert_ne!(g2.handle, g1.handle);
    assert_ne!(c2.handle, c1.handle);

    let emitted = records.read();
    let tier1_compute = emitted.iter().find(|r| {
        r.stage == ShaderStage::Compute && r.profile.pipeline_tier != PipelineTier::Tier2Optimized
    });
    let tier2_compute = emitted.iter().find(|r| {
        r.stage == ShaderStage::Compute && r.profile.pipeline_tier == PipelineTier::Tier2Optimized
    });
    let tier2_fragment = emitted.iter().find(|r| {
        r.stage == ShaderStage::Fragment && r.profile.pipeline_tier == PipelineTier::Tier2Optimized
    });
    let (Some(tier1_compute), Some(tier2_compute), Some(tier2_fragment)) =
        (tier1_compute, tier2_compute, tier2_fragment)
    else {
        panic!(
            "expected Tier-1 and Tier-2 emitted profile records: {:?}",
            *emitted
        );
    };
    assert!(
        tier2_compute.inst_count < tier1_compute.inst_count,
        "Tier-2 SSA IR opt should shrink instruction count: t1={} t2={}",
        tier1_compute.inst_count,
        tier2_compute.inst_count
    );
    assert_eq!(
        tier2_fragment.profile.control_flow.loop_control,
        LoopControlPolicy::DriverDefault
    );
    assert_eq!(
        tier2_fragment.profile.precision.relaxed_precision,
        RelaxedPrecisionMode::LowPrecisionFragmentOutputs
    );

    counters.update(move |g| {
        if let MockTicketMode::Explicit(set) = &mut g.ticket_mode {
            set.extend([retire_ticket]);
        }
    });
    let retired = match resolver
        .apply_frame_boundary(Some(ticket(21)), HeadroomRegime::Open { concurrency: 1 })
    {
        Ok(r) => r,
        Err(err) => panic!("retirement frame boundary failed: {err}"),
    };
    assert_eq!(retired.retired_handles, 2);
}

pub(crate) fn push_timing_samples_and_advance(
    resolver: &Tier1PipelineResolver,
    counters: &crate::tests_mock::MockCountersHandle,
    handle: uvr_gfx_core::PipelineHandle,
    durations_ns: &[u64],
    base_ticket: u64,
) -> u64 {
    let mut last_swaps = 0u64;
    for (offset, &gpu_duration_ns) in durations_ns.iter().enumerate() {
        counters.update(move |g| {
            g.pending_timestamps.push(PipelineTimestampSample {
                handle,
                gpu_duration_ns,
                invocation_count: 1,
            });
        });
        let ticket_num = base_ticket + u64::try_from(offset).unwrap_or(0);
        match resolver.apply_frame_boundary(
            Some(ticket(ticket_num)),
            HeadroomRegime::Open { concurrency: 1 },
        ) {
            Ok(report) => last_swaps = last_swaps.saturating_add(report.completed_swaps),
            Err(err) => panic!("apply_frame_boundary failed: {err}"),
        }
    }
    last_swaps
}

fn resolve_gfx_ok(
    resolver: &Tier1PipelineResolver,
    gfx: &SampleGraphicsInput,
    stages: &[StageBytecodeRef<'_>],
) -> uvr_gfx_core::ResolvedPipeline {
    match resolver.resolve_graphics(&gfx.desc, &gfx.variant, stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve_graphics failed: {err}"),
    }
}

#[test]
fn gpu_timestamp_cost_model_gates_roi_picks_fastest_strategy_and_rolls_back_regressions() {
    let caps = timestamp_caps(true, false);
    let (device, counters) = MockDevice::with_capabilities(caps);
    counters.update(|g| g.ticket_mode = MockTicketMode::Explicit(HashSet::new()));
    let (tools, _records) = build_recording_tools();
    let resolver = match Tier1PipelineResolver::new(device, tools, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(91);
    let stages = gfx.stages();
    let t1 = resolve_gfx_ok(&resolver, &gfx, &stages);
    assert!(counters.snapshot().timestamps.enabled);
    assert_eq!(resolve_gfx_ok(&resolver, &gfx, &stages).handle, t1.handle);
    assert_eq!(resolver.stats().map(|s| s.tier2_pending), Ok(0));

    assert_eq!(
        push_timing_samples_and_advance(&resolver, &counters, t1.handle, &[1, 1, 1], 1),
        0
    );
    assert_eq!(resolver.stats().map(|s| s.tier2_pending), Ok(0));

    assert_eq!(
        push_timing_samples_and_advance(
            &resolver,
            &counters,
            t1.handle,
            &[50_000_000, 50_000_000, 50_000_000],
            10,
        ),
        0
    );
    drain_to_swap(&resolver, Some(ticket(15)));
    let lto = resolve_gfx_ok(&resolver, &gfx, &stages);
    assert_eq!(lto.tier, PipelineTier::Tier2Optimized);
    assert_ne!(lto.handle, t1.handle);
    assert_eq!(counters.snapshot().lto_links, 1);

    assert_eq!(
        push_timing_samples_and_advance(
            &resolver,
            &counters,
            lto.handle,
            &[20_000_000, 20_000_000, 20_000_000],
            20,
        ),
        0
    );
    drain_to_swap(&resolver, Some(ticket(25)));
    let mono = resolve_gfx_ok(&resolver, &gfx, &stages);
    assert_eq!(mono.tier, PipelineTier::Tier2Optimized);
    assert_ne!(mono.handle, lto.handle);
    assert_eq!(counters.snapshot().monolithic_created, 1);

    let rollback_swaps = push_timing_samples_and_advance(
        &resolver,
        &counters,
        mono.handle,
        &[35_000_000, 35_000_000, 35_000_000],
        30,
    );
    assert_eq!(rollback_swaps, 1);

    let restored = resolve_gfx_ok(&resolver, &gfx, &stages);
    assert_eq!(restored.handle, lto.handle);
    assert_eq!(restored.tier, PipelineTier::Tier2Optimized);

    let rollback_ticket = ticket(32);
    counters.update(move |g| {
        if let MockTicketMode::Explicit(set) = &mut g.ticket_mode {
            set.extend([rollback_ticket]);
        }
    });
    let retire_report = match resolver
        .apply_frame_boundary(Some(ticket(40)), HeadroomRegime::Open { concurrency: 1 })
    {
        Ok(r) => r,
        Err(err) => panic!("retire frame boundary failed: {err}"),
    };
    assert_eq!(retire_report.retired_handles, 1);
    let snap = counters.snapshot();
    assert!(snap.destroyed_pipeline_handles.contains(&mono.handle));
    assert!(!snap.timestamps.enabled);
}
