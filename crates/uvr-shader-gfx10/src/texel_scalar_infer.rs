// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{IrModule, IrOp, IrType, ResourceRef, ScalarType, ShaderError, ValueId};

use crate::dense_val::DenseValSet;
use crate::ssa_graph::SsaGraph;
use crate::texel_float_flow::FloatFlow;
use crate::texel_lane_paths::{LaneLogicCache, TexelWrite, WrittenLanePaths};
use crate::texel_numeric::{Evidence, NumericUse, ordered_use};
use crate::texel_reads::{ValueUsers, visit_texel_uses};
use crate::texel_shared::SharedCells;
use crate::texel_walk::{FlowPath, RegisterBits, ValueDefs};
use crate::texel_writes::{CellSummaryCache, TexelOrigin, visit_texel_origins};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ImageKey {
    Binding(u32),
    Heap(ValueId),
}

impl From<ResourceRef> for ImageKey {
    fn from(resource: ResourceRef) -> Self {
        match resource {
            ResourceRef::Binding(binding) => Self::Binding(binding),
            ResourceRef::Heap { index, .. } => Self::Heap(index),
        }
    }
}

#[derive(Clone, Copy, Default)]
enum FloatBias {
    #[default]
    None,
    Overwritten,
    Tentative,
    TentativeAndOverwritten,
}

impl FloatBias {
    const fn with_overwritten(self) -> Self {
        match self {
            Self::None | Self::Overwritten => Self::Overwritten,
            Self::Tentative | Self::TentativeAndOverwritten => Self::TentativeAndOverwritten,
        }
    }

    const fn with_tentative(self) -> Self {
        match self {
            Self::None | Self::Tentative => Self::Tentative,
            Self::Overwritten | Self::TentativeAndOverwritten => Self::TentativeAndOverwritten,
        }
    }

    const fn is_tentative(self) -> bool {
        matches!(self, Self::Tentative | Self::TentativeAndOverwritten)
    }

    const fn is_overwritten(self) -> bool {
        matches!(self, Self::Overwritten | Self::TentativeAndOverwritten)
    }
}

#[derive(Clone, Copy, Default)]
struct ImageEvidence {
    current_uses: Option<NumericUse>,
    conclusive_integer: bool,
    has_load_or_store: bool,
    float_bias: FloatBias,
}

impl ImageEvidence {
    fn record(&mut self, evidence: Evidence, path: FlowPath) {
        let float = evidence.numeric == NumericUse::Float;
        if path == FlowPath::Overwritten {
            if float {
                self.float_bias = self.float_bias.with_overwritten();
            }
            return;
        }
        self.current_uses = NumericUse::join(self.current_uses, Some(evidence.numeric));
        self.conclusive_integer |= !float && evidence.conclusive && path == FlowPath::Straight;
    }

    fn record_read(&mut self, evidence: Evidence, path: FlowPath) {
        if evidence.numeric == NumericUse::Float
            && !evidence.conclusive
            && path != FlowPath::Overwritten
        {
            self.float_bias = self.float_bias.with_tentative();
        } else {
            self.record(evidence, path);
        }
    }

    const fn resolved_use(self) -> Option<NumericUse> {
        if self.float_bias.is_tentative() && !self.conclusive_integer {
            Some(NumericUse::Float)
        } else {
            self.current_uses
        }
    }

    const fn integer_scalar(self) -> Option<ScalarType> {
        if (self.float_bias.is_overwritten() || !self.has_load_or_store) && !self.conclusive_integer
        {
            return None;
        }
        match self.resolved_use() {
            None | Some(NumericUse::Float) => None,
            Some(NumericUse::Signed) => Some(ScalarType::I32),
            Some(NumericUse::Integer | NumericUse::Unsigned) => Some(ScalarType::U32),
        }
    }
}

struct TexelCopy {
    from: ImageKey,
    to: ImageKey,
}

#[derive(Default)]
struct ImageEvidenceMap {
    images: BTreeMap<ImageKey, ImageEvidence>,
    copies: Vec<TexelCopy>,
}

impl ImageEvidenceMap {
    fn record(&mut self, key: ImageKey, evidence: Evidence, path: FlowPath) {
        self.images.entry(key).or_default().record(evidence, path);
    }

    fn numeric_class(&self, key: ImageKey) -> Option<NumericUse> {
        let evidence = self
            .images
            .get(&key)
            .filter(|evidence| evidence.resolved_use().is_some())?;
        Some(
            evidence
                .integer_scalar()
                .map_or(NumericUse::Float, |scalar| {
                    ordered_use(scalar).unwrap_or(NumericUse::Integer)
                }),
        )
    }

    fn inherit(&mut self, key: ImageKey, class: NumericUse) -> bool {
        let before = self.numeric_class(key);
        self.record(key, class.suggestive(), FlowPath::Joined);
        self.numeric_class(key) != before
    }

    fn propagate_copies(&mut self) {
        let copies = std::mem::take(&mut self.copies);
        let mut changed = true;
        while changed {
            changed = false;
            for copy in &copies {
                if let Some(class) = self.numeric_class(copy.from) {
                    changed |= self.inherit(copy.to, class);
                }
            }
            if changed {
                continue;
            }
            for copy in &copies {
                if self.numeric_class(copy.from).is_none()
                    && let Some(class) = self.numeric_class(copy.to)
                {
                    changed |= self.inherit(copy.from, class);
                }
            }
        }
    }

    fn integer_scalars(&self) -> BTreeMap<ImageKey, ScalarType> {
        self.images
            .iter()
            .filter_map(|(&key, evidence)| Some((key, evidence.integer_scalar()?)))
            .collect()
    }
}

pub(crate) fn unfiltered_texel_source(op: &IrOp) -> Option<ImageKey> {
    match *op {
        IrOp::ImageLoad { texture, .. }
        | IrOp::ImageGather {
            texture,
            dref: None,
            ..
        } => Some(texture.into()),
        _ => None,
    }
}

type LoadedTexels = BTreeMap<ImageKey, Vec<(IrType, ValueId)>>;

fn record_read_evidence(
    defs: &ValueDefs<'_>,
    users: &ValueUsers<'_>,
    float_flow: &FloatFlow,
    loads: &LoadedTexels,
    images: &mut ImageEvidenceMap,
) {
    for (&key, loads) in loads {
        for same_type in loads.chunk_by(|(a, _), (b, _)| a == b) {
            let results: Vec<ValueId> = same_type.iter().map(|&(_, result)| result).collect();
            visit_texel_uses(
                defs,
                users,
                float_flow,
                (same_type[0].0, &results),
                &mut |evidence, path| {
                    images
                        .images
                        .entry(key)
                        .or_default()
                        .record_read(evidence, path);
                },
            );
        }
    }
}

fn record_write_evidence(
    ctx: (&ValueDefs<'_>, &SharedCells, &FloatFlow),
    summaries: &mut CellSummaryCache,
    target: ImageKey,
    written: (TexelWrite, &WrittenLanePaths),
    images: &mut ImageEvidenceMap,
) {
    let defs = ctx.0;
    visit_texel_origins(ctx, summaries, written, &mut |origin, path| match origin {
        TexelOrigin::Evidence(evidence) => images.record(target, evidence, path),
        TexelOrigin::LoadedTexel(vector) => {
            if path != FlowPath::Overwritten
                && let Some(source) = defs
                    .inst(vector)
                    .and_then(|inst| unfiltered_texel_source(&inst.op))
            {
                images.copies.push(TexelCopy {
                    from: source,
                    to: target,
                });
            }
        }
        TexelOrigin::CopiedImage(source) => {
            if path != FlowPath::Overwritten {
                images.copies.push(TexelCopy {
                    from: source,
                    to: target,
                });
            }
        }
    });
}

pub(crate) fn infer_integer_images(
    module: &IrModule,
    masked_writes: &DenseValSet,
) -> Result<BTreeMap<ImageKey, ScalarType>, ShaderError> {
    let defs = ValueDefs::of_module(module, masked_writes);
    let mut images = ImageEvidenceMap::default();
    let mut loads = LoadedTexels::new();
    let mut stores = Vec::new();
    let mut atomics = Vec::new();
    let mut has_d16_loads = false;
    let located = module
        .blocks
        .iter()
        .flat_map(|block| block.instructions.iter().map(|inst| (block.id, inst)));
    for (block, inst) in located {
        match inst.op {
            IrOp::ImageSample { texture, .. }
            | IrOp::ImageGather {
                texture,
                dref: Some(_),
                ..
            }
            | IrOp::ImageQueryLod { texture, .. } => {
                let filtered = NumericUse::Float.conclusive();
                images.record(texture.into(), filtered, FlowPath::Straight);
            }
            IrOp::ImageStore {
                texture,
                value,
                predicate,
                ..
            } => {
                let key = ImageKey::from(texture);
                images.images.entry(key).or_default().has_load_or_store = true;
                let write = TexelWrite {
                    block,
                    texel: value,
                    predicate,
                };
                stores.push((key, write));
            }
            IrOp::ImageAtomic { texture, .. }
            | IrOp::ImageAtomicCompareExchange { texture, .. } => {
                atomics.push(ImageKey::from(texture));
            }
            IrOp::ImageLoad { texture, .. } => {
                let key = ImageKey::from(texture);
                images.images.entry(key).or_default().has_load_or_store = true;
                if let Some(result) = inst.result {
                    has_d16_loads |= RegisterBits::of_type(inst.result_type) == RegisterBits::Low;
                    loads
                        .entry(key)
                        .or_default()
                        .push((inst.result_type, result));
                }
            }
            IrOp::ImageGather { texture, .. } => {
                if let Some(result) = inst.result {
                    has_d16_loads |= RegisterBits::of_type(inst.result_type) == RegisterBits::Low;
                    loads
                        .entry(texture.into())
                        .or_default()
                        .push((inst.result_type, result));
                }
            }
            _ => {}
        }
    }
    if !stores.is_empty() || !loads.is_empty() {
        let users = ValueUsers::of_defs(&defs);
        let cells = SharedCells::of_defs(&defs);
        let float_flow = FloatFlow::compute(&defs, &users, &cells, has_d16_loads);
        let mut summaries = CellSummaryCache::new();
        if !stores.is_empty() {
            let graph = SsaGraph::build(&module.blocks)?;
            let mut lane_cache = LaneLogicCache::new(&graph, module.wave_size);
            for (target, write) in stores {
                let paths = WrittenLanePaths::of_write(&mut lane_cache, write);
                record_write_evidence(
                    (&defs, &cells, &float_flow),
                    &mut summaries,
                    target,
                    (write, &paths),
                    &mut images,
                );
            }
        }
        if !loads.is_empty() {
            record_read_evidence(&defs, &users, &float_flow, &loads, &mut images);
        }
    }
    images.propagate_copies();
    let mut scalars = images.integer_scalars();
    scalars.extend(atomics.into_iter().map(|key| (key, ScalarType::U32)));
    Ok(scalars)
}
