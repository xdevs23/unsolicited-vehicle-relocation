// SPDX-License-Identifier: MIT

use rustc_hash::{FxHashMap, FxHashSet};
use uvr_shader_core::{
    BinaryOp, ComparePredicate, IrInst, IrModule, IrOp, ScalarType, SubgroupOp, ValueId,
};

use crate::image_descriptor_fields::DescriptorWord;
use crate::texel_reads::ValueUsers;
use crate::texel_walk::{ValueDefs, scalar_of};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Content {
    Empty,
    Word(DescriptorWord),
    PackedWords,
    Extracted,
    Unrelated,
}

impl Content {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, known) | (known, Self::Empty) => known,
            (known, same) if known == same => known,
            _ => Self::Unrelated,
        }
    }

    const fn is_lossless(self) -> bool {
        matches!(self, Self::Empty | Self::Word(_) | Self::PackedWords)
    }
}

const fn is_integer(scalar: ScalarType) -> bool {
    matches!(
        scalar,
        ScalarType::U32 | ScalarType::I32 | ScalarType::U64 | ScalarType::I64
    )
}

const fn low_mask(count: u32) -> u64 {
    match 1u64.checked_shl(count) {
        Some(limit) => limit - 1,
        None => u64::MAX,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ForeignMerges {
    Counted,
    Ignored,
}

fn word_bits(demanded: &FxHashMap<ValueId, u64>, read: ValueId) -> u32 {
    let bits = demanded.get(&read).copied().unwrap_or(0) & u64::from(u32::MAX);
    u32::try_from(bits).unwrap_or(u32::MAX)
}

fn collect_global_addr_feeders(module: &IrModule, defs: &ValueDefs<'_>) -> FxHashSet<ValueId> {
    let mut feeders = FxHashSet::default();
    let mut worklist = Vec::new();
    for inst in module.blocks.iter().flat_map(|block| &block.instructions) {
        let (IrOp::GlobalLoad { addr, .. }
        | IrOp::GlobalStore { addr, .. }
        | IrOp::GlobalAtomic { addr, .. }
        | IrOp::GlobalAtomicCompareExchange { addr, .. }) = inst.op
        else {
            continue;
        };
        if feeders.insert(addr) {
            worklist.push(addr);
        }
    }
    while let Some(value) = worklist.pop() {
        let Some(inst) = defs.inst(value) else {
            continue;
        };
        let mut push = |operand: ValueId| {
            if feeders.insert(operand) {
                worklist.push(operand);
            }
        };
        match &inst.op {
            IrOp::Phi { incoming } => {
                for &(_, src) in incoming {
                    push(src);
                }
            }
            IrOp::Select {
                if_true, if_false, ..
            } => {
                push(*if_true);
                push(*if_false);
            }
            IrOp::Bitcast { value }
            | IrOp::Convert { value }
            | IrOp::Unary { value, .. }
            | IrOp::BitFieldExtract { value, .. } => push(*value),
            IrOp::Binary { op, lhs, rhs } => {
                push(*lhs);
                if !matches!(
                    op,
                    BinaryOp::Shl | BinaryOp::ShrLogical | BinaryOp::ShrArith
                ) {
                    push(*rhs);
                }
            }
            IrOp::BitFieldInsert { base, insert, .. } => {
                push(*base);
                push(*insert);
            }
            IrOp::Subgroup { args, .. } => {
                for &arg in args {
                    push(arg);
                }
            }
            IrOp::Extract { vector, .. } => push(*vector),
            IrOp::Construct { elements } => {
                for &elem in elements {
                    push(elem);
                }
            }
            IrOp::Insert {
                vector, element, ..
            } => {
                push(*vector);
                push(*element);
            }
            IrOp::Fma { a, b, c } => {
                push(*a);
                push(*b);
                push(*c);
            }
            _ => {}
        }
    }
    feeders
}

pub(crate) struct DescriptorWordDemand<'d, 'm> {
    defs: &'d ValueDefs<'m>,
    users: &'d ValueUsers<'m>,
    feeds_global_addr: FxHashSet<ValueId>,
    content: FxHashMap<ValueId, Content>,
    demanded: FxHashMap<ValueId, u64>,
    demanded_as_address: FxHashMap<ValueId, u64>,
}

impl<'d, 'm> DescriptorWordDemand<'d, 'm> {
    pub(crate) fn of_reads(
        module: &IrModule,
        defs: &'d ValueDefs<'m>,
        users: &'d ValueUsers<'m>,
        reads: impl IntoIterator<Item = (ValueId, DescriptorWord)>,
    ) -> Self {
        let mut demand = Self {
            defs,
            users,
            feeds_global_addr: collect_global_addr_feeders(module, defs),
            content: reads
                .into_iter()
                .map(|(read, word)| (read, Content::Word(word)))
                .collect(),
            demanded: FxHashMap::default(),
            demanded_as_address: FxHashMap::default(),
        };
        let carriers = demand.collect_carriers();
        demand.settle_content(&carriers);
        demand.demanded = demand.settle_demand(&carriers, ForeignMerges::Counted);
        demand.demanded_as_address = demand.settle_demand(&carriers, ForeignMerges::Ignored);
        demand
    }

    pub(crate) fn bits_of(&self, read: ValueId) -> u32 {
        word_bits(&self.demanded, read)
    }

    pub(crate) fn address_bits_of(&self, read: ValueId) -> u32 {
        word_bits(&self.demanded_as_address, read)
    }

    fn collect_carriers(&mut self) -> Vec<ValueId> {
        let mut carriers: Vec<ValueId> = self.content.keys().copied().collect();
        carriers.sort_unstable();
        let mut next = 0;
        while let Some(&carrier) = carriers.get(next) {
            next += 1;
            for user in self.users.of_value(carrier) {
                let Some(result) = user.result else {
                    continue;
                };
                if self.forwards_bits(user, carrier) && !self.content.contains_key(&result) {
                    self.content.extend([(result, Content::Empty)]);
                    carriers.push(result);
                }
            }
        }
        carriers
    }

    fn constant(&self, value: ValueId) -> Option<u64> {
        let source = match self.defs.inst(value)?.op {
            IrOp::Const { bits } => return Some(bits),
            IrOp::Convert { value } if self.defs.scalar(value) == Some(ScalarType::U32) => value,
            _ => value,
        };
        self.defs.constant(source).map(u64::from)
    }

    fn forwards_bits(&self, user: &IrInst, carrier: ValueId) -> bool {
        match user.op {
            IrOp::Phi { .. } => true,
            IrOp::Select { cond, .. } => cond != carrier,
            IrOp::Bitcast { value } | IrOp::Convert { value } => {
                scalar_of(user.result_type).is_some_and(is_integer)
                    && self.defs.scalar(value).is_some_and(is_integer)
            }
            IrOp::Binary { op, lhs, rhs } => match op {
                BinaryOp::BitOr | BinaryOp::BitXor => true,
                BinaryOp::BitAnd => [lhs, rhs]
                    .into_iter()
                    .any(|operand| self.constant(operand).is_some()),
                BinaryOp::Shl | BinaryOp::ShrLogical => {
                    lhs == carrier && self.constant(rhs).is_some()
                }
                _ => false,
            },
            IrOp::BitFieldExtract {
                value,
                offset,
                count,
                ..
            } => {
                value == carrier
                    && self.constant(offset).is_some()
                    && self.constant(count).is_some()
            }
            IrOp::Subgroup {
                op: SubgroupOp::BroadcastFirst,
                ref args,
            } => args.first() == Some(&carrier),
            _ => false,
        }
    }

    fn content_of(&self, value: ValueId) -> Content {
        match self.content.get(&value) {
            Some(&content) => content,
            None if self.constant(value) == Some(0) => Content::Empty,
            None => Content::Unrelated,
        }
    }

    fn packed<const N: usize>(&self, parts: [ValueId; N]) -> Content {
        if parts
            .iter()
            .all(|&part| self.content_of(part).is_lossless())
        {
            Content::PackedWords
        } else {
            Content::Extracted
        }
    }

    fn settle_content(&mut self, carriers: &[ValueId]) {
        let mut changed = true;
        while changed {
            changed = false;
            for &carrier in carriers {
                let known = self.content_of(carrier);
                let is_masked_write = self.defs.masked_writes.contains(carrier);
                let joined = match self.defs.inst(carrier).map(|inst| &inst.op) {
                    Some(IrOp::Phi { incoming }) => {
                        incoming.iter().fold(known, |joined, &(_, value)| {
                            joined.join(self.content_of(value))
                        })
                    }
                    Some(&IrOp::Select { if_true, .. }) if is_masked_write => {
                        known.join(self.content_of(if_true))
                    }
                    Some(&IrOp::Select {
                        if_true, if_false, ..
                    }) => known
                        .join(self.content_of(if_true))
                        .join(self.content_of(if_false)),
                    Some(&IrOp::Bitcast { value }) => known.join(self.content_of(value)),
                    Some(IrOp::Subgroup { args, .. }) => args
                        .first()
                        .map_or(known, |&value| known.join(self.content_of(value))),
                    Some(IrOp::ImageQuerySize { .. } | IrOp::BufferByteLength { .. }) => known,
                    Some(&IrOp::Convert { value }) => self.packed([value]),
                    Some(&IrOp::Binary {
                        op: BinaryOp::BitOr,
                        lhs,
                        rhs,
                    }) => self.packed([lhs, rhs]),
                    Some(&IrOp::Binary {
                        op: BinaryOp::Shl,
                        lhs,
                        ..
                    }) => self.packed([lhs]),
                    _ => Content::Extracted,
                };
                if joined != known {
                    self.content.extend([(carrier, joined)]);
                    changed = true;
                }
            }
        }
    }

    fn settle_demand(
        &self,
        carriers: &[ValueId],
        foreign_merges: ForeignMerges,
    ) -> FxHashMap<ValueId, u64> {
        let mut demanded: FxHashMap<ValueId, u64> = FxHashMap::default();
        let mut changed = true;
        while changed {
            changed = false;
            for &carrier in carriers.iter().rev() {
                let bits = self
                    .users
                    .of_value(carrier)
                    .iter()
                    .filter(|user| {
                        foreign_merges == ForeignMerges::Counted
                            || !self.merges_whole_word_with_foreign_value(user, carrier)
                    })
                    .fold(0, |bits, user| {
                        bits | self.demanded_by(&demanded, user, carrier)
                    });
                if demanded.get(&carrier) != Some(&bits) {
                    demanded.extend([(carrier, bits)]);
                    changed = true;
                }
            }
        }
        demanded
    }

    fn merges_whole_word_with_foreign_value(&self, user: &IrInst, carrier: ValueId) -> bool {
        matches!(user.op, IrOp::Phi { .. } | IrOp::Select { .. })
            && self.content_of(carrier).is_lossless()
            && user.result.is_some_and(|result| {
                self.content_of(result) == Content::Unrelated
                    && !self.feeds_global_addr.contains(&result)
            })
    }

    fn compared_whole_descriptor_peer(&self, user: &IrInst, carrier: ValueId) -> Option<ValueId> {
        match user.op {
            IrOp::Compare {
                predicate: ComparePredicate::Eq | ComparePredicate::Ne,
                lhs,
                rhs,
            } if [lhs, rhs].iter().all(|side| {
                self.content.contains_key(side) && self.content_of(*side).is_lossless()
            }) =>
            {
                Some(if lhs == carrier { rhs } else { lhs })
            }
            _ => None,
        }
    }

    fn demanded_by(
        &self,
        demanded: &FxHashMap<ValueId, u64>,
        user: &IrInst,
        carrier: ValueId,
    ) -> u64 {
        if let Some(peer) = self.compared_whole_descriptor_peer(user, carrier) {
            return demanded.get(&peer).copied().unwrap_or(0);
        }
        let Some(result) = user.result.filter(|_| self.forwards_bits(user, carrier)) else {
            return u64::MAX;
        };
        let of_result = demanded.get(&result).copied().unwrap_or(0);
        match user.op {
            IrOp::Convert { .. } => of_result & low_mask(u32::BITS),
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            } => {
                let mask = if lhs == carrier { rhs } else { lhs };
                of_result & self.constant(mask).unwrap_or(u64::MAX)
            }
            IrOp::Binary {
                op: op @ (BinaryOp::Shl | BinaryOp::ShrLogical),
                rhs,
                ..
            } => {
                let amount = self.constant(rhs).and_then(|bits| u32::try_from(bits).ok());
                amount
                    .and_then(|amount| match op {
                        BinaryOp::Shl => of_result.checked_shr(amount),
                        _ => of_result.checked_shl(amount),
                    })
                    .unwrap_or(0)
            }
            IrOp::BitFieldExtract { offset, count, .. } => {
                let field = [offset, count].map(|bound| {
                    self.constant(bound)
                        .and_then(|bits| u32::try_from(bits).ok())
                });
                match field {
                    [Some(offset), Some(count)] if of_result != 0 => {
                        low_mask(count).checked_shl(offset).unwrap_or(0)
                    }
                    [Some(_), Some(_)] => 0,
                    _ => u64::MAX,
                }
            }
            _ => of_result,
        }
    }
}
