// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BinaryOp, IrBlock, IrOp, IrType, ResourceRef, ScalarType, ValueId};

use crate::resources::BufferVar;

pub const DWORD_BYTES: u32 = 4;
const DWORD_BYTES_SHIFT: u32 = DWORD_BYTES.trailing_zeros();
pub const DWORD_INDEX_MASK: u32 = u32::MAX >> DWORD_BYTES_SHIFT;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TableStrideKey {
    pub binding_index: u32,
    pub fallback_stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferStrideSource {
    Table(TableStrideKey),
    DwordMultiple { stride_dwords: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StridedProduct {
    pub index: ValueId,
    pub stride: BufferStrideSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StridedByteOffset {
    pub product: ValueId,
    pub const_bytes: u32,
}

impl StridedByteOffset {
    #[must_use]
    pub const fn const_dwords(self) -> u32 {
        self.const_bytes >> DWORD_BYTES_SHIFT
    }
}

#[derive(Debug, Default)]
pub struct StridedLoadOffsets {
    pub products: BTreeMap<ValueId, StridedProduct>,
    pub byte_offsets: BTreeMap<ValueId, StridedByteOffset>,
    pub unused_byte_math: BTreeSet<ValueId>,
}

impl StridedLoadOffsets {
    #[must_use]
    pub fn uses_table_stride(&self, key: TableStrideKey) -> bool {
        self.products
            .values()
            .any(|product| product.stride == BufferStrideSource::Table(key))
    }

    #[must_use]
    pub fn table_const_offsets(&self, key: TableStrideKey) -> BTreeSet<u32> {
        self.byte_offsets
            .values()
            .filter(|offset| {
                offset.const_bytes != 0
                    && self
                        .products
                        .get(&offset.product)
                        .is_some_and(|product| product.stride == BufferStrideSource::Table(key))
            })
            .map(|offset| offset.const_bytes)
            .collect()
    }
}

#[must_use]
pub const fn is_dword_scalar(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Scalar(ScalarType::U32 | ScalarType::I32 | ScalarType::F32)
    )
}

#[derive(Default)]
struct ByteMathUses {
    total: BTreeMap<ValueId, usize>,
    replaced: BTreeMap<ValueId, usize>,
}

impl ByteMathUses {
    fn record_replaced(&mut self, value: ValueId) {
        *self.replaced.entry(value).or_default() += 1;
    }

    fn collect_unused(
        mut self,
        ordered_blocks: &[&IrBlock],
        candidates: &BTreeMap<ValueId, StridedByteOffset>,
    ) -> BTreeSet<ValueId> {
        let mut unused = BTreeSet::new();
        for inst in ordered_blocks
            .iter()
            .rev()
            .flat_map(|b| b.instructions.iter().rev())
        {
            let Some(result) = inst.result.filter(|id| candidates.contains_key(id)) else {
                continue;
            };
            let replaced = self.replaced.get(&result).copied().unwrap_or(0);
            if replaced > 0 && self.total.get(&result) == Some(&replaced) {
                unused.extend([result]);
                inst.op
                    .visit_uses(&mut |operand| self.record_replaced(operand));
            }
        }
        unused
    }
}

fn strided_product(
    lhs: ValueId,
    rhs: ValueId,
    table_strides: &BTreeMap<ValueId, TableStrideKey>,
    const_u32: impl Fn(ValueId) -> Option<u32>,
) -> Option<StridedProduct> {
    let stride_of = |id: ValueId| {
        if let Some(&key) = table_strides.get(&id) {
            return Some(BufferStrideSource::Table(key));
        }
        const_u32(id)
            .filter(|stride| stride.is_multiple_of(DWORD_BYTES))
            .map(|stride| BufferStrideSource::DwordMultiple {
                stride_dwords: stride / DWORD_BYTES,
            })
    };
    [(lhs, rhs), (rhs, lhs)]
        .into_iter()
        .find_map(|(index, stride)| {
            stride_of(stride).map(|stride| StridedProduct { index, stride })
        })
}

#[must_use]
pub fn collect_strided_load_offsets(
    ordered_blocks: &[&IrBlock],
    const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
    read_buffers: &BTreeMap<u32, BufferVar>,
) -> StridedLoadOffsets {
    let const_u32 = |id: ValueId| match const_ints.get(&id) {
        Some(&(ScalarType::U32, bits)) => u32::try_from(bits).ok(),
        _ => None,
    };
    let mut table_strides: BTreeMap<ValueId, TableStrideKey> = BTreeMap::new();
    let mut products: BTreeMap<ValueId, StridedProduct> = BTreeMap::new();
    let mut candidates: BTreeMap<ValueId, StridedByteOffset> = BTreeMap::new();
    let mut loaded_products: BTreeSet<ValueId> = BTreeSet::new();
    let mut byte_offsets: BTreeMap<ValueId, StridedByteOffset> = BTreeMap::new();
    let mut uses = ByteMathUses::default();

    for inst in ordered_blocks.iter().flat_map(|b| &b.instructions) {
        inst.op
            .visit_uses(&mut |operand| *uses.total.entry(operand).or_default() += 1);
        let Some(result) = inst.result else {
            continue;
        };
        match inst.op {
            IrOp::BufferStride {
                buffer: ResourceRef::Binding(binding_index),
                fallback_stride,
            } => table_strides.extend([(
                result,
                TableStrideKey {
                    binding_index,
                    fallback_stride,
                },
            )]),
            IrOp::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
            } if inst.result_type == IrType::Scalar(ScalarType::U32) => {
                if let Some(product) = strided_product(lhs, rhs, &table_strides, const_u32) {
                    products.extend([(result, product)]);
                    candidates.extend([(
                        result,
                        StridedByteOffset {
                            product: result,
                            const_bytes: 0,
                        },
                    )]);
                }
            }
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
            } if inst.result_type == IrType::Scalar(ScalarType::U32) => {
                let extended = [(lhs, rhs), (rhs, lhs)]
                    .into_iter()
                    .find_map(|(base, step)| {
                        let step_bytes = const_u32(step)?;
                        let base = candidates.get(&base)?;
                        Some(StridedByteOffset {
                            product: base.product,
                            const_bytes: base.const_bytes.wrapping_add(step_bytes),
                        })
                    });
                candidates.extend(extended.map(|offset| (result, offset)));
            }
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(binding_index),
                byte_offset,
                ..
            } if is_dword_scalar(inst.result_type)
                && matches!(
                    read_buffers.get(&binding_index),
                    Some(BufferVar::StorageBuffer(_))
                ) =>
            {
                if let Some(&offset) = candidates.get(&byte_offset) {
                    loaded_products.extend([offset.product]);
                    byte_offsets.extend([(byte_offset, offset)]);
                    uses.record_replaced(byte_offset);
                }
            }
            _ => {}
        }
    }
    products.retain(|product, _| loaded_products.contains(product));
    StridedLoadOffsets {
        products,
        byte_offsets,
        unused_byte_math: uses.collect_unused(ordered_blocks, &candidates),
    }
}
