// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use bitflags::bitflags;
use rustc_hash::FxHashSet;
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BindingCount, BlockId, ExprId,
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, IrBlock, IrOp, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_BUFFER_SET,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, RESOURCE_HEAP_STRIDE_BINDING, ResourceBinding, ResourceKind,
    ResourceRef, SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET, SamplerDesc, SamplerRef,
    ShaderError, ValueEquiv, ValueId,
};

use crate::descriptor_flow::ResolvedBindings;
use crate::lift::LiftContext;
use crate::ssa::RegKey;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceChoices {
    Heap(ValueId),
    Bindings(Vec<u32>),
}

impl LiftContext<'_> {
    pub fn resolve_resource_if_known(
        &mut self,
        cur_block: BlockId,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
    ) -> Result<Option<ResourceChoices>, ShaderError> {
        let block = self.cur_cfg_block;
        match self
            .descriptor_flow
            .resolve_descriptor_bindings(block, pc, base_sgpr, dwords)?
        {
            ResolvedBindings::Single(binding) => {
                return Ok(Some(ResourceChoices::Bindings(vec![binding])));
            }
            ResolvedBindings::Multi(bindings) => {
                return Ok(Some(ResourceChoices::Bindings(bindings)));
            }
            ResolvedBindings::Fallback => {}
        }
        if self
            .descriptor_flow
            .is_resource_heap_descriptor(block, pc, base_sgpr, dwords)
        {
            let index = self.ssa.read_reg(RegKey::Sgpr(base_sgpr), cur_block);
            return Ok(Some(ResourceChoices::Heap(index)));
        }
        if let Some(&(slot, _)) = self.sgpr_descriptor_slot.get(&base_sgpr) {
            return Ok(Some(ResourceChoices::Bindings(vec![slot])));
        }
        Ok(None)
    }

    pub fn resolve_resource(
        &mut self,
        cur_block: BlockId,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
    ) -> Result<ResourceChoices, ShaderError> {
        if let Some(known) = self.resolve_resource_if_known(cur_block, pc, base_sgpr, dwords)? {
            return Ok(known);
        }
        Ok(ResourceChoices::Bindings(vec![
            self.map_legacy_resource_slot(u32::from(base_sgpr / 4))?,
        ]))
    }
}

bitflags! {
    #[derive(Default, Clone, Copy)]
    struct SpecialBindingFlags: u8 {
        const SAMPLER_HEAP = 1 << 0;
        const GLOBAL_VA_TABLE = 1 << 1;
        const BUFFER_STRIDE_TABLE = 1 << 2;
        const RESOURCE_HEAP_BUFFERS = 1 << 3;
        const RESOURCE_HEAP_SAMPLED_IMAGES = 1 << 4;
        const RESOURCE_HEAP_STORAGE_IMAGES = 1 << 5;
        const RESOURCE_HEAP_STRIDE_TABLE = 1 << 6;
    }
}

#[derive(Default)]
struct UsedBindings {
    read_buffers: BTreeSet<u32>,
    write_buffers: BTreeSet<u32>,
    byte_length_buffers: BTreeSet<u32>,
    sampled_textures: BTreeSet<u32>,
    loaded_textures: BTreeSet<u32>,
    samplers: BTreeSet<u32>,
    special: SpecialBindingFlags,
    storage_textures: BTreeSet<u32>,
}

impl UsedBindings {
    fn record_heap_buffer(&mut self) {
        self.special.insert(
            SpecialBindingFlags::RESOURCE_HEAP_BUFFERS
                | SpecialBindingFlags::RESOURCE_HEAP_STRIDE_TABLE,
        );
    }

    fn record_buffer_read(&mut self, buffer: ResourceRef) {
        match buffer {
            ResourceRef::Binding(binding_index) => self.read_buffers.extend([binding_index]),
            ResourceRef::Heap { .. } => self.record_heap_buffer(),
        }
    }

    fn record_buffer_write(&mut self, buffer: ResourceRef) {
        match buffer {
            ResourceRef::Binding(binding_index) => self.write_buffers.extend([binding_index]),
            ResourceRef::Heap { .. } => self.record_heap_buffer(),
        }
    }

    fn record_guest_address_lookup(&mut self, buffer: ResourceRef) {
        self.special.insert(SpecialBindingFlags::GLOBAL_VA_TABLE);
        if let ResourceRef::Binding(_) = buffer {
            self.special
                .insert(SpecialBindingFlags::BUFFER_STRIDE_TABLE);
        }
    }

    fn record_element_lookup(&mut self, buffer: ResourceRef) {
        self.special.insert(match buffer {
            ResourceRef::Binding(_) => SpecialBindingFlags::BUFFER_STRIDE_TABLE,
            ResourceRef::Heap { .. } => SpecialBindingFlags::RESOURCE_HEAP_STRIDE_TABLE,
        });
    }
}

fn record_used_op(
    op: &IrOp,
    usage: &mut UsedBindings,
    heap_storage_ids: &mut BTreeSet<ValueId>,
    deferred_heap_reads: &mut Vec<ValueId>,
) {
    match *op {
        IrOp::BufferLoad { buffer, .. } => usage.record_buffer_read(buffer),
        IrOp::BufferByteLength { buffer } => {
            usage.record_buffer_read(buffer);
            if let ResourceRef::Binding(binding_index) = buffer {
                usage.byte_length_buffers.extend([binding_index]);
            }
        }
        IrOp::BufferStride { buffer, .. } => usage.record_element_lookup(buffer),
        IrOp::BufferGuestAddress { buffer } => usage.record_guest_address_lookup(buffer),
        IrOp::BufferFormatLoad { buffer, .. } => {
            usage.record_buffer_read(buffer);
            usage.record_element_lookup(buffer);
        }
        IrOp::BufferFormatStore { buffer, .. } => {
            usage.record_buffer_write(buffer);
            usage.record_element_lookup(buffer);
        }
        IrOp::BufferStore { buffer, .. }
        | IrOp::BufferMaskedStore { buffer, .. }
        | IrOp::BufferAtomic { buffer, .. }
        | IrOp::BufferAtomicCompareExchange { buffer, .. } => usage.record_buffer_write(buffer),
        IrOp::GlobalLoad { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::GlobalAtomicCompareExchange { .. } => {
            usage.special.insert(SpecialBindingFlags::GLOBAL_VA_TABLE);
        }
        IrOp::ImageLoad { texture, .. } | IrOp::ImageQuerySize { texture, .. } => match texture {
            ResourceRef::Binding(binding_index) => usage.loaded_textures.extend([binding_index]),
            ResourceRef::Heap { index, .. } => deferred_heap_reads.push(index),
        },
        IrOp::ImageSample {
            texture, sampler, ..
        }
        | IrOp::ImageGather {
            texture, sampler, ..
        }
        | IrOp::ImageQueryLod {
            texture, sampler, ..
        } => {
            match texture {
                ResourceRef::Binding(binding_index) => {
                    usage.sampled_textures.extend([binding_index]);
                }
                ResourceRef::Heap { .. } => usage
                    .special
                    .insert(SpecialBindingFlags::RESOURCE_HEAP_SAMPLED_IMAGES),
            }
            match sampler {
                SamplerRef::Binding(slot) => usage.samplers.extend([slot]),
                SamplerRef::Heap { .. } => usage.special.insert(SpecialBindingFlags::SAMPLER_HEAP),
            }
        }
        IrOp::ImageStore { texture, .. }
        | IrOp::ImageAtomic { texture, .. }
        | IrOp::ImageAtomicCompareExchange { texture, .. } => match texture {
            ResourceRef::Binding(binding_index) => usage.storage_textures.extend([binding_index]),
            ResourceRef::Heap { index, .. } => {
                usage
                    .special
                    .insert(SpecialBindingFlags::RESOURCE_HEAP_STORAGE_IMAGES);
                heap_storage_ids.extend([index]);
            }
        },
        _ => {}
    }
}

fn collect_used_bindings(blocks: &[IrBlock]) -> UsedBindings {
    let mut usage = UsedBindings::default();
    let mut heap_storage_ids: BTreeSet<ValueId> = BTreeSet::new();
    let mut deferred_heap_reads: Vec<ValueId> = Vec::new();
    for block in blocks {
        for inst in &block.instructions {
            record_used_op(
                &inst.op,
                &mut usage,
                &mut heap_storage_ids,
                &mut deferred_heap_reads,
            );
        }
    }
    if deferred_heap_reads.is_empty() {
        return usage;
    }
    let equiv = ValueEquiv::of_blocks(blocks);
    let mut heap_storage_exprs: FxHashSet<ExprId> = FxHashSet::default();
    let mut heap_storage_consts: FxHashSet<u64> = FxHashSet::default();
    for id in heap_storage_ids {
        for source in equiv.joined_sources(id) {
            heap_storage_exprs.extend([equiv.expr_of(source)]);
            if let Some(bits) = equiv.const_uint(source) {
                heap_storage_consts.extend([bits]);
            }
        }
    }
    for index in deferred_heap_reads {
        let is_uav = equiv.joined_sources(index).into_iter().any(|source| {
            heap_storage_exprs.contains(&equiv.expr_of(source))
                || equiv
                    .const_uint(source)
                    .is_some_and(|bits| heap_storage_consts.contains(&bits))
        });
        if !is_uav {
            usage
                .special
                .insert(SpecialBindingFlags::RESOURCE_HEAP_SAMPLED_IMAGES);
        }
    }
    usage
}

fn explicit_bindings_valid(
    explicit: &[ResourceBinding],
    usage: &UsedBindings,
    inline_samplers: &BTreeMap<u32, SamplerDesc>,
) -> bool {
    let mut seen: BTreeMap<(u32, u32), (ResourceKind, BindingCount)> = BTreeMap::new();
    for binding in explicit {
        let key = (binding.set, binding.binding);
        let value = (binding.kind, binding.count);
        if let Some(&existing) = seen.get(&key) {
            if existing != value {
                return false;
            }
        } else {
            seen.extend([(key, value)]);
        }
    }

    let has_kind = |indices: &BTreeSet<u32>, pred: fn(ResourceKind) -> bool| {
        indices
            .iter()
            .all(|&idx| explicit.iter().any(|b| b.binding == idx && pred(b.kind)))
    };
    if !has_kind(&usage.write_buffers, |k| k == ResourceKind::StorageBuffer)
        || !has_kind(&usage.byte_length_buffers, |k| {
            k == ResourceKind::StorageBuffer
        })
        || !has_kind(&usage.read_buffers, |k| {
            matches!(
                k,
                ResourceKind::StorageBuffer
                    | ResourceKind::UniformBuffer
                    | ResourceKind::RootConstants { .. }
            )
        })
        || !has_kind(&usage.storage_textures, |k| {
            k == ResourceKind::StorageTexture
        })
        || !has_kind(&usage.sampled_textures, |k| {
            k == ResourceKind::SampledTexture
        })
        || !has_kind(&usage.loaded_textures, |k| {
            matches!(
                k,
                ResourceKind::SampledTexture | ResourceKind::StorageTexture
            )
        })
    {
        return false;
    }

    usage.samplers.iter().all(|&idx| {
        if inline_samplers.contains_key(&idx) {
            let shadowed_non_set2 = explicit
                .iter()
                .any(|b| b.binding == idx && b.set != 2 && b.kind.is_sampler());
            let set2_conflict = explicit
                .iter()
                .any(|b| b.set == 2 && b.binding == idx && !b.kind.is_sampler());
            !shadowed_non_set2 && !set2_conflict
        } else {
            explicit
                .iter()
                .any(|b| b.binding == idx && b.kind == ResourceKind::Sampler)
        }
    })
}

fn append_special_bindings(bindings: &mut Vec<ResourceBinding>, usage: &UsedBindings) {
    let sp = usage.special;
    if sp.contains(SpecialBindingFlags::SAMPLER_HEAP)
        && !bindings.iter().any(|b| b.kind.is_sampler_heap())
    {
        bindings.push(ResourceBinding::new(
            SAMPLER_HEAP_DESCRIPTOR_SET,
            SAMPLER_HEAP_BINDING,
            ResourceKind::SamplerHeap,
            BindingCount::Unbounded,
        ));
    }
    if sp.contains(SpecialBindingFlags::GLOBAL_VA_TABLE)
        && !bindings.iter().any(|b| b.kind.is_global_va_table())
    {
        bindings.push(ResourceBinding::new(
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            GLOBAL_VA_TABLE_BINDING,
            ResourceKind::GlobalVaTable,
            BindingCount::Fixed(1),
        ));
    }
    if sp.contains(SpecialBindingFlags::BUFFER_STRIDE_TABLE)
        && !bindings.iter().any(|b| b.kind.is_buffer_stride_table())
    {
        bindings.push(ResourceBinding::new(
            BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
            BUFFER_STRIDE_TABLE_BINDING,
            ResourceKind::BufferStrideTable,
            BindingCount::Fixed(1),
        ));
    }
    if sp.contains(SpecialBindingFlags::RESOURCE_HEAP_BUFFERS)
        && !bindings.iter().any(|b| b.kind.is_resource_heap_buffers())
    {
        bindings.push(ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_BUFFER_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapBuffers,
            BindingCount::Unbounded,
        ));
    }
    if sp.contains(SpecialBindingFlags::RESOURCE_HEAP_SAMPLED_IMAGES)
        && !bindings
            .iter()
            .any(|b| b.kind.is_resource_heap_sampled_images())
    {
        bindings.push(ResourceBinding::new(
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapSampledImages,
            BindingCount::Unbounded,
        ));
    }
    if sp.contains(SpecialBindingFlags::RESOURCE_HEAP_STORAGE_IMAGES)
        && !bindings
            .iter()
            .any(|b| b.kind.is_resource_heap_storage_images())
    {
        bindings.push(ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapStorageImages,
            BindingCount::Unbounded,
        ));
    }
    if sp.contains(SpecialBindingFlags::RESOURCE_HEAP_STRIDE_TABLE)
        && !bindings
            .iter()
            .any(|b| b.kind.is_resource_heap_stride_table())
    {
        bindings.push(ResourceBinding::new(
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            RESOURCE_HEAP_STRIDE_BINDING,
            ResourceKind::ResourceHeapStrideTable,
            BindingCount::Fixed(1),
        ));
    }
}

pub fn reconcile_bindings(
    explicit: &[ResourceBinding],
    blocks: &[IrBlock],
    inline_samplers: &BTreeMap<u32, SamplerDesc>,
) -> Vec<ResourceBinding> {
    let usage = collect_used_bindings(blocks);
    if explicit_bindings_valid(explicit, &usage, inline_samplers) {
        let mut attached_inline = BTreeSet::new();
        let mut reconciled: Vec<ResourceBinding> = explicit
            .iter()
            .copied()
            .map(|mut binding| {
                if binding.set == 2
                    && binding.kind.is_sampler()
                    && let Some(&desc) = inline_samplers.get(&binding.binding)
                {
                    binding.kind = ResourceKind::InlineSampler(desc);
                    attached_inline.extend([binding.binding]);
                }
                binding
            })
            .collect();
        for (&slot, &desc) in inline_samplers {
            if usage.samplers.contains(&slot) && !attached_inline.contains(&slot) {
                reconciled.push(ResourceBinding::new(
                    2,
                    slot,
                    ResourceKind::InlineSampler(desc),
                    BindingCount::Fixed(1),
                ));
            }
        }
        append_special_bindings(&mut reconciled, &usage);
        return reconciled;
    }

    let mut bindings = Vec::new();
    for &binding in usage.read_buffers.union(&usage.write_buffers) {
        bindings.push(ResourceBinding::new(
            0,
            binding,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        ));
    }
    for &binding in usage.sampled_textures.union(&usage.loaded_textures) {
        if !usage.sampled_textures.contains(&binding) && usage.storage_textures.contains(&binding) {
            continue;
        }
        bindings.push(ResourceBinding::new(
            1,
            binding,
            ResourceKind::SampledTexture,
            BindingCount::Fixed(1),
        ));
    }
    for &binding in &usage.samplers {
        let kind = inline_samplers
            .get(&binding)
            .copied()
            .map_or(ResourceKind::Sampler, ResourceKind::InlineSampler);
        bindings.push(ResourceBinding::new(
            2,
            binding,
            kind,
            BindingCount::Fixed(1),
        ));
    }
    for &binding in &usage.storage_textures {
        bindings.push(ResourceBinding::new(
            3,
            binding,
            ResourceKind::StorageTexture,
            BindingCount::Fixed(1),
        ));
    }
    append_special_bindings(&mut bindings, &usage);
    bindings
}
