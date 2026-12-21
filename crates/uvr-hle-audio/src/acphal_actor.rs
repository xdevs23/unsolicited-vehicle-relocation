// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU64;

use uvr_actor::{Actor, ActorHandle, Flow, Intake, ReplySender, spawn};

use crate::apu_mmap::{ApuBlock, ApuHeap, MappedApuRegion, PowerOfTwoAlignment, ShapeRegionEntry};
use crate::error::{AudioActorRole, AudioError};
use crate::shape::{AcpHalSession, allocate_shape_context_block, release_shape_context_block};
use crate::shape_cmd::{AcpHalComCommand, handle_acphal_com_command};
use crate::shape_xma::ShapeXmaTable;

const ACP_HANDLE_PREFIX: u64 = 0x4143_5000_0000_0000;
const APU_ADDR_BASE: u32 = 0x0010_0000;

pub(crate) struct AcpHalState {
    pub(crate) hal_sessions: HashMap<u64, AcpHalSession>,
    pub(crate) shape_regions: BTreeMap<u64, ShapeRegionEntry>,
    pub(crate) xma_table: Option<ShapeXmaTable>,
    pub(crate) heaps: Vec<ApuHeap>,
    allocations: HashMap<u64, ApuBlock>,
    next_apu_base: u32,
}

impl AcpHalState {
    fn new() -> Self {
        Self {
            hal_sessions: HashMap::new(),
            shape_regions: BTreeMap::new(),
            xma_table: None,
            heaps: Vec::new(),
            allocations: HashMap::new(),
            next_apu_base: APU_ADDR_BASE,
        }
    }

    pub(crate) fn resolve_apu_va_range(&self, apu_addr: u32, byte_len: u64) -> Option<u64> {
        if apu_addr == 0 || byte_len == 0 {
            return None;
        }
        self.heaps
            .iter()
            .find_map(|h| {
                let va = h.apu_to_va(apu_addr)?;
                h.region.contains_range(va, byte_len).then_some(va)
            })
            .or_else(|| {
                self.shape_regions.values().find_map(|e| {
                    let va = e.apu_to_va(apu_addr)?;
                    e.region.contains_range(va, byte_len).then_some(va)
                })
            })
    }

    fn va_to_apu(&self, va: u64) -> Option<u32> {
        self.heaps
            .iter()
            .find_map(|h| h.va_to_apu(va))
            .or_else(|| self.shape_regions.values().find_map(|e| e.va_to_apu(va)))
    }

    fn apu_to_va(&self, apu_addr: u32) -> Option<u64> {
        self.heaps
            .iter()
            .find_map(|h| h.apu_to_va(apu_addr))
            .or_else(|| {
                self.shape_regions
                    .values()
                    .find_map(|e| e.apu_to_va(apu_addr))
            })
    }
}

pub(crate) enum AcpHalCommand {
    CreateHal {
        reply: ReplySender<Result<u64, AudioError>>,
    },
    AllocateShapeContexts {
        desc_ptr: u64,
        reply: ReplySender<Result<(), AudioError>>,
    },
    ReleaseShapeContexts {
        contexts_ptr: u64,
        reply: ReplySender<Result<(), AudioError>>,
    },
    CreateHeap {
        region: MappedApuRegion,
        size_u32: u32,
        reply: ReplySender<Result<(), AudioError>>,
    },
    ApuAlloc {
        size: NonZeroU64,
        alignment: PowerOfTwoAlignment,
        reply: ReplySender<Result<(u64, u32), AudioError>>,
    },
    RollbackApuAlloc {
        va: u64,
    },
    ApuFree {
        va: u64,
        reply: ReplySender<Result<(), AudioError>>,
    },
    MapVirtualAddress {
        va: u64,
        reply: ReplySender<u64>,
    },
    MapApuAddress {
        apu_addr: u32,
        reply: ReplySender<u64>,
    },
    IsVirtualAddressValid {
        va: u64,
        align_u32: u32,
        reply: ReplySender<bool>,
    },
    Com(AcpHalComCommand),
    ReleaseCom {
        handle: u64,
        reply: ReplySender<()>,
    },
}

struct AcpHalActor {
    next_handle: u64,
    state: AcpHalState,
}

impl AcpHalActor {
    fn new() -> Self {
        Self {
            next_handle: 1,
            state: AcpHalState::new(),
        }
    }

    fn alloc_hal_handle(&mut self) -> u64 {
        let seq = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        ACP_HANDLE_PREFIX | (seq & 0x0000_00FF_FFFF_FFFF)
    }

    fn allocate_shape_contexts(&mut self, desc_ptr: u64) -> Result<(), AudioError> {
        let apu_base = self.state.next_apu_base;
        let allocated = allocate_shape_context_block(desc_ptr, apu_base)?;
        if let Some(mapped) = allocated.region {
            let base = mapped.base();
            if self.state.shape_regions.contains_key(&base) {
                return Err(AudioError::Overflow);
            }
            let entry = ShapeRegionEntry {
                region: mapped,
                apu_base,
            };
            self.state
                .shape_regions
                .extend(std::iter::once((base, entry)));
        }
        self.state.next_apu_base = allocated.next_apu_base;
        if let Some(xma_table) = allocated.xma_table {
            self.state.xma_table = Some(xma_table);
        }
        Ok(())
    }

    fn apu_alloc(
        &mut self,
        size: NonZeroU64,
        alignment: PowerOfTwoAlignment,
    ) -> Result<(u64, u32), AudioError> {
        let mut allocated = None;
        for (heap_index, heap) in self.state.heaps.iter_mut().enumerate() {
            if let Some((va, apu_addr)) = heap.allocate(size, alignment) {
                allocated = Some((heap_index, va, apu_addr));
                break;
            }
        }
        let Some((heap_index, va, apu_addr)) = allocated else {
            return Err(AudioError::OutOfMemory);
        };
        match self.state.allocations.entry(va) {
            Entry::Vacant(vacant) => {
                let recorded_va = *vacant
                    .insert_entry(ApuBlock {
                        heap_index,
                        raw_start: va,
                        raw_size: size,
                    })
                    .key();
                Ok((recorded_va, apu_addr))
            }
            Entry::Occupied(_) => {
                self.state.heaps[heap_index].release(va, size);
                Err(AudioError::Overflow)
            }
        }
    }

    fn release_block(&mut self, va: u64) -> bool {
        let Some(block) = self.state.allocations.remove(&va) else {
            return false;
        };
        if let Some(heap) = self.state.heaps.get_mut(block.heap_index) {
            heap.release(block.raw_start, block.raw_size);
        }
        true
    }
}

impl Actor for AcpHalActor {
    type Message = AcpHalCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            AcpHalCommand::CreateHal { reply } => {
                let candidate = self.alloc_hal_handle();
                let res = match self.state.hal_sessions.entry(candidate) {
                    Entry::Vacant(vacant) => Ok(*vacant.insert_entry(AcpHalSession::new()).key()),
                    Entry::Occupied(_) => Err(AudioError::Overflow),
                };
                reply.send(res);
            }
            AcpHalCommand::AllocateShapeContexts { desc_ptr, reply } => {
                reply.send(self.allocate_shape_contexts(desc_ptr));
            }
            AcpHalCommand::ReleaseShapeContexts {
                contexts_ptr,
                reply,
            } => {
                let AcpHalState {
                    shape_regions,
                    xma_table,
                    ..
                } = &mut self.state;
                reply.send(release_shape_context_block(
                    contexts_ptr,
                    shape_regions,
                    xma_table,
                ));
            }
            AcpHalCommand::CreateHeap {
                region,
                size_u32,
                reply,
            } => {
                let apu_base = self.state.next_apu_base;
                let res = if let Some(next_base) = apu_base.checked_add(size_u32) {
                    self.state.next_apu_base = next_base;
                    self.state.heaps.push(ApuHeap::new(region, apu_base));
                    Ok(())
                } else {
                    Err(AudioError::OutOfMemory)
                };
                reply.send(res);
            }
            AcpHalCommand::ApuAlloc {
                size,
                alignment,
                reply,
            } => {
                reply.send(self.apu_alloc(size, alignment));
            }
            AcpHalCommand::RollbackApuAlloc { va } => {
                if !self.release_block(va) {
                    eprintln!("uvr-hle-audio: rollback could not locate APU block 0x{va:x}");
                }
            }
            AcpHalCommand::ApuFree { va, reply } => {
                let res = if self.release_block(va) {
                    Ok(())
                } else {
                    Err(AudioError::InvalidHandle)
                };
                reply.send(res);
            }
            AcpHalCommand::MapVirtualAddress { va, reply } => {
                reply.send(self.state.va_to_apu(va).map_or(0, u64::from));
            }
            AcpHalCommand::MapApuAddress { apu_addr, reply } => {
                reply.send(self.state.apu_to_va(apu_addr).unwrap_or(0));
            }
            AcpHalCommand::IsVirtualAddressValid {
                va,
                align_u32,
                reply,
            } => {
                let valid = self
                    .state
                    .va_to_apu(va)
                    .is_some_and(|apu| align_u32 == 0 || apu.is_multiple_of(align_u32));
                reply.send(valid);
            }
            AcpHalCommand::Com(cmd) => {
                handle_acphal_com_command(&mut self.state, cmd);
            }
            AcpHalCommand::ReleaseCom { handle, reply } => {
                drop(self.state.hal_sessions.remove(&handle));
                reply.send(());
            }
        }
        Flow::Continue
    }
}

pub(crate) struct AcpHalInner {
    actor: Option<ActorHandle<AcpHalCommand>>,
}

impl AcpHalInner {
    pub(crate) fn new() -> Self {
        let actor = match spawn("uvr-acphal", Intake::unbounded(), AcpHalActor::new()) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to spawn acphal actor: {err}");
                None
            }
        };
        Self { actor }
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, AudioError>
    where
        F: FnOnce(ReplySender<R>) -> AcpHalCommand,
        R: Send + 'static,
    {
        let Some(actor) = &self.actor else {
            return Err(AudioError::ActorUnavailable {
                actor: AudioActorRole::AcpHal,
            });
        };
        actor
            .ask(build)
            .map_err(|source| AudioError::ActorAskFailed {
                actor: AudioActorRole::AcpHal,
                source,
            })
    }

    pub(crate) fn tell(&self, command: AcpHalCommand) {
        if let Some(actor) = &self.actor
            && let Err(err) = actor.tell(command)
        {
            eprintln!("uvr-hle-audio: acphal actor tell failed: {err}");
        }
    }
}

impl Drop for AcpHalInner {
    fn drop(&mut self) {
        if let Some(actor) = &self.actor
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-hle-audio: acphal actor stop failed: {err}");
        }
    }
}
