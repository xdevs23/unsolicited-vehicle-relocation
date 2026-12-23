// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferHandle, DescriptorBindingWrite, DescriptorResourceRef, RecordedGpuOp};
use uvr_guest_mem::GuestBuffer;

use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE};
use crate::tests::mock_gfx::MockGpuState;

pub(crate) struct PageAlignedGuestBuffer {
    backing: GuestBuffer,
    head_pad: usize,
}

impl PageAlignedGuestBuffer {
    pub(crate) fn new(pages: usize) -> Self {
        let backing = GuestBuffer::new_zeroed((pages + 1) * BUFFER_SYNC_PAGE_LEN)
            .unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"));
        let va = backing.addr().next_multiple_of(BUFFER_SYNC_PAGE_SIZE);
        let head_pad = usize::try_from(va - backing.addr())
            .unwrap_or_else(|err| panic!("page padding overflow: {err}"));
        Self { backing, head_pad }
    }

    pub(crate) fn va(&self) -> u64 {
        self.backing.addr().next_multiple_of(BUFFER_SYNC_PAGE_SIZE)
    }

    pub(crate) fn write_at(&self, offset: usize, bytes: &[u8]) -> bool {
        self.backing.write_at(self.head_pad + offset, bytes)
    }
}

pub(crate) fn uploaded_bytes_at(
    snap: &MockGpuState,
    buffer: BufferHandle,
    offset: u64,
    len: usize,
) -> Vec<u8> {
    let start = usize::try_from(offset).unwrap_or_else(|err| panic!("offset overflow: {err}"));
    let mut contents = vec![None; start + len];
    for (_, upload_offset, bytes) in snap.uploads.iter().filter(|(dst, ..)| *dst == buffer) {
        let base = usize::try_from(*upload_offset)
            .unwrap_or_else(|err| panic!("upload offset overflow: {err}"));
        for (slot, &byte) in contents.iter_mut().skip(base).zip(bytes) {
            *slot = Some(byte);
        }
    }
    contents[start..]
        .iter()
        .map(|slot| slot.unwrap_or_else(|| panic!("bound bytes were never uploaded")))
        .collect()
}

pub(crate) fn uploaded_descriptor_bytes(
    snap: &MockGpuState,
    writes: &[DescriptorBindingWrite],
    buffer: BufferHandle,
    len: usize,
) -> (u64, Vec<u8>) {
    let Some(offset) = writes.iter().find_map(|write| match write.resource {
        DescriptorResourceRef::Buffer {
            buffer: bound,
            offset,
            ..
        } if bound == buffer => Some(offset),
        _ => None,
    }) else {
        panic!("descriptor writes must bind the uploaded buffer");
    };
    (offset, uploaded_bytes_at(snap, buffer, offset, len))
}

pub(crate) fn uploaded_vertex_bytes(snap: &MockGpuState, len: usize) -> Vec<Vec<u8>> {
    snap.submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindVertexBuffers { buffers, .. } => Some(buffers),
            _ => None,
        })
        .flatten()
        .map(|bind| uploaded_bytes_at(snap, bind.buffer, bind.offset, len))
        .collect()
}
