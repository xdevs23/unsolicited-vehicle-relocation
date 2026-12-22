// SPDX-License-Identifier: MIT

pub mod access;
pub mod buffer;
pub mod dirty_track;
pub mod error;
pub mod guid;
pub mod maps;
pub mod strings;
mod vm_io;
pub mod vm_write;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_dirty_track;
#[cfg(test)]
mod tests_streaming;

pub use access::{
    arg_u32, arg_u32_at, copy_nonoverlapping, read_aligned, read_bytes, read_f32, read_f32_slice,
    read_slice, read_u32, read_u64, read_u64_slice, read_unaligned, try_read_into,
    try_read_into_partial, try_read_prefix, try_read_slice, validate_ptr_alignment, validate_range,
    write_aligned, write_bytes, write_f32, write_f32_slice, write_slice, write_u32, write_u64,
    write_u64_slice, write_unaligned,
};
pub use buffer::GuestBuffer;
pub use dirty_track::PageDirtyTracker;
pub use error::GuestMemError;
pub use guid::{Guid, format_guid_bytes, write_guid_fmt};
pub use maps::ReadableVmaMap;
pub use strings::{read_com_proxy_handle, read_cstr_ascii, read_utf16_nul};
pub use vm_io::os_page_size;
pub use vm_write::try_write_bytes;
