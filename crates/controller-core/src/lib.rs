// SPDX-License-Identifier: MIT
pub mod cli;
pub mod error;
pub mod guest_session;
pub mod host_session;
pub mod module;
pub mod protocol;
pub mod sys;
pub mod token;
pub mod vm_dir;

#[cfg(test)]
mod tests;

pub use error::{CoreError, ModuleError, ProtocolError};
pub use guest_session::serve_guest_session;
pub use host_session::{
    MAX_OUTBOUND_BYTES, MAX_PENDING_CLIENTS, accept_authenticated_client, serve_host_session,
};
pub use module::{
    GuestConfig, GuestModule, GuestModuleBuilder, GuestModuleFactory, HostConfig, HostEvent,
    HostModule, HostModuleBuilder, HostModuleFactory,
};
pub use protocol::{
    FRAME_HEADER_BYTES, Frame, FrameDecoder, HELLO_FRAME_BYTES, MAX_PAYLOAD_BYTES, MessageType,
    PROTOCOL_VERSION, TOKEN_LENGTH, constant_time_eq, decode_frame, decode_hello_frame,
    encode_frame,
};
pub use sys::{InotifyEvent, InotifyWatcher, SignalWatcher};
pub use token::{create_token_file, read_token_file};
pub use vm_dir::{VmDirWatch, open_vm_dir_watch};
