// SPDX-License-Identifier: MIT
use std::fs;
use std::os::fd::AsRawFd;
use std::path::Path;

use crate::error::CoreError;
use crate::protocol::TOKEN_LENGTH;
use crate::sys::{
    O_CLOEXEC, O_CREAT, O_EXCL, O_NOFOLLOW, O_WRONLY, fchmod_fd, fill_random, open_fd,
    write_all_fd,
};

pub fn create_token_file(path: &Path) -> Result<[u8; TOKEN_LENGTH], CoreError> {
    let flags = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC;
    let fd = open_fd(path, flags, 0o600).map_err(|err| CoreError::io("create token file", err))?;

    let mut token = [0u8; TOKEN_LENGTH];
    let result = fill_random(&mut token)
        .and_then(|()| fchmod_fd(fd.as_raw_fd(), 0o600))
        .and_then(|()| write_all_fd(fd.as_raw_fd(), &token));

    drop(fd);
    if let Err(err) = result {
        if let Err(unlink_err) = fs::remove_file(path) {
            eprintln!(
                "controller-core: failed to remove partial token file {}: {unlink_err}",
                path.display()
            );
        }
        return Err(CoreError::io("write token file", err));
    }
    Ok(token)
}

pub fn read_token_file(path: &Path) -> Result<[u8; TOKEN_LENGTH], CoreError> {
    let bytes = fs::read(path).map_err(|err| CoreError::io("read token file", err))?;
    let Ok(token) = <[u8; TOKEN_LENGTH]>::try_from(bytes.as_slice()) else {
        return Err(CoreError::TokenFileInvalidLength {
            path: path.to_path_buf(),
            len: bytes.len(),
        });
    };
    Ok(token)
}
