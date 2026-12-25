// SPDX-License-Identifier: MIT

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheControl {
    pub glc: bool,
    pub dlc: bool,
}

impl CacheControl {
    #[must_use]
    pub const fn is_coherent(self) -> bool {
        self.glc || self.dlc
    }

    #[must_use]
    pub const fn atomic_returns_old_value(self) -> bool {
        self.glc
    }
}
