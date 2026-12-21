// SPDX-License-Identifier: MIT

use std::fmt;
use std::sync::OnceLock;

pub struct OnceInit<T> {
    inner: OnceLock<T>,
}

impl<T> OnceInit<T> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: OnceLock::new(),
        }
    }

    pub fn get_or_init<F>(&self, init: F) -> &T
    where
        F: FnOnce() -> T,
    {
        self.inner.get_or_init(init)
    }

    #[must_use]
    pub fn get(&self) -> Option<&T> {
        self.inner.get()
    }
}

impl<T> Default for OnceInit<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: fmt::Debug> fmt::Debug for OnceInit<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("OnceInit").field(&self.inner.get()).finish()
    }
}
