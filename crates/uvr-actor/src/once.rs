// SPDX-License-Identifier: MIT

use std::fmt;
use std::sync::{Mutex, OnceLock};

use crate::sync::lock_unpoisoned;

pub struct OnceInit<T> {
    inner: OnceLock<T>,
    init_lock: Mutex<()>,
}

impl<T> OnceInit<T> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: OnceLock::new(),
            init_lock: Mutex::new(()),
        }
    }

    pub fn get_or_init<F>(&self, init: F) -> &T
    where
        F: FnOnce() -> T,
    {
        if let Some(value) = self.inner.get() {
            return value;
        }
        let guard = lock_unpoisoned(&self.init_lock);
        let stored = self.inner.get_or_init(init);
        drop(guard);
        stored
    }

    pub fn get_or_try_init<F, E>(&self, init: F) -> Result<&T, E>
    where
        F: FnOnce() -> Result<T, E>,
    {
        if let Some(value) = self.inner.get() {
            return Ok(value);
        }
        let guard = lock_unpoisoned(&self.init_lock);
        if let Some(value) = self.inner.get() {
            drop(guard);
            return Ok(value);
        }
        match init() {
            Ok(value) => {
                let stored = self.inner.get_or_init(|| value);
                drop(guard);
                Ok(stored)
            }
            Err(err) => {
                drop(guard);
                Err(err)
            }
        }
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
