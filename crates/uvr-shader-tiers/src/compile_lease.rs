// SPDX-License-Identifier: MIT

use uvr_actor::WeakActorHandle;

use crate::worker_types::{CompileKey, CoordMessage};

pub enum CompileAdmission {
    Granted(CompileLease),
    InFlightFinished,
}

pub struct CompileLease {
    key: CompileKey,
    weak_coord: WeakActorHandle<CoordMessage>,
}

impl CompileLease {
    pub(crate) const fn new(key: CompileKey, weak_coord: WeakActorHandle<CoordMessage>) -> Self {
        Self { key, weak_coord }
    }
}

impl Drop for CompileLease {
    fn drop(&mut self) {
        if let Err(err) = self
            .weak_coord
            .tell(CoordMessage::ReleaseLease { key: self.key })
        {
            eprintln!(
                "uvr-shader-tiers: compile coordinator stopped before releasing lease {}: {err}",
                self.key.digest()
            );
        }
    }
}
