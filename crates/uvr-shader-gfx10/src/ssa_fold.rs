// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_shader_core::{IrType, ScalarType, ValueId};

use crate::dense_val::{DenseValMap, DenseValSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegKey {
    Sgpr(u8),
    Vgpr(u8),
    Ttmp(u8),
    Scc,
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    M0,
    CfgRoute(u32),
}

impl RegKey {
    #[must_use]
    pub const fn canonical_scalar(self) -> ScalarType {
        match self {
            Self::Scc => ScalarType::Bool,
            Self::Sgpr(_)
            | Self::Vgpr(_)
            | Self::Ttmp(_)
            | Self::VccLo
            | Self::VccHi
            | Self::ExecLo
            | Self::ExecHi
            | Self::M0
            | Self::CfgRoute(_) => ScalarType::U32,
        }
    }

    #[must_use]
    pub const fn canonical_type(self) -> IrType {
        IrType::Scalar(self.canonical_scalar())
    }
}

#[derive(Clone, Copy)]
pub enum InstLoc {
    Entry(usize),
    Block(usize, usize),
}

#[derive(Default)]
pub struct SsaFoldCache {
    const_cache: HashMap<(ScalarType, u64), ValueId>,
    const_values: DenseValMap<u64>,
    bitcast_source: DenseValMap<ValueId>,
    u64_to_pair: DenseValMap<(ValueId, ValueId)>,
    split_pair_to_u64: HashMap<(ValueId, ValueId), ValueId>,
    inst_loc: DenseValMap<InstLoc>,
    mbcnt_lo_full: DenseValSet,
    entry_lane_id: Option<ValueId>,
    entry_lane_id_u64: Option<ValueId>,
}

impl SsaFoldCache {
    #[must_use]
    pub fn get_const(&self, scalar: ScalarType, bits: u64) -> Option<ValueId> {
        self.const_cache.get(&(scalar, bits)).copied()
    }

    pub fn record_const(&mut self, scalar: ScalarType, bits: u64, id: ValueId) {
        self.const_cache.extend([((scalar, bits), id)]);
        self.const_values.insert(id, bits);
    }

    #[must_use]
    pub fn const_bits(&self, val: ValueId) -> Option<u64> {
        self.const_values.get(val)
    }

    pub fn record_bitcast(&mut self, id: ValueId, src: ValueId) {
        self.bitcast_source.insert(id, src);
    }

    #[must_use]
    pub fn bitcast_source(&self, val: ValueId) -> Option<ValueId> {
        self.bitcast_source.get(val)
    }

    #[must_use]
    pub fn u64_pair(&self, val: ValueId) -> Option<(ValueId, ValueId)> {
        self.u64_to_pair.get(val)
    }

    pub fn record_u64_pair(&mut self, val: ValueId, pair: (ValueId, ValueId)) {
        self.u64_to_pair.insert(val, pair);
    }

    #[must_use]
    pub fn split_u64_source(&self, lo: ValueId, hi: ValueId) -> Option<ValueId> {
        self.split_pair_to_u64.get(&(lo, hi)).copied()
    }

    pub fn record_split_u64(&mut self, lo: ValueId, hi: ValueId, val: ValueId) {
        self.split_pair_to_u64.extend([((lo, hi), val)]);
    }

    pub fn record_inst_loc(&mut self, id: ValueId, loc: InstLoc) {
        self.inst_loc.insert(id, loc);
    }

    #[must_use]
    pub fn inst_loc(&self, val: ValueId) -> Option<InstLoc> {
        self.inst_loc.get(val)
    }

    pub fn record_mbcnt_lo_full(&mut self, id: ValueId) {
        self.mbcnt_lo_full.insert(id);
    }

    #[must_use]
    pub fn is_mbcnt_lo_full(&self, val: ValueId) -> bool {
        self.mbcnt_lo_full.contains(val)
    }

    #[must_use]
    pub const fn entry_lane_id(&self) -> Option<ValueId> {
        self.entry_lane_id
    }

    pub const fn set_entry_lane_id(&mut self, id: ValueId) {
        self.entry_lane_id = Some(id);
    }

    #[must_use]
    pub const fn entry_lane_id_u64(&self) -> Option<ValueId> {
        self.entry_lane_id_u64
    }

    pub const fn set_entry_lane_id_u64(&mut self, id: ValueId) {
        self.entry_lane_id_u64 = Some(id);
    }
}
