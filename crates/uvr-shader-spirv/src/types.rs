// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use rspirv::dr::Builder;
use spirv::{MemorySemantics, Scope, StorageClass, Word};
use uvr_shader_core::{EmissionErrorKind, IrType, ScalarType, ShaderError, ShaderStage, WaveSize};

pub const WAVE32_LANES: u32 = WaveSize::Wave32.lanes();
pub const WAVE64_LANES: u32 = WaveSize::Wave64.lanes();
pub const WAVE32_MASK: u32 = WAVE32_LANES - 1;
pub const WAVE32_SHIFT: u32 = WAVE32_LANES.trailing_zeros();
pub const WAVE64_SHIFT: u32 = WAVE64_LANES.trailing_zeros();

const fn low_u16(bits: u64) -> u16 {
    let bytes = bits.to_le_bytes();
    u16::from_le_bytes([bytes[0], bytes[1]])
}

const fn low_u32(bits: u64) -> u32 {
    let bytes = bits.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn is_normal_float(scalar: ScalarType, bits: u64) -> bool {
    match scalar {
        ScalarType::F16 => matches!((low_u16(bits) >> 10) & 0x1F, 0x01..=0x1E),
        ScalarType::F32 => f32::from_bits(low_u32(bits)).is_normal(),
        ScalarType::F64 => f64::from_bits(bits).is_normal(),
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmittedValue {
    Single(Word),
    Dual { lo: Word, hi: Word },
}

impl EmittedValue {
    #[must_use]
    pub const fn lo(self) -> Word {
        match self {
            Self::Single(w) => w,
            Self::Dual { lo, .. } => lo,
        }
    }

    #[must_use]
    pub const fn hi(self) -> Word {
        match self {
            Self::Single(w) => w,
            Self::Dual { hi, .. } => hi,
        }
    }

    #[must_use]
    pub const fn is_dual(self) -> bool {
        matches!(self, Self::Dual { .. })
    }
}

#[must_use]
pub fn f16_bits_to_f32_bits(bits: u16) -> u32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return sign;
        }
        let mut mant = frac;
        let mut shift = 0u32;
        while (mant & 0x0400) == 0 {
            mant <<= 1;
            shift += 1;
        }
        let f32_exp = (127 - 14 - shift) << 23;
        let f32_frac = (mant & 0x03FF) << 13;
        return sign | f32_exp | f32_frac;
    }
    if exp == 0x1F {
        let f32_frac = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return sign | 0x7F80_0000 | f32_frac;
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    let f32_frac = frac << 13;
    sign | f32_exp | f32_frac
}

pub struct TypeCache {
    stage: ShaderStage,
    native_f16: bool,
    native_i16: bool,
    glsl_ext: Word,
    void_ty: Option<Word>,
    scalars: BTreeMap<ScalarType, Word>,
    vectors: BTreeMap<(u8, ScalarType), Word>,
    pointers: BTreeMap<(StorageClass, Word), Word>,
    mul_ext_structs: BTreeMap<ScalarType, Word>,
    bool_consts: [Option<Word>; 2],
    consts_32: BTreeMap<(ScalarType, u32), Word>,
    consts_64: BTreeMap<(ScalarType, u64), Word>,
    nonzero_float_consts: BTreeSet<Word>,
}

impl TypeCache {
    #[must_use]
    pub fn new(stage: ShaderStage, has_float16: bool, has_int16: bool, glsl_ext: Word) -> Self {
        Self {
            stage,
            native_f16: has_float16,
            native_i16: has_int16,
            glsl_ext,
            void_ty: None,
            scalars: BTreeMap::new(),
            vectors: BTreeMap::new(),
            pointers: BTreeMap::new(),
            mul_ext_structs: BTreeMap::new(),
            bool_consts: [None, None],
            consts_32: BTreeMap::new(),
            consts_64: BTreeMap::new(),
            nonzero_float_consts: BTreeSet::new(),
        }
    }

    #[must_use]
    pub const fn glsl_ext(&self) -> Word {
        self.glsl_ext
    }

    #[must_use]
    pub const fn lower_scalar(&self, scalar: ScalarType) -> ScalarType {
        match scalar {
            ScalarType::F16 if !self.native_f16 => ScalarType::F32,
            ScalarType::I16 if !self.native_i16 => ScalarType::I32,
            ScalarType::U16 if !self.native_i16 => ScalarType::U32,
            other => other,
        }
    }

    #[must_use]
    pub const fn lower_type(&self, ty: IrType) -> IrType {
        match ty {
            IrType::Void => IrType::Void,
            IrType::Scalar(s) => IrType::Scalar(self.lower_scalar(s)),
            IrType::Vector { lanes, scalar } => IrType::Vector {
                lanes,
                scalar: self.lower_scalar(scalar),
            },
        }
    }

    #[must_use]
    pub fn void_ty(&mut self, builder: &mut Builder) -> Word {
        *self.void_ty.get_or_insert_with(|| builder.type_void())
    }

    #[must_use]
    pub fn scalar_ty(&mut self, builder: &mut Builder, scalar: ScalarType) -> Word {
        let lowered = self.lower_scalar(scalar);
        if let Some(&id) = self.scalars.get(&lowered) {
            return id;
        }
        let id = match lowered {
            ScalarType::Bool => builder.type_bool(),
            ScalarType::I16 => builder.type_int(16, 1),
            ScalarType::U16 => builder.type_int(16, 0),
            ScalarType::F16 => builder.type_float(16, None),
            ScalarType::I32 => builder.type_int(32, 1),
            ScalarType::U32 => builder.type_int(32, 0),
            ScalarType::F32 => builder.type_float(32, None),
            ScalarType::I64 => builder.type_int(64, 1),
            ScalarType::U64 => builder.type_int(64, 0),
            ScalarType::F64 => builder.type_float(64, None),
        };
        self.scalars.extend([(lowered, id)]);
        id
    }

    pub fn vector_ty(
        &mut self,
        builder: &mut Builder,
        lanes: u8,
        scalar: ScalarType,
    ) -> Result<Word, ShaderError> {
        if !(2..=4).contains(&lanes) {
            return Err(ShaderError::EmissionFailed {
                stage: self.stage,
                reason: EmissionErrorKind::UnsupportedOperation,
            });
        }
        let lowered = self.lower_scalar(scalar);
        let key = (lanes, lowered);
        if let Some(&id) = self.vectors.get(&key) {
            return Ok(id);
        }
        let elem = self.scalar_ty(builder, lowered);
        let id = builder.type_vector(elem, u32::from(lanes));
        self.vectors.extend([(key, id)]);
        Ok(id)
    }

    pub fn ir_type(&mut self, builder: &mut Builder, ty: IrType) -> Result<Word, ShaderError> {
        match ty {
            IrType::Void => Ok(self.void_ty(builder)),
            IrType::Scalar(s) => Ok(self.scalar_ty(builder, s)),
            IrType::Vector { lanes, scalar } => self.vector_ty(builder, lanes, scalar),
        }
    }

    #[must_use]
    pub fn pointer_ty(
        &mut self,
        builder: &mut Builder,
        storage_class: StorageClass,
        pointee: Word,
    ) -> Word {
        let key = (storage_class, pointee);
        if let Some(&id) = self.pointers.get(&key) {
            return id;
        }
        let id = builder.type_pointer(None, storage_class, pointee);
        self.pointers.extend([(key, id)]);
        id
    }

    #[must_use]
    pub fn mul_extended_struct_ty(&mut self, builder: &mut Builder, scalar: ScalarType) -> Word {
        let lowered = self.lower_scalar(scalar);
        if let Some(&id) = self.mul_ext_structs.get(&lowered) {
            return id;
        }
        let elem = self.scalar_ty(builder, lowered);
        let id = builder.id();
        let res = builder.type_struct_id(Some(id), [elem, elem]);
        self.mul_ext_structs.extend([(lowered, res)]);
        res
    }

    #[must_use]
    pub fn const_bool(&mut self, builder: &mut Builder, value: bool) -> Word {
        let slot = usize::from(value);
        if let Some(id) = self.bool_consts[slot] {
            return id;
        }
        let bool_ty = self.scalar_ty(builder, ScalarType::Bool);
        let id = if value {
            builder.constant_true(bool_ty)
        } else {
            builder.constant_false(bool_ty)
        };
        self.bool_consts[slot] = Some(id);
        id
    }

    #[must_use]
    pub fn is_const_bool(&self, word: Word, value: bool) -> bool {
        self.bool_consts[usize::from(value)] == Some(word)
    }

    #[must_use]
    pub fn is_nonzero_float_const(&self, word: Word) -> bool {
        self.nonzero_float_consts.contains(&word)
    }

    fn record_nonzero_float_const(&mut self, scalar: ScalarType, bits: u64, word: Word) {
        if is_normal_float(scalar, bits) {
            self.nonzero_float_consts.extend([word]);
        }
    }

    #[must_use]
    pub fn const_u32(&mut self, builder: &mut Builder, value: u32) -> Word {
        self.const_bit32(builder, ScalarType::U32, value)
    }

    #[must_use]
    pub fn const_i32(&mut self, builder: &mut Builder, value: i32) -> Word {
        self.const_bit32(
            builder,
            ScalarType::I32,
            u32::from_ne_bytes(value.to_ne_bytes()),
        )
    }

    #[must_use]
    pub fn const_f32(&mut self, builder: &mut Builder, value: f32) -> Word {
        self.const_bit32(builder, ScalarType::F32, value.to_bits())
    }

    #[must_use]
    pub fn const_u64(&mut self, builder: &mut Builder, value: u64) -> Word {
        self.const_bit64(builder, ScalarType::U64, value)
    }

    #[must_use]
    fn const_bit32(&mut self, builder: &mut Builder, scalar: ScalarType, bits: u32) -> Word {
        let lowered = self.lower_scalar(scalar);
        let key = (lowered, bits);
        if let Some(&id) = self.consts_32.get(&key) {
            return id;
        }
        let ty = self.scalar_ty(builder, lowered);
        let id = builder.constant_bit32(ty, bits);
        self.consts_32.extend([(key, id)]);
        self.record_nonzero_float_const(lowered, u64::from(bits), id);
        id
    }

    #[must_use]
    fn const_bit64(&mut self, builder: &mut Builder, scalar: ScalarType, bits: u64) -> Word {
        let lowered = self.lower_scalar(scalar);
        let key = (lowered, bits);
        if let Some(&id) = self.consts_64.get(&key) {
            return id;
        }
        let ty = self.scalar_ty(builder, lowered);
        let id = builder.constant_bit64(ty, bits);
        self.consts_64.extend([(key, id)]);
        self.record_nonzero_float_const(lowered, bits, id);
        id
    }

    pub fn const_scalar(
        &mut self,
        builder: &mut Builder,
        orig_scalar: ScalarType,
        bits: u64,
    ) -> Word {
        match orig_scalar {
            ScalarType::Bool => self.const_bool(builder, bits != 0),
            ScalarType::F16 => {
                let half = low_u16(bits);
                if self.native_f16 {
                    self.const_bit32(builder, ScalarType::F16, u32::from(half))
                } else {
                    self.const_bit32(builder, ScalarType::F32, f16_bits_to_f32_bits(half))
                }
            }
            ScalarType::I16 => {
                let raw16 = low_u16(bits);
                if self.native_i16 {
                    self.const_bit32(builder, ScalarType::I16, u32::from(raw16))
                } else {
                    let sext = i32::from(i16::from_ne_bytes(raw16.to_ne_bytes()));
                    self.const_i32(builder, sext)
                }
            }
            ScalarType::U16 => {
                let raw16 = low_u16(bits);
                if self.native_i16 {
                    self.const_bit32(builder, ScalarType::U16, u32::from(raw16))
                } else {
                    self.const_u32(builder, u32::from(raw16))
                }
            }
            ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => {
                self.const_bit32(builder, orig_scalar, low_u32(bits))
            }
            ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => {
                self.const_bit64(builder, orig_scalar, bits)
            }
        }
    }

    pub fn const_splat_lowered_int(
        &mut self,
        builder: &mut Builder,
        ty: IrType,
        bits: u64,
    ) -> Result<Word, ShaderError> {
        let lowered = self.lower_type(ty);
        let scalar_word = |this: &mut Self, b: &mut Builder, s: ScalarType| match s {
            ScalarType::I16 | ScalarType::U16 => {
                Ok(this.const_bit32(b, s, u32::from(low_u16(bits))))
            }
            ScalarType::I32 | ScalarType::U32 => Ok(this.const_bit32(b, s, low_u32(bits))),
            ScalarType::I64 | ScalarType::U64 => Ok(this.const_bit64(b, s, bits)),
            _ => Err(ShaderError::EmissionFailed {
                stage: this.stage,
                reason: EmissionErrorKind::UnsupportedOperation,
            }),
        };
        match lowered {
            IrType::Scalar(s) => scalar_word(self, builder, s),
            IrType::Vector { lanes, scalar } => {
                let elem = scalar_word(self, builder, scalar)?;
                let vec_ty = self.vector_ty(builder, lanes, scalar)?;
                Ok(builder.constant_composite(vec_ty, vec![elem; usize::from(lanes)]))
            }
            IrType::Void => Err(ShaderError::EmissionFailed {
                stage: self.stage,
                reason: EmissionErrorKind::UnsupportedOperation,
            }),
        }
    }

    pub fn const_float_zero(
        &mut self,
        builder: &mut Builder,
        ty: IrType,
    ) -> Result<Word, ShaderError> {
        self.const_float_unit(builder, ty, false)
    }

    pub fn const_float_one(
        &mut self,
        builder: &mut Builder,
        ty: IrType,
    ) -> Result<Word, ShaderError> {
        self.const_float_unit(builder, ty, true)
    }

    fn const_float_unit(
        &mut self,
        builder: &mut Builder,
        ty: IrType,
        is_one: bool,
    ) -> Result<Word, ShaderError> {
        let lowered = self.lower_type(ty);
        let scalar_word = |this: &mut Self, b: &mut Builder, s: ScalarType| match s {
            ScalarType::F16 => {
                Ok(this.const_bit32(b, ScalarType::F16, if is_one { 0x3C00 } else { 0 }))
            }
            ScalarType::F32 => Ok(this.const_f32(b, if is_one { 1.0 } else { 0.0 })),
            ScalarType::F64 => {
                let bits = if is_one { 1.0_f64 } else { 0.0_f64 }.to_bits();
                Ok(this.const_bit64(b, ScalarType::F64, bits))
            }
            _ => Err(ShaderError::EmissionFailed {
                stage: this.stage,
                reason: EmissionErrorKind::UnsupportedOperation,
            }),
        };
        match lowered {
            IrType::Scalar(s) => scalar_word(self, builder, s),
            IrType::Vector { lanes, scalar } => {
                let elem = scalar_word(self, builder, scalar)?;
                let vec_ty = self.vector_ty(builder, lanes, scalar)?;
                Ok(builder.constant_composite(vec_ty, vec![elem; usize::from(lanes)]))
            }
            IrType::Void => Err(ShaderError::EmissionFailed {
                stage: self.stage,
                reason: EmissionErrorKind::UnsupportedOperation,
            }),
        }
    }

    pub fn bool_ty_for(&mut self, builder: &mut Builder, ty: IrType) -> Result<Word, ShaderError> {
        match ty {
            IrType::Scalar(_) => Ok(self.scalar_ty(builder, ScalarType::Bool)),
            IrType::Vector { lanes, .. } => self.vector_ty(builder, lanes, ScalarType::Bool),
            IrType::Void => Err(ShaderError::EmissionFailed {
                stage: self.stage,
                reason: EmissionErrorKind::UnsupportedOperation,
            }),
        }
    }

    #[must_use]
    pub fn scope_const(&mut self, builder: &mut Builder, scope: Scope) -> Word {
        self.const_u32(builder, scope as u32)
    }

    #[must_use]
    pub fn memory_semantics_const(
        &mut self,
        builder: &mut Builder,
        semantics: MemorySemantics,
    ) -> Word {
        self.const_u32(builder, semantics.bits())
    }
}
