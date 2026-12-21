// SPDX-License-Identifier: MIT

fn decode_positive_f32(value: f32) -> Option<(u128, i32)> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let bits = value.to_bits();
    let exp_bits = (bits >> 23) & 0xFF;
    let frac = bits & 0x007F_FFFF;
    if exp_bits == 0 {
        (frac != 0).then_some((u128::from(frac), -149))
    } else {
        let exp = i32::try_from(exp_bits).ok()?;
        Some((u128::from(frac | (1u32 << 23)), exp - 150))
    }
}

#[must_use]
pub fn scale_timestamp_ticks_ns(ticks: u64, period_ns: f32) -> Option<u64> {
    let (mantissa, raw_shift) = decode_positive_f32(period_ns)?;
    let scaled = u128::from(ticks).checked_mul(mantissa);
    let nanos = match scaled {
        Some(prod) if raw_shift >= 0 => {
            let shift = u32::try_from(raw_shift).ok()?;
            prod.checked_shl(shift)
                .and_then(|v| u64::try_from(v).ok())
                .unwrap_or(u64::MAX)
        }
        Some(prod) => {
            let shift = raw_shift.unsigned_abs();
            let shifted = if shift >= u128::BITS {
                0
            } else {
                prod >> shift
            };
            u64::try_from(shifted).unwrap_or(u64::MAX)
        }
        None => u64::MAX,
    };
    Some(nanos)
}

#[must_use]
pub fn ceil_timestamp_period_ns(period_ns: f32) -> Option<u64> {
    let (mantissa, raw_shift) = decode_positive_f32(period_ns)?;
    if raw_shift >= 0 {
        let shift = u32::try_from(raw_shift).ok()?;
        return Some(
            mantissa
                .checked_shl(shift)
                .and_then(|v| u64::try_from(v).ok())
                .unwrap_or(u64::MAX),
        );
    }
    let shift = raw_shift.unsigned_abs();
    if shift >= u128::BITS {
        return Some(1);
    }
    let whole = mantissa >> shift;
    let mask = (1u128 << shift) - 1;
    let rounded = if (mantissa & mask) != 0 {
        whole.saturating_add(1)
    } else {
        whole
    };
    Some(u64::try_from(rounded).unwrap_or(u64::MAX))
}
