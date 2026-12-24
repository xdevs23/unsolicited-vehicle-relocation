// SPDX-License-Identifier: MIT

use rspirv::dr::Instruction;
use spirv::Op;

use crate::tests_spirv_interp::{Value, index, literal_operand};

fn compare_wide(op: Op, lhs: u64, rhs: u64) -> Option<bool> {
    Some(match op {
        Op::IEqual => lhs == rhs,
        Op::INotEqual => lhs != rhs,
        Op::ULessThan => lhs < rhs,
        Op::ULessThanEqual => lhs <= rhs,
        Op::UGreaterThanEqual => lhs >= rhs,
        _ => return None,
    })
}

fn combine_wide(op: Op, lhs: u64, rhs: u64) -> Option<u64> {
    Some(match op {
        Op::IAdd => lhs.wrapping_add(rhs),
        Op::ISub => lhs.wrapping_sub(rhs),
        Op::IMul => lhs.wrapping_mul(rhs),
        Op::BitwiseAnd => lhs & rhs,
        Op::BitwiseOr => lhs | rhs,
        Op::ShiftLeftLogical => lhs << rhs,
        Op::ShiftRightLogical => lhs >> rhs,
        _ => return None,
    })
}

fn low_half(value: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = value.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn eval_wide_binary(op: Op, lhs: u64, rhs: u64) -> Option<Value> {
    compare_wide(op, lhs, rhs)
        .map(|holds| Value::Bits(vec![u32::from(holds)]))
        .or_else(|| combine_wide(op, lhs, rhs).map(|value| Value::Wide(vec![value])))
}

pub(crate) fn eval_wide<'v>(
    inst: &Instruction,
    get: &impl Fn(usize) -> &'v Value,
) -> Option<Value> {
    let op = inst.class.opcode;
    match op {
        Op::UConvert => Some(match get(0) {
            Value::Bits(lanes) => Value::Wide(lanes.iter().copied().map(u64::from).collect()),
            Value::Wide(lanes) => Value::Bits(lanes.iter().copied().map(low_half).collect()),
            other => panic!("cannot convert {other:?}"),
        }),
        Op::Select => {
            let chosen = get(if get(0) == &Value::Bits(vec![0]) {
                2
            } else {
                1
            });
            matches!(chosen, Value::Wide(_)).then(|| chosen.clone())
        }
        Op::CompositeConstruct => (0..inst.operands.len())
            .map(|part| match get(part) {
                Value::Wide(lanes) => Some(lanes.clone()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .map(|parts| Value::Wide(parts.concat())),
        Op::CompositeExtract => match get(0) {
            Value::Wide(lanes) => Some(Value::Wide(vec![lanes[index(literal_operand(inst, 1))]])),
            _ => None,
        },
        _ if inst.operands.len() == 2 => match (get(0), get(1)) {
            (Value::Wide(lhs), Value::Wide(rhs)) => eval_wide_binary(op, lhs[0], rhs[0]),
            _ => None,
        },
        _ => None,
    }
}
