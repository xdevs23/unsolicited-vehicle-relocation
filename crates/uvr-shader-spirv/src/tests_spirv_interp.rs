// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap};

use rspirv::dr::{Function, Instruction, Module, Operand};
use spirv::{Decoration, GlslStd450Op as GLOp, Op, Word};

use crate::tests::decode_spirv_module;
use crate::tests_spirv_interp_float::{
    float_to_i32, float_to_u32, i32_to_float, pack_half, u32_to_float, unpack_half,
};
use crate::tests_spirv_interp_wide::eval_wide;

pub(crate) type BufferMemory = BTreeMap<(u32, u32), Vec<u32>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Value {
    Bits(Vec<u32>),
    Wide(Vec<u64>),
    Buffer((u32, u32)),
    Element((u32, u32), u32),
}

impl Value {
    fn scalar(value: u32) -> Self {
        Self::Bits(vec![value])
    }

    fn lanes(&self) -> &[u32] {
        match self {
            Self::Bits(lanes) => lanes,
            other => panic!("expected a value, got {other:?}"),
        }
    }
}

struct Machine<'m> {
    module: &'m Module,
    globals: HashMap<Word, Value>,
    memory: BufferMemory,
}

fn id_operand(inst: &Instruction, index: usize) -> Word {
    match inst.operands.get(index) {
        Some(Operand::IdRef(id) | Operand::IdScope(id) | Operand::IdMemorySemantics(id)) => *id,
        other => panic!(
            "{:?} operand {index} is not an id: {other:?}",
            inst.class.opcode
        ),
    }
}

pub(crate) fn literal_operand(inst: &Instruction, index: usize) -> u32 {
    match inst.operands.get(index) {
        Some(Operand::LiteralBit32(value) | Operand::LiteralExtInstInteger(value)) => *value,
        other => panic!(
            "{:?} operand {index} is not a literal: {other:?}",
            inst.class.opcode
        ),
    }
}

fn result_id(inst: &Instruction) -> Word {
    let Some(id) = inst.result_id else {
        panic!("{:?} has no result", inst.class.opcode);
    };
    id
}

pub(crate) fn index(value: u32) -> usize {
    let Ok(index) = usize::try_from(value) else {
        panic!("index {value} overflows");
    };
    index
}

fn binding_slots(module: &Module) -> HashMap<Word, (u32, u32)> {
    let mut slots: HashMap<Word, (u32, u32)> = HashMap::new();
    for inst in &module.annotations {
        if inst.class.opcode != Op::Decorate {
            continue;
        }
        let target = id_operand(inst, 0);
        match inst.operands[1] {
            Operand::Decoration(Decoration::DescriptorSet) => {
                slots.entry(target).or_default().0 = literal_operand(inst, 2);
            }
            Operand::Decoration(Decoration::Binding) => {
                slots.entry(target).or_default().1 = literal_operand(inst, 2);
            }
            _ => {}
        }
    }
    slots
}

fn float_binary(lhs: u32, rhs: u32, op: fn(f32, f32) -> f32) -> u32 {
    op(f32::from_bits(lhs), f32::from_bits(rhs)).to_bits()
}

fn field_mask(count: u32) -> u32 {
    u32::MAX.checked_shr(u32::BITS - count).unwrap_or(0)
}

fn eval_binary(op: Op, a: u32, b: u32) -> Option<u32> {
    Some(match op {
        Op::IAdd => a.wrapping_add(b),
        Op::ISub => a.wrapping_sub(b),
        Op::IMul => a.wrapping_mul(b),
        Op::UDiv => a / b,
        Op::BitwiseAnd | Op::LogicalAnd => a & b,
        Op::BitwiseOr | Op::LogicalOr => a | b,
        Op::ShiftLeftLogical => a << b,
        Op::ShiftRightLogical => a >> b,
        Op::IEqual => u32::from(a == b),
        Op::INotEqual => u32::from(a != b),
        Op::ULessThan => u32::from(a < b),
        Op::ULessThanEqual => u32::from(a <= b),
        Op::UGreaterThanEqual => u32::from(a >= b),
        Op::FAdd => float_binary(a, b, |x, y| x + y),
        Op::FSub => float_binary(a, b, |x, y| x - y),
        Op::FMul => float_binary(a, b, |x, y| x * y),
        Op::FDiv => float_binary(a, b, |x, y| x / y),
        Op::FOrdLessThanEqual => u32::from(f32::from_bits(a) <= f32::from_bits(b)),
        _ => return None,
    })
}

fn eval_unary(op: Op, value: u32) -> Option<u32> {
    Some(match op {
        Op::Bitcast | Op::CopyObject => value,
        Op::Not => !value,
        Op::LogicalNot => value ^ 1,
        Op::IsNan => u32::from(f32::from_bits(value).is_nan()),
        Op::ConvertUToF => u32_to_float(value),
        Op::ConvertSToF => i32_to_float(value.cast_signed()),
        Op::ConvertFToU => float_to_u32(value),
        Op::ConvertFToS => float_to_i32(value).cast_unsigned(),
        _ => return None,
    })
}

fn eval_glsl(op: u32, args: &[&[u32]]) -> Vec<u32> {
    let clamp = |low: f32, high: f32| f32::from_bits(args[0][0]).max(low).min(high).to_bits();
    let scalar = |arg: usize| args[arg][0];
    if op == GLOp::UnpackHalf2x16 as u32 {
        return vec![
            unpack_half(scalar(0) & 0xFFFF),
            unpack_half(scalar(0) >> 16),
        ];
    }
    vec![if op == GLOp::PackHalf2x16 as u32 {
        pack_half(args[0][0]) | (pack_half(args[0][1]) << 16)
    } else if op == GLOp::NClamp as u32 {
        clamp(f32::from_bits(scalar(1)), f32::from_bits(scalar(2)))
    } else if op == GLOp::NMax as u32 || op == GLOp::FMax as u32 {
        float_binary(scalar(0), scalar(1), f32::max)
    } else if op == GLOp::Pow as u32 {
        float_binary(scalar(0), scalar(1), f32::powf)
    } else if op == GLOp::RoundEven as u32 {
        f32::from_bits(scalar(0)).round_ties_even().to_bits()
    } else if op == GLOp::UMin as u32 {
        scalar(0).min(scalar(1))
    } else if op == GLOp::SClamp as u32 {
        scalar(0)
            .cast_signed()
            .clamp(scalar(1).cast_signed(), scalar(2).cast_signed())
            .cast_unsigned()
    } else {
        panic!("unexpected extended instruction {op}")
    }]
}

impl<'m> Machine<'m> {
    fn new(module: &'m Module, mut memory: BufferMemory) -> Self {
        let slots = binding_slots(module);
        let mut globals = HashMap::new();
        for inst in &module.types_global_values {
            let value = match inst.class.opcode {
                Op::Constant => match inst.operands[0] {
                    Operand::LiteralBit64(value) => Value::Wide(vec![value]),
                    _ => Value::scalar(literal_operand(inst, 0)),
                },
                Op::ConstantTrue => Value::scalar(1),
                Op::ConstantFalse => Value::scalar(0),
                Op::ConstantComposite => Value::Bits(
                    (0..inst.operands.len())
                        .filter_map(|lane| globals.get(&id_operand(inst, lane)))
                        .flat_map(|lane: &Value| lane.lanes().to_vec())
                        .collect(),
                ),
                Op::Variable => match (slots.get(&result_id(inst)), inst.operands.get(1)) {
                    (Some(&slot), _) => Value::Buffer(slot),
                    (None, Some(Operand::IdRef(initializer))) => {
                        let slot = (u32::MAX, result_id(inst));
                        memory.extend([(slot, globals[initializer].lanes().to_vec())]);
                        Value::Buffer(slot)
                    }
                    (None, _) => continue,
                },
                _ => continue,
            };
            globals.extend([(result_id(inst), value)]);
        }
        Self {
            module,
            globals,
            memory,
        }
    }

    fn function(&self, id: Word) -> &'m Function {
        let Some(function) = self.module.functions.iter().find(|function| {
            function
                .def
                .as_ref()
                .is_some_and(|def| def.result_id == Some(id))
        }) else {
            panic!("missing function {id}");
        };
        function
    }

    fn read(&self, slot: (u32, u32), word: u32) -> u32 {
        self.memory
            .get(&slot)
            .and_then(|words| words.get(index(word)))
            .copied()
            .unwrap_or(0)
    }

    fn write(&mut self, slot: (u32, u32), word: u32, value: u32) {
        if let Some(target) = self
            .memory
            .get_mut(&slot)
            .and_then(|words| words.get_mut(index(word)))
        {
            *target = value;
        }
    }

    fn call(&mut self, id: Word, args: Vec<Value>) -> Option<Value> {
        let function = self.function(id);
        let mut frame = Frame {
            locals: function
                .parameters
                .iter()
                .map(result_id)
                .zip(args)
                .collect(),
        };
        let mut block = 0;
        let mut previous = None;
        loop {
            let current = &function.blocks[block];
            let Some(label) = current.label.as_ref().map(result_id) else {
                panic!("block {block} has no label");
            };
            let mut next = None;
            for inst in &current.instructions {
                match self.step(&mut frame, inst, previous) {
                    Step::Next => {}
                    Step::Jump(target) => next = Some(target),
                    Step::Return(value) => return value,
                }
            }
            let Some(target) = next else {
                panic!("block {label} does not terminate");
            };
            previous = Some(label);
            let Some(position) = function
                .blocks
                .iter()
                .position(|candidate| candidate.label.as_ref().map(result_id) == Some(target))
            else {
                panic!("missing block {target}");
            };
            block = position;
        }
    }

    fn exec_atomic(&mut self, frame: &Frame, inst: &Instruction) -> Value {
        let Value::Element(slot, word) = *frame.get(&self.globals, id_operand(inst, 0)) else {
            panic!("atomic target is not a buffer element");
        };
        let old = self.read(slot, word);
        let new = match inst.class.opcode {
            Op::AtomicCompareExchange => {
                let desired = frame.get(&self.globals, id_operand(inst, 4)).lanes()[0];
                let expected = frame.get(&self.globals, id_operand(inst, 5)).lanes()[0];
                if old == expected { desired } else { old }
            }
            Op::AtomicAnd => old & frame.get(&self.globals, id_operand(inst, 3)).lanes()[0],
            Op::AtomicOr => old | frame.get(&self.globals, id_operand(inst, 3)).lanes()[0],
            other => panic!("unexpected atomic {other:?}"),
        };
        self.write(slot, word, new);
        Value::scalar(old)
    }

    fn step(&mut self, frame: &mut Frame, inst: &Instruction, previous: Option<Word>) -> Step {
        let globals = &self.globals;
        let get = |operand: usize| frame.get(globals, id_operand(inst, operand));
        match inst.class.opcode {
            Op::SelectionMerge | Op::LoopMerge | Op::ControlBarrier | Op::MemoryBarrier => {
                return Step::Next;
            }
            Op::Branch => return Step::Jump(id_operand(inst, 0)),
            Op::BranchConditional => {
                let taken = if get(0).lanes()[0] != 0 { 1 } else { 2 };
                return Step::Jump(id_operand(inst, taken));
            }
            Op::Switch => {
                let selector = get(0).lanes()[0];
                let target = inst.operands[2..]
                    .chunks(2)
                    .find(|case| case[0] == Operand::LiteralBit32(selector))
                    .map_or(&inst.operands[1], |case| &case[1]);
                let Operand::IdRef(label) = *target else {
                    panic!("switch target is not a label");
                };
                return Step::Jump(label);
            }
            Op::Return => return Step::Return(None),
            Op::ReturnValue => return Step::Return(Some(get(0).clone())),
            Op::Store => {
                let (Value::Element(slot, word), value) = (get(0).clone(), get(1).lanes()[0])
                else {
                    panic!("store target is not a buffer element");
                };
                self.write(slot, word, value);
                return Step::Next;
            }
            _ => {}
        }
        let value = match inst.class.opcode {
            Op::FunctionCall => {
                let args = (1..inst.operands.len())
                    .map(|arg| get(arg).clone())
                    .collect();
                let Some(value) = self.call(id_operand(inst, 0), args) else {
                    panic!("called function returned nothing");
                };
                value
            }
            Op::AccessChain => {
                let Value::Buffer(slot) = *get(0) else {
                    panic!("access chain base is not a buffer");
                };
                Value::Element(slot, get(inst.operands.len() - 1).lanes()[0])
            }
            Op::ArrayLength => {
                let Value::Buffer(slot) = *get(0) else {
                    panic!("array length operand is not a buffer");
                };
                let Ok(length) = u32::try_from(self.memory[&slot].len()) else {
                    panic!("buffer length overflows");
                };
                Value::scalar(length)
            }
            Op::Load | Op::AtomicLoad => match *get(0) {
                Value::Element(slot, word) => Value::scalar(self.read(slot, word)),
                ref other => panic!("load source is not a buffer element: {other:?}"),
            },
            Op::AtomicCompareExchange | Op::AtomicAnd | Op::AtomicOr => {
                self.exec_atomic(frame, inst)
            }
            Op::Phi => {
                let Some(position) = (0..inst.operands.len())
                    .step_by(2)
                    .find(|&pair| Some(id_operand(inst, pair + 1)) == previous)
                else {
                    panic!("phi has no value for predecessor {previous:?}");
                };
                get(position).clone()
            }
            _ => eval_wide(inst, &get).unwrap_or_else(|| Value::Bits(eval_pure(inst, &get))),
        };
        frame.locals.extend([(result_id(inst), value)]);
        Step::Next
    }
}

fn eval_pure<'v>(inst: &Instruction, get: &impl Fn(usize) -> &'v Value) -> Vec<u32> {
    let op = inst.class.opcode;
    match op {
        Op::Select => get(if get(0).lanes()[0] != 0 { 1 } else { 2 })
            .lanes()
            .to_vec(),
        Op::CompositeConstruct => (0..inst.operands.len())
            .flat_map(|part| get(part).lanes().to_vec())
            .collect(),
        Op::CompositeExtract => vec![get(0).lanes()[index(literal_operand(inst, 1))]],
        Op::VectorExtractDynamic => vec![get(0).lanes()[index(get(1).lanes()[0])]],
        Op::BitFieldUExtract | Op::BitFieldSExtract => {
            let [value, offset, count] = [0, 1, 2].map(|operand| get(operand).lanes()[0]);
            assert!(offset + count <= u32::BITS, "bit field leaves the word");
            let mask = field_mask(count);
            let field = value.checked_shr(offset).unwrap_or(0) & mask;
            let negative = op == Op::BitFieldSExtract && field & (mask ^ (mask >> 1)) != 0;
            vec![if negative { field | !mask } else { field }]
        }
        Op::ExtInst => {
            let args: Vec<&[u32]> = (2..inst.operands.len())
                .map(|operand| get(operand).lanes())
                .collect();
            eval_glsl(literal_operand(inst, 1), &args)
        }
        _ => {
            let lhs = get(0).lanes()[0];
            let result = if inst.operands.len() == 1 {
                eval_unary(op, lhs)
            } else {
                eval_binary(op, lhs, get(1).lanes()[0])
            };
            let Some(result) = result else {
                panic!("unexpected instruction {op:?}");
            };
            vec![result]
        }
    }
}

enum Step {
    Next,
    Jump(Word),
    Return(Option<Value>),
}

struct Frame {
    locals: HashMap<Word, Value>,
}

impl Frame {
    fn get<'v>(&'v self, globals: &'v HashMap<Word, Value>, id: Word) -> &'v Value {
        let Some(value) = self.locals.get(&id).or_else(|| globals.get(&id)) else {
            panic!("missing value {id}");
        };
        value
    }
}

pub(crate) fn run_single_invocation(words: &[u32], memory: BufferMemory) -> BufferMemory {
    let module = decode_spirv_module(words);
    let entry = id_operand(&module.entry_points[0], 1);
    let mut machine = Machine::new(&module, memory);
    assert_eq!(machine.call(entry, Vec::new()), None);
    machine.memory
}
