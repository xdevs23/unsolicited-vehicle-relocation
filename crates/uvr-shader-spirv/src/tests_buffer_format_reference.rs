// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BufferComponentField,
    BufferFormat, BufferFormatAccess, BufferFormatLayout, BufferNumericFormat,
};

use crate::tests::{emit_via_registry, target_wave32_max};
use crate::tests_buffer_format::{OUTPUT, VIEW, load_module, store_module, stride_table, typed};
use crate::tests_compute_audit::validate_spirv;
use crate::tests_spirv_interp::{BufferMemory, run_single_invocation};
use crate::tests_spirv_interp_float::{i32_to_float, u32_to_float, unpack_half};

const PATTERNS: [[u32; 4]; 6] = [
    [0; 4],
    [u32::MAX; 4],
    [0x8000_0000, 0x8000_8000, 0x8080_8080, 0x0000_0001],
    [0x7FFF_7FFF, 0x7F7F_7F7F, 0x3C00_BC00, 0x0400_83FF],
    [0x1234_5678, 0x9ABC_DEF0, 0x0F1E_2D3C, 0x4B5A_6978],
    [0x7C00_FC00, 0x7E01_FE01, 0xFFC0_0001, 0x7F80_0000],
];

fn supported_formats() -> Vec<(BufferFormatLayout, BufferNumericFormat)> {
    BufferFormatLayout::ALL
        .into_iter()
        .flat_map(|layout| BufferNumericFormat::ALL.map(|numeric| (layout, numeric)))
        .filter(|&(layout, numeric)| layout.supports(numeric))
        .collect()
}

fn raw_bits(field: BufferComponentField, words: [u32; 4]) -> u32 {
    let [first, second, third, fourth] = words;
    let word = match field.word {
        0 => first,
        1 => second,
        2 => third,
        _ => fourth,
    };
    (word >> field.bit_offset) & field.max_unsigned()
}

fn sign_extended(field: BufferComponentField, raw: u32) -> i32 {
    let unused = u32::BITS - field.bits;
    (raw << unused).cast_signed() >> unused
}

fn linear_from_srgb(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn shared_exponent_value(raw: u32, word: u32) -> f32 {
    let Ok(exponent) = i32::try_from(word >> 27) else {
        panic!("five exponent bits must fit");
    };
    f32::from_bits(u32_to_float(raw)) * 2.0_f32.powi(exponent - 24)
}

fn expected_component(
    layout: BufferFormatLayout,
    numeric: BufferNumericFormat,
    component: u8,
    words: [u32; 4],
) -> u32 {
    let Some(field) = layout.component_field(component) else {
        return if component == 3 {
            numeric.one_bits()
        } else {
            0
        };
    };
    let raw = raw_bits(field, words);
    let signed = sign_extended(field, raw);
    let unsigned_value = f32::from_bits(u32_to_float(raw));
    let signed_value = f32::from_bits(i32_to_float(signed));
    let scale = field.normalized_max(numeric).map_or(0.0, f32::recip);
    match numeric {
        BufferNumericFormat::Uint => raw,
        BufferNumericFormat::Sint => signed.cast_unsigned(),
        BufferNumericFormat::Snorm => (signed_value * scale).max(-1.0).to_bits(),
        BufferNumericFormat::Uscaled => unsigned_value.to_bits(),
        BufferNumericFormat::Sscaled => signed_value.to_bits(),
        BufferNumericFormat::Srgb if component < 3 => {
            linear_from_srgb(unsigned_value * scale).to_bits()
        }
        BufferNumericFormat::Unorm | BufferNumericFormat::Srgb => {
            (unsigned_value * scale).to_bits()
        }
        BufferNumericFormat::Float if field.bits == u32::BITS => raw,
        BufferNumericFormat::Float if layout == BufferFormatLayout::Rgb9E5 => {
            shared_exponent_value(raw, words[0]).to_bits()
        }
        BufferNumericFormat::Float => unpack_half(raw << field.half_float_shift()),
    }
}

fn emit(module: &uvr_shader_core::IrModule) -> Vec<u32> {
    match emit_via_registry(module, &target_wave32_max()) {
        Ok(spirv) => {
            validate_spirv(&spirv.words);
            spirv.words
        }
        Err(err) => panic!("typed buffer module must emit: {err}"),
    }
}

fn execute(words: &[u32], format: BufferFormat, view: [u32; 4]) -> BufferMemory {
    run_single_invocation(
        words,
        BufferMemory::from([
            ((0, VIEW), view.to_vec()),
            ((0, OUTPUT), vec![0; 4]),
            (
                (
                    BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                    BUFFER_STRIDE_TABLE_BINDING,
                ),
                stride_table(0, format),
            ),
        ]),
    )
}

#[test]
fn every_supported_format_loads_the_reference_value_for_every_component_count() {
    let formats = supported_formats();
    for components in 1..=4u8 {
        let module = emit(&load_module(BufferFormatAccess::dwords(components), 0));
        for &(layout, numeric) in &formats {
            for view in PATTERNS {
                let memory = execute(&module, typed(layout, numeric), view);
                let expected: Vec<u32> = (0..components)
                    .map(|component| expected_component(layout, numeric, component, view))
                    .collect();
                assert_eq!(
                    memory[&(0, OUTPUT)][..usize::from(components)],
                    expected,
                    "{layout:?} {numeric:?} x{components} {view:08x?}"
                );
            }
        }
    }
}

#[test]
fn storing_loaded_components_preserves_every_exactly_representable_format() {
    let view = [0x1234_5678, 0x4B5A_3C3D, 0x0F1E_2D3C, 0x4B5A_6978];
    let load = emit(&load_module(BufferFormatAccess::dwords(4), 0));
    for (layout, numeric) in supported_formats() {
        if layout == BufferFormatLayout::Rgb9E5 {
            continue;
        }
        let format = typed(layout, numeric);
        let registers = execute(&load, format, view)[&(0, OUTPUT)].clone();
        let store = emit(&store_module(BufferFormatAccess::dwords(4), 0, &registers));
        let stored = execute(&store, format, view)[&(0, VIEW)].clone();
        assert_eq!(stored, view, "{layout:?} {numeric:?}");
    }
}
