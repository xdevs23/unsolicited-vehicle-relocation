// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use super::{
    BUFFER_ELEMENT_STRIDE_BITS, BufferElement, BufferFormat, BufferFormatLayout,
    BufferNumericFormat,
};

fn all_typed_formats() -> Vec<BufferFormat> {
    BufferFormatLayout::ALL
        .into_iter()
        .flat_map(|layout| {
            BufferNumericFormat::ALL
                .into_iter()
                .filter_map(move |numeric| BufferFormat::typed(layout, numeric))
        })
        .collect()
}

#[test]
fn every_format_round_trips_through_a_unique_nonzero_code() {
    let formats = all_typed_formats();
    let codes: HashSet<u32> = formats.iter().map(|format| format.code()).collect();
    assert_eq!(codes.len(), formats.len());
    assert!(!codes.contains(&0));
    for format in formats {
        assert_eq!(BufferFormat::from_code(format.code()), Some(format));
    }
    assert_eq!(BufferFormat::RAW.code(), 0);
    assert_eq!(BufferFormat::from_code(0), Some(BufferFormat::RAW));
}

#[test]
fn codes_without_a_hardware_format_are_rejected() {
    let valid: HashSet<u32> = all_typed_formats()
        .iter()
        .map(|format| format.code())
        .chain([0])
        .collect();
    for code in (0..256).filter(|code| !valid.contains(code)) {
        assert_eq!(BufferFormat::from_code(code), None, "code {code}");
    }
    assert_eq!(
        BufferFormat::typed(BufferFormatLayout::R32, BufferNumericFormat::Unorm),
        None
    );
    assert_eq!(
        BufferFormat::typed(BufferFormatLayout::Rgba8, BufferNumericFormat::Float),
        None
    );
}

#[test]
fn layout_fields_tile_the_element_without_overlap() {
    for layout in BufferFormatLayout::ALL {
        let mut covered = [0u32; 4];
        for (index, maybe_field) in layout.fields().into_iter().enumerate() {
            let Some(component) = maybe_field else {
                continue;
            };
            let word = usize::try_from(component.word).unwrap_or(usize::MAX);
            assert!(word <= index, "{layout:?} component {index} word {word}");
            let mask = component.max_unsigned() << component.bit_offset;
            assert_eq!(covered[word] & mask, 0, "{layout:?} component {index}");
            covered[word] |= mask;
        }
        let bits: u32 = covered.iter().map(|word| word.count_ones()).sum();
        let expected_bits = match layout {
            BufferFormatLayout::Bgrx8 => 24,
            BufferFormatLayout::Rgb9E5 => 27,
            _ => layout.element_bytes() * 8,
        };
        assert_eq!(bits, expected_bits, "{layout:?}");
    }
}

#[test]
fn element_pack_preserves_stride_and_format() {
    let max_stride = (1 << BUFFER_ELEMENT_STRIDE_BITS) - 1;
    for format in all_typed_formats().into_iter().chain([BufferFormat::RAW]) {
        for stride in [0, 1, 4, 2048, max_stride] {
            let Some(element) = BufferElement::new(stride, format) else {
                panic!("stride {stride} must be representable");
            };
            assert_eq!(BufferElement::unpack(element.pack()), Some(element));
        }
    }
    assert_eq!(BufferElement::new(max_stride + 1, BufferFormat::RAW), None);
    assert_eq!(BufferElement::UNSPECIFIED.pack(), 0);
}
