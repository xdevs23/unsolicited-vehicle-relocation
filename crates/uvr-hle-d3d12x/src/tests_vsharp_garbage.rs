// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferElement, BufferFormat, BufferFormatLayout, BufferNumericFormat};

use crate::descriptor_mem::va_target::ResolvedVaTarget;
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::state::CbvSrvUavDescriptor;

fn descriptor(words: [u32; 4]) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    for (slot, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *slot = word.to_le_bytes();
    }
    bytes
}

fn unresolved(words: [u32; 4]) -> Option<DescriptorSlotState> {
    decode_raw_descriptor_bytes_with_va(descriptor(words), |_| None)
}

fn resolved(words: [u32; 4]) -> Option<DescriptorSlotState> {
    decode_raw_descriptor_bytes_with_va(descriptor(words), |_| {
        Some(ResolvedVaTarget {
            resource_handle: 9,
            offset: 0,
            byte_size: 1 << 30,
            is_image: false,
            resource_format: uvr_gfx_core::PixelFormat::Unknown,
        })
    })
}

#[test]
fn cpu_heap_words_captured_in_descriptor_slots_never_decode_as_buffers() {
    for (name, words) in [
        (
            "color triplets",
            [0x0009_0A0B, 0x0007_0707, 0x00E5_E5E5, 0x0000_41A0],
        ),
        (
            "aligned color triplets",
            [0x0012_0000, 0x0010_0000, 0x00E5_E5E5, 0x0000_4105],
        ),
        (
            "dark color triplets",
            [0x001A_1A1A, 0x0010_1010, 0x00E5_E5E5, 0x0000_3FF9],
        ),
        (
            "floats",
            [0x3F80_0000, 0x3F80_0000, 0x00FF_FFFF, 0x0000_433C],
        ),
        (
            "float record count",
            [0x3F80_0000, 0x3F80_0000, 0x3F80_0000, 0x0000_1001],
        ),
        (
            "packed bytes",
            [0xFF00_0000, 0xFF00_0200, 0x0005_0406, 0x0002_0207],
        ),
        (
            "opaque pixels",
            [0x0000_0000, 0x54B0_54B0, 0xFF15_0A06, 0x0000_FFFF],
        ),
        (
            "two pointers",
            [0xC650_FA40, 0x0000_709D, 0xFE40_5450, 0x0000_6FFF],
        ),
        (
            "pointer and bytes",
            [0x1929_92E0, 0x0000_0000, 0xFE40_5450, 0x0000_7FFF],
        ),
        (
            "half floats",
            [0x1EA3_2026, 0x190C_3F7F, 0x7F19_7F19, 0x0000_4131],
        ),
        (
            "raw float word3",
            [0xB214_8C80, 0x3248_0224, 0x3F80_0000, 0x3503_BD86],
        ),
    ] {
        assert_eq!(unresolved(words), None, "{name}");
        assert_eq!(resolved(words), None, "{name}");
    }
}

#[test]
fn every_reserved_word3_bit_rejects_an_otherwise_valid_descriptor() {
    const IDENTITY: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let valid = [0x6E69_FE00, (16 << 16) | 0x2B00, 64, (20 << 12) | IDENTITY];
    assert!(unresolved(valid).is_some());
    assert!(resolved(valid).is_some());
    for (name, bit) in [
        ("bit 27", 1u32 << 27),
        ("bit 25", 1u32 << 25),
        ("bit 19", 1u32 << 19),
        ("bit 20", 1u32 << 20),
    ] {
        let mut with_reserved = valid;
        with_reserved[3] |= bit;
        assert_eq!(unresolved(with_reserved), None, "{name}");
        assert_eq!(resolved(with_reserved), None, "{name}");
    }
}

#[test]
fn descriptors_written_by_the_title_decode_without_the_resource_level_bit() {
    for (va, records) in [
        (0x6E69_FE00u32, 6),
        (0x6E69_DB20, 30),
        (0x6E6D_F440, 169),
        (0x7FFF_1B00, 8),
        (0x9F1C_FF00, 8),
    ] {
        let words = [va, 16 << 16, records, 0x0002_4FAC];
        let Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va,
            size,
            ..
        })) = unresolved(words)
        else {
            panic!("title descriptor at {va:#x} must decode");
        };
        assert_eq!((gpu_va, size), (u64::from(va), u64::from(records) * 16));
        assert!(resolved(words).is_some());
    }
}

#[test]
fn every_creatable_view_shape_decodes_and_its_impossible_neighbor_does_not() {
    const IDENTITY: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    const VA_HIGH: u32 = 0x0000_2B00;
    let word3 = |format: u32| (format << 12) | IDENTITY;
    let typed = |layout, numeric| {
        BufferFormat::typed(layout, numeric).unwrap_or_else(|| panic!("typed format"))
    };
    let decoded_element = |words| match unresolved(words) {
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::RawUmaBuffer { element, .. })) => {
            Some(element)
        }
        _ => None,
    };
    let view = |low: u32, stride: u32, records: u32, format: u32| {
        [low, VA_HIGH | (stride << 16), records, word3(format)]
    };
    let raw = typed(BufferFormatLayout::R32, BufferNumericFormat::Uint);
    let bytes = typed(BufferFormatLayout::R8, BufferNumericFormat::Unorm);
    let halves = typed(BufferFormatLayout::Rg16, BufferNumericFormat::Float);
    for (name, words, expected) in [
        ("raw buffer", view(0x1000, 0, 0x0800_0000, 20), Some(raw)),
        (
            "raw buffer of partial dwords",
            view(0x1000, 0, 0x0800_0001, 20),
            None,
        ),
        ("structured buffer", view(0x1010, 2048, 64, 20), Some(raw)),
        ("oversized structure", view(0x1010, 2052, 64, 20), None),
        ("stride 2 aligned", view(0x1002, 2, 64, 20), Some(raw)),
        ("stride 2 misaligned", view(0x1001, 2, 64, 20), None),
        ("stride 6 aligned", view(0x1002, 6, 64, 20), Some(raw)),
        ("stride 14 aligned", view(0x1002, 14, 64, 20), Some(raw)),
        ("stride 18 aligned", view(0x1002, 18, 64, 20), Some(raw)),
        ("stride 22 misaligned", view(0x1011, 22, 64, 20), None),
        (
            "misaligned 16-byte structured buffer",
            view(0x1008, 16, 64, 20),
            None,
        ),
        (
            "structured buffer above 2^27 records within 4 GiB",
            view(0x1010, 16, (1 << 27) + 1, 20),
            Some(raw),
        ),
        (
            "structured buffer overflowing 4 GiB",
            view(0x1010, 16, 0x1000_0000, 20),
            None,
        ),
        ("zero record count", view(0x1010, 16, 0, 20), None),
        (
            "largest typed record count",
            view(0x1000, 4, 1 << 27, 20),
            Some(raw),
        ),
        (
            "more typed records than a view may hold",
            view(0x1000, 4, 0x3F80_0000, 20),
            None,
        ),
        (
            "byte texels at any address",
            view(0x1003, 1, 64, 1),
            Some(bytes),
        ),
        ("half texels", view(0x1004, 4, 64, 29), Some(halves)),
        ("misaligned half texels", view(0x1006, 4, 64, 29), None),
        ("scaled numeric format", view(0x1004, 4, 64, 25), None),
    ] {
        let expected = expected.and_then(|format| BufferElement::new(words[1] >> 16, format));
        assert_eq!(decoded_element(words), expected, "{name}");
    }
}

#[test]
fn narrow_r8_swizzles_decode_valid_patterns_and_reject_invalid_selectors() {
    const VA_HIGH: u32 = 0x0000_2B00;
    let swizzled_word3 = |format: u32, sels: [u32; 4]| {
        (format << 12) | sels[0] | (sels[1] << 3) | (sels[2] << 6) | (sels[3] << 9)
    };
    let bytes = BufferFormat::typed(BufferFormatLayout::R8, BufferNumericFormat::Unorm)
        .and_then(|format| BufferElement::new(1, format))
        .unwrap_or_else(|| panic!("r8 unorm element"));
    for (name, sels, valid) in [
        ("r8 swizzle 111R", [1, 1, 1, 4], true),
        ("r8 swizzle 0R01", [0, 4, 0, 1], true),
        ("r8 swizzle a8 000R", [0, 0, 0, 4], true),
        ("r8 swizzle without R", [0, 0, 0, 1], false),
        ("r8 swizzle with invalid selector 2", [4, 2, 0, 1], false),
        ("r8 swizzle with invalid selector 3", [4, 0, 3, 1], false),
        (
            "r8 swizzle with out-of-range G selector",
            [4, 5, 0, 1],
            false,
        ),
    ] {
        let words = [0x1003, VA_HIGH | (1 << 16), 64, swizzled_word3(1, sels)];
        let actual = match unresolved(words) {
            Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::RawUmaBuffer {
                element, ..
            })) => Some(element),
            _ => None,
        };
        let expected = if valid && sels == [0, 0, 0, 4] {
            BufferFormat::typed(BufferFormatLayout::A8, BufferNumericFormat::Unorm)
                .and_then(|format| BufferElement::new(1, format))
        } else {
            valid.then_some(bytes)
        };
        assert_eq!(actual, expected, "{name}");
    }
}

#[test]
fn bogus_channel_swizzles_and_unswizzled_index_stride_are_rejected() {
    const IDENTITY: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    const VA_HIGH: u32 = 0x0000_2B00;
    for (name, words) in [
        (
            "r11g11b10 with alpha selector 7 (vector 1)",
            [0x0000_0000, 0x0100_0993, 0x0060_0070, 0x0002_403C],
        ),
        (
            "rg32 with b/a selectors and index_stride (vector 2)",
            [0x0021_03FE, 0x0022_03FE, 0x0023_03FE, 0x0024_03FE],
        ),
        (
            "r11g11b10 with alpha selector 7 (vector 3)",
            [0x0066_03F2, 0x0067_03F2, 0x0068_03F2, 0x0002_403C],
        ),
    ] {
        assert_eq!(unresolved(words), None, "{name}");
        assert_eq!(resolved(words), None, "{name}");
    }

    let base_w3 = (20 << 12) | IDENTITY;
    let with_idx_stride = [0x1000, VA_HIGH | (16 << 16), 64, base_w3 | (1 << 21)];
    assert_eq!(unresolved(with_idx_stride), None);
    assert_eq!(resolved(with_idx_stride), None);

    let swizzled_with_idx_stride = [
        0x1000,
        VA_HIGH | (16 << 16) | (1 << 31),
        64,
        base_w3 | (1 << 21),
    ];
    assert!(unresolved(swizzled_with_idx_stride).is_some());

    let opaque_bgr_w3 = (56 << 12) | 6 | (5 << 3) | (4 << 6) | (1 << 9);
    assert!(unresolved([0x1000, VA_HIGH | (4 << 16), 64, opaque_bgr_w3]).is_some());
    let alpha_bgr_w3 = (56 << 12) | 6 | (5 << 3) | (4 << 6) | (7 << 9);
    assert!(unresolved([0x1000, VA_HIGH | (4 << 16), 64, alpha_bgr_w3]).is_some());
    let r32_bad_g = (20 << 12) | 4 | (5 << 3);
    assert_eq!(
        unresolved([0x1000, VA_HIGH | (4 << 16), 64, r32_bad_g]),
        None
    );
    let rg32_bad_b = (64 << 12) | 4 | (6 << 3);
    assert_eq!(
        unresolved([0x1000, VA_HIGH | (8 << 16), 64, rg32_bad_b]),
        None
    );
}

#[test]
fn console_cbv_descriptor_word3_with_stride_16_is_accepted() {
    let live_cbv = [0x6E69_DC40, 16 << 16, 30, 0x0002_403C];
    match unresolved(live_cbv) {
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va,
            size,
            ..
        })) => {
            assert_eq!(gpu_va, 0x6E69_DC40);
            assert_eq!(size, 480);
        }
        other => panic!("expected live CBV to decode, got {other:?}"),
    }
    assert!(resolved(live_cbv).is_some());

    let max_cbv = [0x6E69_DC40, 16 << 16, 4096, 0x0002_403C];
    assert!(unresolved(max_cbv).is_some());

    let oversized_cbv = [0x6E69_DC40, 16 << 16, 4097, 0x0002_403C];
    assert_eq!(unresolved(oversized_cbv), None);
    assert_eq!(resolved(oversized_cbv), None);

    let unaligned_cbv = [0x6E69_DC44, 16 << 16, 30, 0x0002_403C];
    assert_eq!(unresolved(unaligned_cbv), None);
    assert_eq!(resolved(unaligned_cbv), None);
}
