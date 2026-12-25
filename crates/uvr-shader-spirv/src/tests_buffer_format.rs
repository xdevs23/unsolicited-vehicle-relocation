// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BindingCount, BlockId,
    BufferElement, BufferFormat, BufferFormatAccess, BufferFormatLayout, BufferNumericFormat,
    BufferStrideTableEntry, IrBlock, IrInst, IrModule, IrOp, IrType, ResourceBinding, ResourceKind,
    ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize,
    pack_buffer_stride_table,
};

use crate::tests::{emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::validate_spirv;
use crate::tests_spirv_interp::{BufferMemory, run_single_invocation};

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
pub(crate) const VIEW: u32 = 0;
pub(crate) const OUTPUT: u32 = 1;
const ONE_F32: u32 = 0x3F80_0000;
const MINUS_ONE_F32: u32 = 0xBF80_0000;
const RAW: BufferFormat = BufferFormat::RAW;

pub(crate) fn typed(layout: BufferFormatLayout, numeric: BufferNumericFormat) -> BufferFormat {
    let Some(format) = BufferFormat::typed(layout, numeric) else {
        panic!("{layout:?} {numeric:?} must be a buffer format");
    };
    format
}

pub(crate) fn compute_module(instructions: Vec<IrInst>) -> IrModule {
    let storage = |binding| {
        ResourceBinding::new(
            0,
            binding,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )
    };
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            storage(VIEW),
            storage(OUTPUT),
            ResourceBinding::new(
                BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                BUFFER_STRIDE_TABLE_BINDING,
                ResourceKind::BufferStrideTable,
                BindingCount::Fixed(1),
            ),
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

pub(crate) fn load_module(access: BufferFormatAccess, byte_offset: u32) -> IrModule {
    let mut insts = vec![
        val(
            0,
            U32_T,
            IrOp::Const {
                bits: u64::from(byte_offset),
            },
        ),
        val(
            1,
            access.value_type(),
            IrOp::BufferFormatLoad {
                buffer: ResourceRef::Binding(VIEW),
                byte_offset: ValueId(0),
                access,
                coherent: false,
            },
        ),
    ];
    let dwords = u32::from(access.register_dwords());
    for index in 0..dwords {
        let offset = 10 + index;
        let extracted = 20 + index;
        insts.push(val(
            offset,
            U32_T,
            IrOp::Const {
                bits: u64::from(index * 4),
            },
        ));
        let value = if dwords == 1 {
            ValueId(1)
        } else {
            insts.push(val(
                extracted,
                U32_T,
                IrOp::Extract {
                    vector: ValueId(1),
                    index,
                },
            ));
            ValueId(extracted)
        };
        insts.push(void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(OUTPUT),
            byte_offset: ValueId(offset),
            value,
            predicate: None,
            coherent: false,
        }));
    }
    insts.push(void_op(IrOp::Return));
    compute_module(insts)
}

pub(crate) fn store_module(
    access: BufferFormatAccess,
    byte_offset: u32,
    registers: &[u32],
) -> IrModule {
    let mut insts = vec![val(
        0,
        U32_T,
        IrOp::Const {
            bits: u64::from(byte_offset),
        },
    )];
    let elements: Vec<ValueId> = (10u32..).take(registers.len()).map(ValueId).collect();
    for (&id, &bits) in elements.iter().zip(registers) {
        insts.push(val(
            id.0,
            U32_T,
            IrOp::Const {
                bits: u64::from(bits),
            },
        ));
    }
    let value = if let &[single] = elements.as_slice() {
        single
    } else {
        insts.push(val(1, access.value_type(), IrOp::Construct { elements }));
        ValueId(1)
    };
    insts.push(void_op(IrOp::BufferFormatStore {
        buffer: ResourceRef::Binding(VIEW),
        byte_offset: ValueId(0),
        access,
        value,
        predicate: None,
        coherent: false,
    }));
    insts.push(void_op(IrOp::Return));
    compute_module(insts)
}

pub(crate) fn stride_table(stride: u32, format: BufferFormat) -> Vec<u32> {
    let Some(element) = BufferElement::new(stride, format) else {
        panic!("stride {stride} must be representable");
    };
    let Some(bytes) = pack_buffer_stride_table(&[BufferStrideTableEntry::new(VIEW, element)])
    else {
        panic!("stride table must pack");
    };
    let (words, rest) = bytes.as_chunks::<4>();
    assert_eq!(rest, []);
    words.iter().copied().map(u32::from_le_bytes).collect()
}

pub(crate) fn run(
    module: &IrModule,
    stride: u32,
    format: BufferFormat,
    view: &[u32],
) -> BufferMemory {
    let spirv = match emit_via_registry(module, &target_wave32_max()) {
        Ok(spirv) => spirv,
        Err(err) => panic!("typed buffer module must emit: {err}"),
    };
    validate_spirv(&spirv.words);
    run_single_invocation(
        &spirv.words,
        BufferMemory::from([
            ((0, VIEW), view.to_vec()),
            ((0, OUTPUT), vec![0; 4]),
            (
                (
                    BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                    BUFFER_STRIDE_TABLE_BINDING,
                ),
                stride_table(stride, format),
            ),
        ]),
    )
}

pub(crate) fn load_at(
    access: BufferFormatAccess,
    byte_offset: u32,
    format: BufferFormat,
    view: &[u32],
) -> Vec<u32> {
    let memory = run(&load_module(access, byte_offset), 0, format, view);
    let count = usize::from(access.register_dwords());
    memory[&(0, OUTPUT)][..count].to_vec()
}

pub(crate) fn load(components: u8, format: BufferFormat, view: &[u32]) -> Vec<u32> {
    load_at(BufferFormatAccess::dwords(components), 0, format, view)
}

pub(crate) fn store(
    components: u8,
    stride: u32,
    format: BufferFormat,
    registers: &[u32],
) -> Vec<u32> {
    let module = store_module(BufferFormatAccess::dwords(components), 0, registers);
    let memory = run(&module, stride, format, &[0x5555_5555; 4]);
    memory[&(0, VIEW)].clone()
}

fn f(value: f32) -> u32 {
    value.to_bits()
}

#[test]
fn two_component_load_unpacks_halfwords_of_a_16_16_uint_view() {
    use BufferFormatLayout::Rg16;
    use BufferNumericFormat::Uint;
    let zbin = [0xBEEF_1234, 0xDEAD_DEAD];
    assert_eq!(load(2, typed(Rg16, Uint), &zbin), vec![0x1234, 0xBEEF]);
    assert_eq!(load(1, typed(Rg16, Uint), &zbin), vec![0x1234]);
    assert_eq!(
        load(4, typed(Rg16, Uint), &zbin),
        vec![0x1234, 0xBEEF, 0, 1]
    );
}

#[test]
fn views_without_a_format_load_consecutive_dwords() {
    let view = [0xBEEF_1234, 2, 3, 0x8000_0000];
    for components in 1..=4u8 {
        assert_eq!(
            load(components, RAW, &view),
            view[..usize::from(components)].to_vec()
        );
    }
}

#[test]
fn loads_convert_every_layout_and_numeric_class() {
    use BufferFormatLayout::{
        Bgra8, R8, R10G11B11, R11G11B10, R16, R32, Rg8, Rg16, Rg32, Rgb10A2, Rgb32, Rgba8, Rgba16,
        Rgba32,
    };
    use BufferNumericFormat::{Float, Sint, Snorm, Sscaled, Uint, Unorm, Uscaled};
    let cases: [(BufferFormatLayout, BufferNumericFormat, &[u32], [u32; 4]); 22] = [
        (R8, Uint, &[0xFFFF_FF7F], [0x7F, 0, 0, 1]),
        (R8, Snorm, &[0x0000_0080], [MINUS_ONE_F32, 0, 0, ONE_F32]),
        (Rg8, Sint, &[0x0000_01FF], [u32::MAX, 1, 0, 1]),
        (Rgba8, Unorm, &[0xFF00_00FF], [ONE_F32, 0, 0, ONE_F32]),
        (
            Rgba8,
            Snorm,
            &[0x0081_807F],
            [ONE_F32, MINUS_ONE_F32, MINUS_ONE_F32, 0],
        ),
        (Rgba8, Uint, &[0x0403_02FF], [0xFF, 2, 3, 4]),
        (
            Rgba8,
            Sint,
            &[0x7F80_01FF],
            [u32::MAX, 1, 0xFFFF_FF80, 0x7F],
        ),
        (Bgra8, Unorm, &[0x00FF_0000], [ONE_F32, 0, 0, 0]),
        (R16, Float, &[0x0000_3C00], [ONE_F32, 0, 0, ONE_F32]),
        (Rg16, Unorm, &[0x0000_FFFF], [ONE_F32, 0, 0, ONE_F32]),
        (
            Rg16,
            Snorm,
            &[0x8001_7FFF],
            [ONE_F32, MINUS_ONE_F32, 0, ONE_F32],
        ),
        (
            Rg16,
            Float,
            &[0xC000_3C00],
            [ONE_F32, 0xC000_0000, 0, ONE_F32],
        ),
        (
            Rg16,
            Uscaled,
            &[0x0007_0003],
            [0x4040_0000, 0x40E0_0000, 0, ONE_F32],
        ),
        (
            Rg16,
            Sscaled,
            &[0xFFFF_0003],
            [0x4040_0000, MINUS_ONE_F32, 0, ONE_F32],
        ),
        (Rgba16, Uint, &[0x0002_0001, 0xFFFF_0003], [1, 2, 3, 0xFFFF]),
        (
            Rgba16,
            Float,
            &[0x3800_3C00, 0x4200],
            [ONE_F32, 0x3F00_0000, 0x4040_0000, 0],
        ),
        (Rgb10A2, Unorm, &[0xC000_03FF], [ONE_F32, 0, 0, ONE_F32]),
        (Rgb10A2, Uint, &[0x8030_0801], [1, 2, 3, 2]),
        (R32, Float, &[0x4049_0FDB], [0x4049_0FDB, 0, 0, ONE_F32]),
        (Rg32, Uint, &[5, 6], [5, 6, 0, 1]),
        (Rgb32, Float, &[1, 2, 3], [1, 2, 3, ONE_F32]),
        (Rgba32, Sint, &[1, 2, 3, u32::MAX], [1, 2, 3, u32::MAX]),
    ];
    for (layout, numeric, view, expected) in cases {
        assert_eq!(
            load(4, typed(layout, numeric), view),
            expected.to_vec(),
            "{layout:?} {numeric:?}"
        );
    }
    let packed_float = 0x3C0 | (0x380 << 11) | (0x200 << 22);
    assert_eq!(
        load(4, typed(R11G11B10, Float), &[packed_float]),
        vec![ONE_F32, f(0.5), f(2.0), ONE_F32]
    );
    let packed_float = 0x1E0 | (0x380 << 10) | (0x400 << 21);
    assert_eq!(
        load(4, typed(R10G11B11, Float), &[packed_float]),
        vec![ONE_F32, f(0.5), f(2.0), ONE_F32]
    );
}

#[test]
fn sub_dword_views_load_from_the_addressed_bytes() {
    let format = typed(BufferFormatLayout::R8, BufferNumericFormat::Uint);
    let access = BufferFormatAccess::dwords(1);
    let view = [0x4433_2211, 0x8877_6655];
    for (byte, expected) in [(0, 0x11), (3, 0x44), (5, 0x66)] {
        assert_eq!(load_at(access, byte, format, &view), vec![expected]);
    }
}

#[test]
fn half_register_loads_pack_converted_components() {
    use BufferFormatLayout::{Rg16, Rgba8, Rgba16};
    use BufferNumericFormat::{Float, Snorm, Uint};
    let halves = |components, format, view: &[u32]| {
        load_at(BufferFormatAccess::halves(components), 0, format, view)
    };
    assert_eq!(
        halves(4, typed(Rgba8, Uint), &[0x0403_02FF]),
        vec![0x0002_00FF, 0x0004_0003]
    );
    assert_eq!(
        halves(4, typed(Rgba16, Float), &[0x3800_3C00, 0xC000_4200]),
        vec![0x3800_3C00, 0xC000_4200]
    );
    assert_eq!(
        halves(4, typed(Rg16, Snorm), &[0x8001_7FFF]),
        vec![0xBC00_3C00, 0x3C00_0000]
    );
    assert_eq!(halves(4, RAW, &[7, 8, 9, 10]), vec![7, 8]);
}

#[test]
fn stores_encode_components_and_leave_following_dwords_untouched() {
    use BufferFormatLayout::{R11G11B10, R32, Rg16, Rgb10A2, Rgba8, Rgba16};
    use BufferNumericFormat::{Float, Sint, Snorm, Uint, Unorm};
    const OLD: u32 = 0x5555_5555;
    let cases: [(BufferFormatLayout, BufferNumericFormat, [u32; 4], [u32; 2]); 10] = [
        (Rg16, Uint, [0x1234, 0xBEEF, 9, 9], [0xBEEF_1234, OLD]),
        (Rg16, Uint, [0x1_0000, 1, 0, 0], [0x0001_FFFF, OLD]),
        (
            Rg16,
            Sint,
            [0xFFFF_0000, 0x7FFF_FFFF, 0, 0],
            [0x7FFF_8000, OLD],
        ),
        (Rg16, Snorm, [f(1.0), f(-2.0), 0, 0], [0x8001_7FFF, OLD]),
        (Rg16, Float, [f(1.0), f(-2.0), 0, 0], [0xC000_3C00, OLD]),
        (
            Rgba8,
            Unorm,
            [f(0.2), f(-1.0), f(2.0), f(1.0)],
            [0xFFFF_0033, OLD],
        ),
        (
            Rgb10A2,
            Unorm,
            [f(1.0), 0, f(1.0), f(1.0)],
            [0xFFF0_03FF, OLD],
        ),
        (R32, Uint, [0xDEAD_BEEF, 1, 2, 3], [0xDEAD_BEEF, OLD]),
        (Rgba16, Uint, [1, 2, 3, 4], [0x0002_0001, 0x0004_0003]),
        (
            R11G11B10,
            Float,
            [f(1.0), f(0.5), f(2.0), 0],
            [0x3C0 | (0x380 << 11) | (0x200 << 22), OLD],
        ),
    ];
    for (layout, numeric, registers, expected) in cases {
        let stored = store(4, 0, typed(layout, numeric), &registers);
        assert_eq!(stored[..2], expected, "{layout:?} {numeric:?}");
        assert_eq!(stored[2..], [OLD; 2], "{layout:?} {numeric:?}");
    }
}

#[test]
fn stores_to_views_without_a_format_stop_at_the_element_stride() {
    const OLD: u32 = 0x5555_5555;
    let registers = [1, 2, 3, 4];
    assert_eq!(store(4, 0, RAW, &registers), vec![1, 2, 3, 4]);
    assert_eq!(store(4, 16, RAW, &registers), vec![1, 2, 3, 4]);
    assert_eq!(store(4, 8, RAW, &registers), vec![1, 2, OLD, OLD]);
    assert_eq!(store(1, 0, RAW, &[9]), vec![9, OLD, OLD, OLD]);
}

#[test]
fn sub_dword_stores_replace_only_the_addressed_bytes() {
    use BufferFormatLayout::{R8, R16};
    use BufferNumericFormat::{Float, Uint};
    let stored = |byte, format, value| {
        let module = store_module(BufferFormatAccess::dwords(1), byte, &[value]);
        run(&module, 0, format, &[0x4433_2211])[&(0, VIEW)][0]
    };
    assert_eq!(stored(2, typed(R8, Uint), 0xAB), 0x44AB_2211);
    assert_eq!(stored(0, typed(R8, Uint), 0x1FF), 0x4433_22FF);
    assert_eq!(stored(2, typed(R16, Float), ONE_F32), 0x3C00_2211);
}

#[test]
fn half_register_stores_widen_components_before_encoding() {
    use BufferFormatLayout::{Rg16, Rgba8};
    use BufferNumericFormat::{Sint, Snorm, Unorm};
    let stored = |format, registers: &[u32]| {
        let module = store_module(BufferFormatAccess::halves(4), 0, registers);
        run(&module, 0, format, &[0; 4])[&(0, VIEW)].clone()
    };
    assert_eq!(
        stored(typed(Rg16, Snorm), &[0xBC00_3C00, 0])[0],
        0x8001_7FFF
    );
    assert_eq!(stored(typed(Rg16, Sint), &[0xFFFE_0003, 0])[0], 0xFFFE_0003);
    assert_eq!(
        stored(typed(Rgba8, Unorm), &[0x0000_3C00, 0x3C00_0000])[0],
        0xFF00_00FF
    );
    assert_eq!(stored(RAW, &[7, 8]), vec![7, 8, 0, 0]);
}
