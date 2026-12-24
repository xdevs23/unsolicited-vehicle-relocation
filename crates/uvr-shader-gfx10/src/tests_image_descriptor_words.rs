// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    ImageDim, IrInst, IrModule, IrOp, ResourceKind, ResourceRef, UserSgprContent, UserSgprLayout,
    UserSgprSlot, ValueId, verify_module,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP2_OP_AND_B32, SOP2_OP_BFE_U32, SOP2_OP_CSELECT_B32,
    SOP2_OP_LSHL_B32, SOPC_OP_CMP_LG_U32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, mimg_op, sop1, sopp};
use crate::tests_ir_eval_ops::{
    eval_binary, eval_bitfield_extract, eval_convert, eval_unary, scalar_of,
};
use crate::tests_resource_heap::resource_heap_layout;
use crate::tests_sampler_heap::{
    smem_soff, sop2, sopc, try_lift_fragment, v_mov_b32_sgpr, v_readfirstlane_b32,
};

const LOAD_DWORDS_8: u8 = 0x03;
const LOAD_DWORDS_16: u8 = 0x04;
const BUFFER_LOAD_DWORD: u8 = 0x08;
const IMAGE_LOAD: u8 = 0x00;
const DESCRIPTOR: u8 = 8;
const NEXT_DESCRIPTOR: u8 = 16;
const TABLE: u8 = 28;
const LITERAL: u8 = 255;
const DIM_2D: u8 = 1;
const DIM_3D: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fetch {
    Table,
    SecondInTable,
    Heap,
}

impl Fetch {
    fn words(self) -> Vec<u32> {
        match self {
            Self::Table => load(LOAD_DWORDS_8, DESCRIPTOR, 0x40),
            Self::SecondInTable => load(LOAD_DWORDS_16, 0, 0x40),
            Self::Heap => {
                let mut words = vec![
                    sop1(SOP1_OP_MOV_B32, TABLE, 4),
                    sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80),
                ];
                words.extend(smem_soff(
                    LOAD_DWORDS_8,
                    DESCRIPTOR,
                    TABLE,
                    SMEM_SOFFSET_NULL,
                    7 * 32,
                ));
                words
            }
        }
    }
}

fn load(op: u8, first_sgpr: u8, offset: u32) -> Vec<u32> {
    let mut words = vec![sop1(SOP1_OP_MOV_B32, TABLE + 1, 0x80)];
    words.extend(smem_soff(op, first_sgpr, TABLE, SMEM_SOFFSET_NULL, offset));
    words
}

fn lift(fetch: Fetch, body: &[u32]) -> IrModule {
    let (user_sgprs, layout) = match fetch {
        Fetch::Heap => (8, resource_heap_layout(false).0),
        Fetch::Table | Fetch::SecondInTable => (
            30,
            UserSgprLayout {
                slots: vec![UserSgprSlot {
                    first_sgpr: TABLE,
                    content: UserSgprContent::DescriptorTable {
                        parameter: 0,
                        max_dword_offset: 64,
                    },
                }],
                spilled_slots: Vec::new(),
            },
        ),
    };
    let mut words = fetch.words();
    words.extend_from_slice(body);
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = match try_lift_fragment(&words, user_sgprs, layout, None) {
        Ok(module) => module,
        Err(err) => panic!("descriptor shader must lift, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
    module
}

fn instructions(module: &IrModule) -> impl Iterator<Item = &IrInst> {
    module.blocks.iter().flat_map(|block| &block.instructions)
}

fn size_queries(module: &IrModule) -> Vec<(ResourceRef, ImageDim)> {
    instructions(module)
        .filter_map(|inst| match inst.op {
            IrOp::ImageQuerySize { texture, dim, .. } => Some((texture, dim)),
            _ => None,
        })
        .collect()
}

fn queried_dims(module: &IrModule) -> Vec<ImageDim> {
    size_queries(module)
        .into_iter()
        .map(|(_, dim)| dim)
        .collect()
}

fn evaluate(module: &IrModule, id: ValueId, size: [u32; 4]) -> u64 {
    let Some(inst) = instructions(module).find(|inst| inst.result == Some(id)) else {
        panic!("{id:?} must be defined");
    };
    let scalar = scalar_of(inst.result_type);
    let operand = |id: ValueId| evaluate(module, id, size);
    let word = |id: ValueId| u32::try_from(operand(id)).unwrap_or(u32::MAX);
    match inst.op {
        IrOp::Const { bits } => bits,
        IrOp::Bitcast { value } => operand(value),
        IrOp::Convert { value } => {
            let source = instructions(module)
                .find(|inst| inst.result == Some(value))
                .map(|inst| scalar_of(inst.result_type));
            eval_convert(source.unwrap_or(scalar), scalar, operand(value))
        }
        IrOp::Unary { op, value } => eval_unary(op, scalar, operand(value)),
        IrOp::Binary { op, lhs, rhs } => eval_binary(op, scalar, operand(lhs), operand(rhs)),
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => u64::from(eval_bitfield_extract(
            word(value),
            word(offset),
            word(count),
            signed,
        )),
        IrOp::Extract { index, .. } => u64::from(size[usize::try_from(index).unwrap_or(0)]),
        ref other => panic!("unexpected {other:?} in a descriptor word"),
    }
}

fn exported<const N: usize>(module: &IrModule, size: [u32; 4]) -> [u32; N] {
    let elements = instructions(module)
        .filter_map(|inst| match inst.op {
            IrOp::StoreOutput { value, .. } => Some(value),
            _ => None,
        })
        .flat_map(|vector| {
            instructions(module)
                .find_map(|inst| match &inst.op {
                    IrOp::Construct { elements } if inst.result == Some(vector) => {
                        Some(elements.clone())
                    }
                    _ => None,
                })
                .unwrap_or_default()
        });
    let words: Vec<u32> = elements
        .take(N)
        .map(|id| u32::try_from(evaluate(module, id, size)).unwrap_or(u32::MAX))
        .collect();
    let Ok(words) = words.try_into() else {
        panic!("shader must export {N} components");
    };
    words
}

fn export_sgprs(sgprs: [u8; 4], target: u8, last: bool) -> Vec<u32> {
    let mut words: Vec<u32> = (4u8..)
        .zip(sgprs)
        .map(|(vgpr, sgpr)| v_mov_b32_sgpr(vgpr, sgpr))
        .collect();
    words.extend(exp_mrt(target, [4, 5, 6, 7], last));
    words
}

fn export_descriptor_words() -> Vec<u32> {
    let mut words = export_sgprs([1, 2, 3, 4].map(|word| DESCRIPTOR + word), 0, false);
    words.extend(export_sgprs([DESCRIPTOR + 5; 4], 1, true));
    words
}

fn image_load(dim: u8, descriptor: u8) -> [u32; 2] {
    mimg_op(IMAGE_LOAD, 0xF, dim, 0, 0, descriptor, 0)
}

struct DimensionCase {
    name: &'static str,
    mimg_dim: u8,
    queried: ImageDim,
    size: [u32; 4],
    words: [u32; 5],
}

const fn case(
    name: &'static str,
    mimg_dim: u8,
    queried: ImageDim,
    size: [u32; 4],
    [width, height, last_level, resource_type, last_slice]: [u32; 5],
) -> DimensionCase {
    DimensionCase {
        name,
        mimg_dim,
        queried,
        size,
        words: [
            (width & 3) << 30,
            (width >> 2) | (height << 14),
            (last_level << 16) | (resource_type << 28),
            last_slice,
            last_level << 4,
        ],
    }
}

const DIMENSION_CASES: [DimensionCase; 9] = [
    case("1D", 0, ImageDim::D1, [1000, 1, 1, 5], [999, 0, 4, 8, 0]),
    case(
        "2D",
        DIM_2D,
        ImageDim::D2,
        [16384, 1080, 1, 15],
        [16383, 1079, 14, 9, 0],
    ),
    case(
        "3D",
        DIM_3D,
        ImageDim::D3,
        [67, 48, 32, 2],
        [66, 47, 1, 10, 31],
    ),
    case(
        "cube",
        3,
        ImageDim::D2Array,
        [512, 512, 6, 10],
        [511, 511, 9, 11, 5],
    ),
    case(
        "cube array",
        3,
        ImageDim::D2Array,
        [256, 256, 24, 9],
        [255, 255, 8, 11, 23],
    ),
    case(
        "1D array",
        4,
        ImageDim::D1Array,
        [130, 12, 1, 3],
        [129, 0, 2, 12, 11],
    ),
    case(
        "2D array",
        5,
        ImageDim::D2Array,
        [1022, 14, 2048, 1],
        [1021, 13, 0, 13, 2047],
    ),
    case(
        "2D multisampled",
        6,
        ImageDim::D2Msaa,
        [1281, 721, 1, 4],
        [1280, 720, 2, 14, 0],
    ),
    case(
        "2D multisampled array",
        7,
        ImageDim::D2MsaaArray,
        [2, 1, 3, 8],
        [1, 0, 3, 15, 2],
    ),
];

#[test]
fn descriptor_words_hold_the_queried_size_for_every_dimension() {
    for fetch in [Fetch::Table, Fetch::SecondInTable, Fetch::Heap] {
        for case in &DIMENSION_CASES {
            let mut body = export_descriptor_words();
            body.extend(image_load(case.mimg_dim, DESCRIPTOR));
            body.extend(exp_mrt(2, [0, 1, 2, 3], true));
            let module = lift(fetch, &body);
            assert_eq!(
                exported(&module, case.size),
                case.words,
                "{fetch:?} {}",
                case.name
            );
            let dims = queried_dims(&module);
            assert_eq!(dims, [case.queried], "{fetch:?} {}", case.name);
        }
    }
}

#[test]
fn null_descriptors_report_one_texel_like_hardware() {
    let mut body = export_descriptor_words();
    body.extend(image_load(DIM_2D, DESCRIPTOR));
    body.extend(exp_mrt(2, [0, 1, 2, 3], true));
    let module = lift(Fetch::Table, &body);
    assert_eq!(exported(&module, [0; 4]), [0, 0, 9 << 28, 0, 0]);
}

fn extracted_field(word: u8, offset: u32, count: u32) -> Vec<u32> {
    let mut words = vec![
        sop2(SOP2_OP_BFE_U32, 40, DESCRIPTOR + word, LITERAL),
        (count << 16) | offset,
    ];
    words.extend(export_sgprs([40; 4], 0, true));
    words
}

#[test]
fn size_only_shaders_infer_the_dimension_from_the_fields_they_read() {
    for fetch in [Fetch::Table, Fetch::Heap] {
        for (name, body, dim) in [
            ("height", extracted_field(2, 14, 14), ImageDim::D2),
            ("depth", extracted_field(4, 0, 13), ImageDim::D3),
            ("array range", extracted_field(4, 0, 29), ImageDim::D2Array),
        ] {
            let module = lift(fetch, &body);
            assert_eq!(queried_dims(&module), [dim], "{fetch:?} {name}");
            let has_texture = module.bindings.iter().any(|binding| {
                matches!(
                    binding.kind,
                    ResourceKind::SampledTexture | ResourceKind::ResourceHeapSampledImages
                )
            });
            assert!(has_texture, "{fetch:?} {name}");
        }
    }
}

#[test]
fn unread_descriptor_words_add_no_queries_and_no_bindings() {
    for fetch in [Fetch::Table, Fetch::SecondInTable, Fetch::Heap] {
        let module = lift(fetch, &exp_mrt(0, [0, 1, 2, 3], true));
        assert!(size_queries(&module).is_empty(), "{fetch:?}");
        assert!(module.bindings.is_empty(), "{fetch:?}");
    }
}

#[test]
fn descriptor_bits_outside_the_size_fields_need_no_query() {
    for (name, body) in [
        ("base level", extracted_field(3, 12, 4)),
        ("address bits", extracted_field(1, 0, 16)),
        ("format", extracted_field(1, 20, 9)),
    ] {
        let module = lift(Fetch::Heap, &body);
        assert!(size_queries(&module).is_empty(), "{name}");
        assert_eq!(exported(&module, [64; 4]), [0; 4], "{name}");
    }
}

#[test]
fn buffer_descriptors_never_become_images() {
    let mut body = smem_soff(BUFFER_LOAD_DWORD, 44, DESCRIPTOR, SMEM_SOFFSET_NULL, 0).to_vec();
    body.extend(export_sgprs(
        [44, DESCRIPTOR + 1, DESCRIPTOR + 2, DESCRIPTOR + 3],
        0,
        true,
    ));
    for fetch in [Fetch::Table, Fetch::Heap] {
        let module = lift(fetch, &body);
        assert!(size_queries(&module).is_empty(), "{fetch:?}");
        assert!(
            instructions(&module).any(|inst| matches!(inst.op, IrOp::BufferStride { .. })),
            "{fetch:?} must emit BufferStride for demanded word 1"
        );
        assert!(
            instructions(&module).any(|inst| matches!(inst.op, IrOp::BufferByteLength { .. })),
            "{fetch:?} must emit BufferByteLength for demanded word 2"
        );
        assert!(
            !module.bindings.iter().any(|binding| matches!(
                binding.kind,
                ResourceKind::SampledTexture
                    | ResourceKind::StorageTexture
                    | ResourceKind::ResourceHeapSampledImages
            )),
            "{fetch:?}"
        );
    }
}

#[test]
fn moved_descriptors_keep_the_dimension_of_the_access_in_a_later_block() {
    let mut body: Vec<u32> = (0..8)
        .step_by(2)
        .map(|lane| sop1(SOP1_OP_MOV_B64, 48 + lane, DESCRIPTOR + lane))
        .collect();
    let access = image_load(DIM_3D, 48);
    body.push(sopp(SOPP_OP_CBRANCH_SCC0, 2));
    body.extend(access);
    body.extend(export_sgprs([49, 50, 51, 52], 0, true));
    for fetch in [Fetch::Table, Fetch::Heap] {
        let mut read_back = body.clone();
        read_back.extend(exp_mrt(1, [0, 1, 2, 3], true));
        let module = lift(fetch, &read_back);
        assert_eq!(queried_dims(&module), [ImageDim::D3], "{fetch:?}");
        assert_eq!(
            exported(&module, [9, 10, 11, 1]),
            [0, 2 | (9 << 14), 10 << 28, 10],
            "{fetch:?}"
        );
    }
}

#[test]
fn unconditionally_overwritten_descriptor_register_does_not_query_it() {
    let mut body = image_load(DIM_2D, DESCRIPTOR).to_vec();
    body.push(sop1(SOP1_OP_MOV_B32, DESCRIPTOR + 2, 0x80 + 9));
    body.push(sop2(SOP2_OP_LSHL_B32, 40, DESCRIPTOR + 2, 0x80 + 1));
    body.extend(export_sgprs([40; 4], 0, false));
    body.extend(exp_mrt(1, [0, 1, 2, 3], true));
    assert_eq!(queried_dims(&lift(Fetch::Table, &body)), Vec::new());
}

#[test]
fn conditionally_overwritten_descriptor_word_still_queries_on_live_path() {
    let mut body = image_load(DIM_2D, DESCRIPTOR).to_vec();
    body.push(sopp(SOPP_OP_CBRANCH_SCC0, 1));
    body.push(sop1(SOP1_OP_MOV_B32, DESCRIPTOR + 2, 0x80 + 9));
    body.push(sop2(SOP2_OP_LSHL_B32, 40, DESCRIPTOR + 2, 0x80 + 1));
    body.extend(export_sgprs([40; 4], 0, false));
    body.extend(exp_mrt(1, [0, 1, 2, 3], true));
    assert_eq!(queried_dims(&lift(Fetch::Table, &body)), [ImageDim::D2]);
}

#[test]
fn comparing_whole_descriptors_needs_no_query() {
    let mut body = image_load(DIM_2D, DESCRIPTOR).to_vec();
    body.push(sopc(SOPC_OP_CMP_LG_U32, DESCRIPTOR + 2, 2));
    body.push(sop2(SOP2_OP_CSELECT_B32, 40, 0x80 + 1, 0x80));
    body.extend(export_sgprs([40; 4], 0, false));
    body.extend(exp_mrt(1, [0, 1, 2, 3], true));
    assert_eq!(queried_dims(&lift(Fetch::SecondInTable, &body)), Vec::new());
}

fn heap_fetch_of_first_lane(vgpr: u8, descriptor: u8) -> Vec<u32> {
    let mut words = vec![v_readfirstlane_b32(41, vgpr)];
    words.push(sop2(SOP2_OP_LSHL_B32, 41, 41, 0x80 + 5));
    words.extend(smem_soff(LOAD_DWORDS_8, descriptor, TABLE, 41, 0));
    words
}

#[test]
fn separate_fetches_of_one_dynamic_descriptor_share_its_dimension() {
    let mut body = heap_fetch_of_first_lane(1, DESCRIPTOR);
    body.push(sop2(SOP2_OP_AND_B32, 40, DESCRIPTOR + 2, LITERAL));
    body.push(0x0FFF_C000);
    body.extend(export_sgprs([40; 4], 0, false));
    body.extend(heap_fetch_of_first_lane(1, NEXT_DESCRIPTOR));
    body.extend(image_load(DIM_3D, NEXT_DESCRIPTOR));
    body.extend(exp_mrt(1, [0, 1, 2, 3], true));
    let module = lift(Fetch::Heap, &body);
    assert_eq!(queried_dims(&module), [ImageDim::D3]);
}

#[test]
fn descriptors_chosen_by_a_branch_are_each_queried() {
    let mut body = vec![sopp(SOPP_OP_CBRANCH_SCC0, 3)];
    body.extend(smem_soff(
        LOAD_DWORDS_8,
        DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x60,
    ));
    body.push(sopp(SOPP_OP_BRANCH, 2));
    body.extend(smem_soff(
        LOAD_DWORDS_8,
        DESCRIPTOR,
        TABLE,
        SMEM_SOFFSET_NULL,
        0x80,
    ));
    body.extend(image_load(DIM_2D, DESCRIPTOR));
    body.push(sop2(SOP2_OP_BFE_U32, 40, DESCRIPTOR + 2, LITERAL));
    body.push((14 << 16) + 14);
    body.extend(export_sgprs([40; 4], 0, false));
    body.extend(exp_mrt(1, [0, 1, 2, 3], true));
    let queries = size_queries(&lift(Fetch::Table, &body));
    assert_eq!(queries.len(), 2);
    assert_ne!(queries[0].0, queries[1].0);
    assert!(queries.iter().all(|&(_, dim)| dim == ImageDim::D2));
}
