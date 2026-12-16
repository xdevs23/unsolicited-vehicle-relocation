// SPDX-License-Identifier: MIT

pub use uvr_guest_mem::Guid;

pub const IID_IUNKNOWN: Guid = Guid::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);

pub const IID_ID3D10BLOB: Guid = Guid::new(
    0x8BA5_FB08,
    0x5195,
    0x40E2,
    [0xAC, 0x58, 0x0D, 0x98, 0x9C, 0x3A, 0x01, 0x02],
);

pub const IID_ID3D12OBJECT: Guid = Guid::new(
    0xC4FE_C28F,
    0x7966,
    0x4E95,
    [0x9F, 0x94, 0xF4, 0x31, 0xCB, 0x56, 0xC3, 0xB8],
);

pub const IID_ID3D12DEVICE_CHILD: Guid = Guid::new(
    0x905D_B94B,
    0xA00C,
    0x4140,
    [0x9D, 0xF5, 0x2B, 0x64, 0xCA, 0x9E, 0xA3, 0x57],
);

pub const IID_ID3D12PAGEABLE: Guid = Guid::new(
    0x63EE_58FB,
    0x1268,
    0x4835,
    [0x86, 0xDA, 0xF0, 0x08, 0xCE, 0x62, 0xF0, 0xD6],
);

pub const IID_ID3D12ROOT_SIGNATURE: Guid = Guid::new(
    0xC54A_6B66,
    0x72DF,
    0x4EE8,
    [0x8B, 0xE5, 0xA9, 0x46, 0xA1, 0x42, 0x92, 0x14],
);

pub const IID_ID3D12ROOT_SIGNATURE_DESERIALIZER: Guid = Guid::new(
    0x34AB_647B,
    0x3CC8,
    0x46AC,
    [0x84, 0x1B, 0xC0, 0x96, 0x56, 0x45, 0xC0, 0x46],
);

pub const IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER: Guid = Guid::new(
    0x7F91_CE67,
    0x090C,
    0x4BB7,
    [0xB7, 0x8E, 0xED, 0x8F, 0xF2, 0xE3, 0x1D, 0xA0],
);

pub const IID_ID3D12PIPELINE_STATE: Guid = Guid::new(
    0x765A_30F3,
    0xF624,
    0x4C6F,
    [0xA8, 0x28, 0xAC, 0xE9, 0x48, 0x62, 0x24, 0x45],
);

pub const IID_ID3D12_QUERY_HEAP: Guid = Guid::new(
    0x0D96_58AE,
    0xED45,
    0x469E,
    [0xA6, 0x1D, 0x97, 0x0E, 0xC5, 0x83, 0xCA, 0xB4],
);

pub const IID_ID3D12_COMMAND_SIGNATURE: Guid = Guid::new(
    0xC36A_797C,
    0xEC80,
    0x4F0A,
    [0x89, 0x85, 0xA7, 0xB2, 0x47, 0x50, 0x82, 0xD1],
);

pub const IID_ID3D12HEAP: Guid = Guid::new(
    0x6B3B_2502,
    0x6E51,
    0x45B3,
    [0x90, 0xEE, 0x98, 0x84, 0x26, 0x5E, 0x8D, 0xF3],
);

pub const IID_ID3D12RESOURCE: Guid = Guid::new(
    0x6964_42BE,
    0xA72E,
    0x4059,
    [0xBC, 0x79, 0x5B, 0x5C, 0x98, 0x04, 0x0F, 0xAD],
);

pub const IID_ID3D12RESOURCE1: Guid = Guid::new(
    0x9D5E_227A,
    0x4430,
    0x4161,
    [0x88, 0xB3, 0x3E, 0xCA, 0x6B, 0xB1, 0x6E, 0x19],
);

pub const IID_ID3D12RESOURCE2: Guid = Guid::new(
    0xBE36_EC3B,
    0xEA85,
    0x4AEB,
    [0xA4, 0x5A, 0xE9, 0xD7, 0x64, 0x04, 0xA4, 0x95],
);

pub const IID_ID3D12DESCRIPTOR_HEAP: Guid = Guid::new(
    0x8EFB_471D,
    0x616C,
    0x4F49,
    [0x90, 0xF7, 0x12, 0x7B, 0xB7, 0x63, 0xFA, 0x51],
);

pub const IID_ID3D12COMMAND_ALLOCATOR: Guid = Guid::new(
    0x6102_DEE4,
    0xAF59,
    0x4B09,
    [0xB9, 0x99, 0xB4, 0x4D, 0x73, 0xF0, 0x9B, 0x24],
);

pub const IID_ID3D12COMMAND_QUEUE: Guid = Guid::new(
    0x0EC8_70A6,
    0x5D7E,
    0x4C22,
    [0x8C, 0xFC, 0x5B, 0xAA, 0xE0, 0x76, 0x16, 0xED],
);

pub const IID_ID3D12COMMAND_LIST: Guid = Guid::new(
    0x7116_D91C,
    0xE7E4,
    0x47CE,
    [0xB8, 0xC6, 0xEC, 0x81, 0x68, 0xF4, 0x37, 0xE5],
);

pub const IID_ID3D12GRAPHICS_COMMAND_LIST: Guid = Guid::new(
    0x5B16_0D0F,
    0xAC1B,
    0x4185,
    [0x8B, 0xA8, 0xB3, 0xAE, 0x42, 0xA5, 0xA4, 0x55],
);

pub const IID_ID3D12GRAPHICS_COMMAND_LIST1: Guid = Guid::new(
    0x5531_03FB,
    0x1FE7,
    0x4557,
    [0xBB, 0x38, 0x94, 0x6D, 0x7D, 0x0E, 0x7C, 0xA7],
);

pub const IID_ID3D12GRAPHICS_COMMAND_LIST2: Guid = Guid::new(
    0x38C3_E585,
    0xFF17,
    0x412C,
    [0x91, 0x50, 0x4F, 0xC6, 0xF9, 0xD7, 0x2A, 0x28],
);

pub const IID_ID3D12GRAPHICS_COMMAND_LIST3: Guid = Guid::new(
    0x6FDA_83A7,
    0xB84C,
    0x4E38,
    [0x9A, 0xC8, 0xC7, 0xBD, 0x22, 0x01, 0x6B, 0x3D],
);

pub const IID_ID3D12GRAPHICS_COMMAND_LIST4: Guid = Guid::new(
    0x8754_318E,
    0xD3A9,
    0x4541,
    [0x98, 0xCF, 0x64, 0x5B, 0x50, 0xDC, 0x48, 0x74],
);

pub const IID_ID3D12GRAPHICS_COMMAND_LIST5: Guid = Guid::new(
    0x5505_0859,
    0x4024,
    0x474C,
    [0x87, 0xF5, 0x64, 0x72, 0xEA, 0xEE, 0x44, 0xEA],
);

pub const IID_ID3D12GRAPHICS_COMMAND_LIST6: Guid = Guid::new(
    0xC382_7890,
    0xE548,
    0x4CFA,
    [0x96, 0xCF, 0x56, 0x89, 0xA9, 0x37, 0x0F, 0x80],
);

pub const IID_ID3D12FENCE: Guid = Guid::new(
    0x0A75_3DCF,
    0xC4D8,
    0x4B91,
    [0xAD, 0xF6, 0xBE, 0x5A, 0x60, 0xD9, 0x5A, 0x76],
);

pub const IID_ID3D12FENCE1: Guid = Guid::new(
    0x4336_85FE,
    0xE22B,
    0x4CA0,
    [0xA8, 0xDB, 0xB5, 0xB4, 0xF4, 0xDD, 0x0E, 0x4A],
);

pub const IID_ID3D12DEVICE: Guid = Guid::new(
    0x1898_19F1,
    0x1DB6,
    0x4B57,
    [0xBE, 0x54, 0x18, 0x21, 0x33, 0x9B, 0x85, 0xF7],
);

pub const IID_ID3D12DEVICE1: Guid = Guid::new(
    0x77AC_CE80,
    0x638E,
    0x4E65,
    [0x88, 0x95, 0xC1, 0xF2, 0x33, 0x86, 0x86, 0x3E],
);

pub const IID_ID3D12DEVICE2: Guid = Guid::new(
    0x30BA_A41E,
    0xB15B,
    0x475C,
    [0xA0, 0xBB, 0x1A, 0xF5, 0xC5, 0xB6, 0x43, 0x28],
);

pub const IID_ID3D12DEVICE3: Guid = Guid::new(
    0x81D6_DC07,
    0x1433,
    0x4F13,
    [0xB1, 0x67, 0xA3, 0xB8, 0xAF, 0x80, 0xF1, 0xD0],
);

pub const IID_ID3D12DEVICE4: Guid = Guid::new(
    0xE865_DF17,
    0xA9EE,
    0x46F9,
    [0xA4, 0x63, 0x30, 0x98, 0x31, 0x5A, 0xA2, 0xE5],
);

pub const IID_ID3D12DEVICE5: Guid = Guid::new(
    0x8B4F_173B,
    0x2FEA,
    0x4B80,
    [0x8F, 0x58, 0x43, 0x07, 0x1C, 0x3A, 0xF6, 0x3C],
);

pub const IID_ID3D12DEVICE6: Guid = Guid::new(
    0xC70B_221B,
    0x40E4,
    0x4A17,
    [0x89, 0xAF, 0x02, 0x5A, 0x07, 0x27, 0xA6, 0xDC],
);

pub const IID_ID3D12DEVICE7: Guid = Guid::new(
    0x5C01_4B53,
    0x68A1,
    0x4B9B,
    [0x8B, 0xCD, 0xF2, 0x7A, 0xE8, 0x88, 0x83, 0xC6],
);

pub const IID_ID3D12DEVICE8: Guid = Guid::new(
    0x9218_E6BB,
    0xF944,
    0x4F7E,
    [0xA7, 0x5C, 0xB1, 0xB2, 0xC7, 0xB7, 0x01, 0xF3],
);

pub const IID_ID3D12DEVICE9: Guid = Guid::new(
    0x4C80_E962,
    0xF032,
    0x4F60,
    [0xBC, 0x9E, 0xEB, 0xC2, 0xCF, 0xA1, 0xD8, 0x3C],
);

pub const IID_ID3D12DEVICE10: Guid = Guid::new(
    0x517F_8718,
    0xAA66,
    0x49F9,
    [0xB0, 0x2B, 0xA7, 0xAB, 0x89, 0xC0, 0x60, 0x31],
);

pub const IID_ID3D12DEVICE11: Guid = Guid::new(
    0x5405_C344,
    0xD457,
    0x444E,
    [0xB4, 0xDD, 0x23, 0x66, 0xE4, 0x5A, 0xEE, 0x39],
);

pub const IID_ID3D12DEVICE12: Guid = Guid::new(
    0x5AF4_C488,
    0x7E52,
    0x4A05,
    [0x8F, 0x8D, 0x4D, 0xF1, 0xA0, 0x6F, 0x9B, 0x43],
);

pub const DEVICE_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE,
    IID_ID3D12DEVICE1,
    IID_ID3D12DEVICE2,
    IID_ID3D12DEVICE3,
    IID_ID3D12DEVICE4,
    IID_ID3D12DEVICE5,
    IID_ID3D12DEVICE6,
    IID_ID3D12DEVICE7,
    IID_ID3D12DEVICE8,
    IID_ID3D12DEVICE9,
    IID_ID3D12DEVICE10,
    IID_ID3D12DEVICE11,
    IID_ID3D12DEVICE12,
];

pub const RESOURCE_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12RESOURCE,
    IID_ID3D12RESOURCE1,
    IID_ID3D12RESOURCE2,
];

pub const CMDLIST_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12COMMAND_LIST,
    IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12GRAPHICS_COMMAND_LIST1,
    IID_ID3D12GRAPHICS_COMMAND_LIST2,
    IID_ID3D12GRAPHICS_COMMAND_LIST3,
    IID_ID3D12GRAPHICS_COMMAND_LIST4,
    IID_ID3D12GRAPHICS_COMMAND_LIST5,
    IID_ID3D12GRAPHICS_COMMAND_LIST6,
];

pub const FENCE_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12FENCE,
    IID_ID3D12FENCE1,
];

pub const HEAP_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12HEAP,
];

pub const DESCRIPTOR_HEAP_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12DESCRIPTOR_HEAP,
];

pub const COMMAND_QUEUE_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12COMMAND_QUEUE,
];

pub const COMMAND_ALLOCATOR_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12COMMAND_ALLOCATOR,
];

pub const ROOT_SIGNATURE_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12ROOT_SIGNATURE,
];

pub const PIPELINE_STATE_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12PIPELINE_STATE,
];

pub const QUERY_HEAP_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12_QUERY_HEAP,
];

pub const COMMAND_SIGNATURE_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12OBJECT,
    IID_ID3D12DEVICE_CHILD,
    IID_ID3D12PAGEABLE,
    IID_ID3D12_COMMAND_SIGNATURE,
];

pub const BLOB_IIDS: &[Guid] = &[IID_IUNKNOWN, IID_ID3D10BLOB];

pub const ROOT_SIG_DESERIALIZER_IIDS: &[Guid] =
    &[IID_IUNKNOWN, IID_ID3D12ROOT_SIGNATURE_DESERIALIZER];

pub const VERSIONED_ROOT_SIG_DESERIALIZER_IIDS: &[Guid] = &[
    IID_IUNKNOWN,
    IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
];
