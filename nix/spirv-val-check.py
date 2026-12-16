# SPDX-License-Identifier: MIT
from dataclasses import dataclass
import os
import re
import struct
import subprocess
import sys
import tempfile


MD5_K = [
    0xD76AA478, 0xE8C7B756, 0x242070DB, 0xC1BDCEEE, 0xF57C0FAF, 0x4787C62A, 0xA8304613, 0xFD469501,
    0x698098D8, 0x8B44F7AF, 0xFFFF5BB1, 0x895CD7BE, 0x6B901122, 0xFD987193, 0xA679438E, 0x49B40821,
    0xF61E2562, 0xC040B340, 0x265E5A51, 0xE9B6C7AA, 0xD62F105D, 0x02441453, 0xD8A1E681, 0xE7D3FBC8,
    0x21E1CDE6, 0xC33707D6, 0xF4D50D87, 0x455A14ED, 0xA9E3E905, 0xFCEFA3F8, 0x676F02D9, 0x8D2A4C8A,
    0xFFFA3942, 0x8771F681, 0x6D9D6122, 0xFDE5380C, 0xA4BEEA44, 0x4BDECFA9, 0xF6BB4B60, 0xBEBFBC70,
    0x289B7EC6, 0xEAA127FA, 0xD4EF3085, 0x04881D05, 0xD9D4D039, 0xE6DB99E5, 0x1FA27CF8, 0xC4AC5665,
    0xF4292244, 0x432AFF97, 0xAB9423A7, 0xFC93A039, 0x655B59C3, 0x8F0CCC92, 0xFFEFF47D, 0x85845DD1,
    0x6FA87E4F, 0xFE2CE6E0, 0xA3014314, 0x4E0811A1, 0xF7537E82, 0xBD3AF235, 0x2AD7D2BB, 0xEB86D391,
]

MD5_SHIFTS = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
]

WAVE32_TARGET_FLAGS = [
    "--subgroup-size", "32",
    "--subgroup-min", "16",
    "--subgroup-max", "32",
    "--max-shared-bytes", "32768",
    "--max-ubo-bytes", "65536",
]


@dataclass(frozen=True)
class ToolPaths:
    shader_tool: str
    llvm_mc: str
    objcopy: str
    spirv_val: str
    spirv_dis: str
    workdir: str


def md5_compress(state: list[int], block: bytes) -> None:
    words = struct.unpack("<16I", block)
    a, b, c, d = state
    for i in range(64):
        if i < 16:
            f, g = (b & c) | ((~b & 0xFFFFFFFF) & d), i
        elif i < 32:
            f, g = (d & b) | ((~d & 0xFFFFFFFF) & c), (5 * i + 1) % 16
        elif i < 48:
            f, g = b ^ c ^ d, (3 * i + 5) % 16
        else:
            f, g = c ^ (b | (~d & 0xFFFFFFFF)), (7 * i) % 16
        s = (a + f + MD5_K[i] + words[g]) & 0xFFFFFFFF
        shift = MD5_SHIFTS[i]
        rot = ((s << shift) | (s >> (32 - shift))) & 0xFFFFFFFF
        a, b, c, d = d, (b + rot) & 0xFFFFFFFF, b, c
    state[0] = (state[0] + a) & 0xFFFFFFFF
    state[1] = (state[1] + b) & 0xFFFFFFFF
    state[2] = (state[2] + c) & 0xFFFFFFFF
    state[3] = (state[3] + d) & 0xFFFFFFFF


def compute_dxbc_digest(body: bytes) -> bytes:
    bit_len = (len(body) * 8) & 0xFFFFFFFF
    dxbc_hi = (bit_len >> 2) | 1
    state = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476]
    pos = 0
    while pos + 64 <= len(body):
        md5_compress(state, body[pos : pos + 64])
        pos += 64
    rem = body[pos:]
    if len(rem) >= 56:
        blk = bytearray(64)
        blk[: len(rem)] = rem
        blk[len(rem)] = 0x80
        md5_compress(state, bytes(blk))
        final_blk = bytearray(64)
        struct.pack_into("<I", final_blk, 0, bit_len)
        struct.pack_into("<I", final_blk, 60, dxbc_hi)
        md5_compress(state, bytes(final_blk))
    else:
        blk = bytearray(64)
        struct.pack_into("<I", blk, 0, bit_len)
        blk[4 : 4 + len(rem)] = rem
        blk[4 + len(rem)] = 0x80
        struct.pack_into("<I", blk, 60, dxbc_hi)
        md5_compress(state, bytes(blk))
    return struct.pack("<4I", *state)


def build_dxbc(chunks: list[tuple[bytes, bytes]]) -> bytes:
    chunk_count = len(chunks)
    table_end = 32 + chunk_count * 4
    offsets = []
    payloads = bytearray()
    for fourcc, data in chunks:
        offsets.append(table_end + len(payloads))
        payloads += fourcc + struct.pack("<I", len(data)) + data
    total_size = table_end + len(payloads)
    body = struct.pack("<3I", 1, total_size, chunk_count)
    body += struct.pack(f"<{chunk_count}I", *offsets)
    body += payloads
    digest = compute_dxbc_digest(body)
    return b"DXBC" + digest + body


def build_rts0_descriptor_table(ranges: list[tuple[int, int, int, int]]) -> bytes:
    num_ranges = len(ranges)
    params_offset = 24
    table_offset = params_offset + 12
    ranges_offset = table_offset + 8
    out = bytearray()
    out += struct.pack("<6I", 2, 1, params_offset, 0, 0, 0)
    out += struct.pack("<3I", 0, 0, table_offset)
    out += struct.pack("<2I", num_ranges, ranges_offset)
    for range_type, count, base_reg, space in ranges:
        out += struct.pack("<6I", range_type, count, base_reg, space, 0, 0xFFFFFFFF)
    return bytes(out)


def build_xdat(
    stage: int,
    hw_stage: int,
    wave_size: int,
    user_sgprs: int,
    input_vgprs: int,
    wg_size: tuple[int, int, int],
    interpolants: list[tuple[int, int]],
    bytecode: bytes,
) -> bytes:
    out = bytearray()
    out += b"XDAT"
    out += struct.pack(
        "<HBBBBBB3I2HI",
        1, stage, hw_stage, wave_size, user_sgprs, input_vgprs, 0,
        wg_size[0], wg_size[1], wg_size[2], len(interpolants), 0, len(bytecode),
    )
    for loc, mode in interpolants:
        out += struct.pack("<IBBBB", loc, mode, 0, 0, 0)
    out += bytecode
    return bytes(out)


def assemble_gfx1030(tools: ToolPaths, name: str, asm_text: str, wave64: bool = False) -> bytes:
    obj_path = os.path.join(tools.workdir, f"{name}.o")
    bin_path = os.path.join(tools.workdir, f"{name}.bin")
    mc_cmd = [
        tools.llvm_mc, "-triple=amdgcn", "-mcpu=gfx1030", "-filetype=obj", "-o", obj_path,
    ]
    if wave64:
        mc_cmd.append("-mattr=-wavefrontsize32,+wavefrontsize64")
    res = subprocess.run(mc_cmd, input=asm_text.encode("utf-8"), capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"llvm-mc failed for {name}:\n{res.stderr.decode()}")
    res2 = subprocess.run(
        [tools.objcopy, "-O", "binary", "--only-section=.text", obj_path, bin_path],
        capture_output=True, check=False,
    )
    if res2.returncode != 0:
        raise RuntimeError(f"llvm-objcopy failed for {name}:\n{res2.stderr.decode()}")
    with open(bin_path, "rb") as f:
        return f.read()


def emit_and_validate(
    tools: ToolPaths,
    name: str,
    container: bytes,
    extra_flags: list[str],
    expected_stdout: list[str],
    required_dis: list[str],
    forbidden_dis: list[str],
) -> str:
    dxbc_path = os.path.join(tools.workdir, f"{name}.dxbc")
    spv_path = os.path.join(tools.workdir, f"{name}.spv")
    with open(dxbc_path, "wb") as f:
        f.write(container)

    cmd = [tools.shader_tool, dxbc_path, "--emit-spirv", spv_path, *WAVE32_TARGET_FLAGS, *extra_flags]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"uvr-shader-tool failed for {name}:\n{res.stderr}")
    stdout = res.stdout.strip()
    print(f"[{name}] {stdout}")
    for sub in expected_stdout:
        if sub not in stdout:
            raise RuntimeError(f"{name}: expected {sub!r} in output {stdout!r}")

    val = subprocess.run(
        [tools.spirv_val, "--target-env", "vulkan1.3", spv_path],
        capture_output=True, text=True, check=False,
    )
    dis = subprocess.run([tools.spirv_dis, spv_path], capture_output=True, text=True, check=True)
    if val.returncode != 0:
        raise RuntimeError(f"spirv-val failed for {name}:\n{val.stderr}\n--- disassembly ---\n{dis.stdout}")

    for token in required_dis:
        if token not in dis.stdout:
            raise RuntimeError(f"{name}: missing expected token {token!r} in disassembly:\n{dis.stdout}")
    for bad in forbidden_dis:
        if bad in dis.stdout:
            raise RuntimeError(f"{name}: forbidden token {bad!r} found in disassembly:\n{dis.stdout}")
    return dis.stdout


def assert_rcp_uses_float_one(dis: str) -> None:
    m_const = re.search(r"(%\w+)\s*=\s*OpConstant\s+%float\s+1(?:\.0+)?\b", dis)
    if m_const is None:
        raise RuntimeError(f"compute_fp16_fallback: expected float 1.0 OpConstant:\n{dis}")
    one_id = m_const.group(1)
    if not re.search(rf"OpFDiv\s+%float\s+{re.escape(one_id)}\s+%\w+", dis):
        raise RuntimeError(f"compute_fp16_fallback: OpFDiv numerator is not {one_id} (1.0f32):\n{dis}")


def run_graphics_checks(tools: ToolPaths) -> None:
    vs_asm = """
        .text
        s_load_dword s4, s[0:1], 0x0
        buffer_load_dword v6, v0, s[4:7], 0 offen
        v_cvt_f32_u32_e32 v3, v0
        v_add_f32_e32 v4, v3, v2
        v_add_f32_e32 v5, s4, v4
        v_add_f32_e32 v5, v5, v6
        exp pos0 v3, v4, v5, v3 done
        exp param0 v4, v5, v3, v4
        s_endpgm
    """
    vs_code = assemble_gfx1030(tools, "vs", vs_asm)
    vs_dxbc = build_dxbc([
        (b"RTS0", build_rts0_descriptor_table([(2, 1, 0, 0), (1, 1, 1, 0)])),
        (b"XDAT", build_xdat(0, 0, 32, 8, 3, (1, 1, 1), [], vs_code)),
    ])
    vs_dis = emit_and_validate(
        tools, "vertex", vs_dxbc, [],
        ["stage=vertex", "workgroup_x_divisor=1"],
        ["NonWritable"], [],
    )
    if not re.search(r"OpDecorate\s+%\w+\s+NonWritable", vs_dis):
        raise RuntimeError(f"vertex: expected OpDecorate ... NonWritable:\n{vs_dis}")

    fs_asm = """
        .text
        v_interp_p1_f32 v2, v0, attr0.x
        v_interp_p2_f32 v2, v1, attr0.x
        v_interp_p1_f32 v3, v0, attr0.y
        v_interp_p2_f32 v3, v1, attr0.y
        image_sample v[4:7], v[2:3], s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D
        v_fmac_f32_e32 v4, v5, v6
        v_sin_f32_e32 v4, v4
        v_cmp_gt_f32_e32 vcc_lo, 0.5, v4
        s_and_saveexec_b32 s0, vcc_lo
        exp null v0, v0, v0, v0 done vm
        s_mov_b32 exec_lo, s0
        exp mrt0 v4, v5, v6, v7 done
        s_endpgm
    """
    fs_code = assemble_gfx1030(tools, "fs", fs_asm)
    fs_dxbc = build_dxbc([
        (b"RTS0", build_rts0_descriptor_table([(0, 1, 2, 0), (3, 1, 1, 0)])),
        (b"XDAT", build_xdat(6, 4, 32, 12, 2, (1, 1, 1), [(0, 2)], fs_code)),
    ])
    emit_and_validate(
        tools, "fragment_demote", fs_dxbc, [],
        ["stage=fragment", "workgroup_x_divisor=1"],
        ["SPV_EXT_demote_to_helper_invocation", "OpDemoteToHelperInvocation"], [],
    )
    emit_and_validate(
        tools, "fragment_kill_fallback", fs_dxbc, ["--no-demote"],
        ["stage=fragment", "workgroup_x_divisor=1"],
        ["OpKill"],
        ["SPV_EXT_demote_to_helper_invocation", "OpDemoteToHelperInvocation"],
    )


def run_compute_checks(tools: ToolPaths) -> None:
    cs_cfg_asm = """
        .text
        s_mov_b32 s2, 0
        s_cmp_eq_u32 s2, 0
        s_cbranch_scc0 .Lelse
        s_mov_b32 s3, 1
        s_branch .Lmerge
        .Lelse:
        s_mov_b32 s3, 2
        .Lmerge:
        s_mov_b32 s4, 0
        .Lloop:
        s_add_u32 s4, s4, s3
        s_cmp_lt_u32 s4, 8
        s_cbranch_scc1 .Lloop
        v_lshlrev_b32_e32 v1, 2, v0
        v_mov_b32_e32 v2, s4
        ds_write_b32 v1, v2
        s_barrier
        ds_read_b32 v3, v1
        buffer_store_dword v3, v1, s[0:3], 0 offen
        s_endpgm
    """
    cs_cfg_code = assemble_gfx1030(tools, "cs_cfg", cs_cfg_asm)
    cs_cfg_dxbc = build_dxbc([
        (b"RTS0", build_rts0_descriptor_table([(1, 1, 0, 0)])),
        (b"XDAT", build_xdat(7, 5, 32, 4, 1, (64, 1, 1), [], cs_cfg_code)),
    ])
    emit_and_validate(
        tools, "compute_cfg_loop_shared", cs_cfg_dxbc, [],
        ["stage=compute", "workgroup_x_divisor=1"],
        ["OpLoopMerge", "OpControlBarrier"], [],
    )

    w32_asm = """
        .text
        v_cmp_gt_u32_e32 vcc_lo, 16, v0
        v_readfirstlane_b32 s4, v0
        v_mov_b32_dpp v1, v0 dpp8:[1,0,3,2,5,4,7,6]
        ds_swizzle_b32 v2, v0 offset:swizzle(QUAD_PERM,1,0,3,2)
        v_add_nc_u32_e32 v3, v1, v2
        v_add_nc_u32_e32 v3, s4, v3
        v_xor_b32_e32 v3, vcc_lo, v3
        v_lshlrev_b32_e32 v4, 2, v0
        buffer_store_dword v3, v4, s[0:3], 0 offen
        s_endpgm
    """
    w32_code = assemble_gfx1030(tools, "cs_w32", w32_asm)
    w32_dxbc = build_dxbc([
        (b"RTS0", build_rts0_descriptor_table([(1, 1, 0, 0)])),
        (b"XDAT", build_xdat(7, 5, 32, 4, 1, (64, 1, 1), [], w32_code)),
    ])
    emit_and_validate(
        tools, "compute_wave32_native", w32_dxbc, [],
        ["stage=compute", "required_subgroup_size=32", "require_full_subgroups=true", "workgroup_x_divisor=1"],
        ["OpGroupNonUniformBallot", "LocalSize 64 1 1"], [],
    )

    w64_asm = """
        .text
        v_cmp_gt_u32_e32 vcc, 32, v0
        s_and_saveexec_b64 s[4:5], vcc
        v_readfirstlane_b32 s6, v0
        v_readlane_b32 s7, v0, s6
        v_add_nc_u32_e32 v1, s7, v0
        v_lshlrev_b32_e32 v2, 2, v0
        buffer_store_dword v1, v2, s[0:3], 0 offen
        s_mov_b64 exec, s[4:5]
        s_endpgm
    """
    w64_code = assemble_gfx1030(tools, "cs_w64", w64_asm, wave64=True)
    w64_dxbc = build_dxbc([
        (b"RTS0", build_rts0_descriptor_table([(1, 1, 0, 0)])),
        (b"XDAT", build_xdat(7, 5, 64, 4, 1, (64, 1, 1), [], w64_code)),
    ])
    w64_dis = emit_and_validate(
        tools, "compute_wave64_on_wave32", w64_dxbc, [],
        ["stage=compute", "required_subgroup_size=32", "require_full_subgroups=true", "workgroup_x_divisor=2"],
        ["LocalSize 32 1 1"], [],
    )
    ballot_count = w64_dis.count("OpGroupNonUniformBallot")
    if ballot_count < 2:
        raise RuntimeError(
            f"compute_wave64_on_wave32: expected >= 2 OpGroupNonUniformBallot calls, got {ballot_count}:\n{w64_dis}"
        )


def run_precision_checks(tools: ToolPaths) -> None:
    fp16_asm = """
        .text
        v_cvt_f32_u32_e32 v1, v0
        v_cvt_f16_f32_e32 v2, v1
        v_add_f16_e32 v2, 1.0, v2
        v_rcp_f16_e32 v2, v2
        v_pk_add_f16 v3, v2, v2
        v_cvt_f32_f16_e32 v4, v3
        v_lshlrev_b32_e32 v5, 2, v0
        buffer_store_dword v4, v5, s[0:3], 0 offen
        s_endpgm
    """
    fp16_code = assemble_gfx1030(tools, "cs_fp16", fp16_asm)
    fp16_dxbc = build_dxbc([
        (b"RTS0", build_rts0_descriptor_table([(1, 1, 0, 0)])),
        (b"XDAT", build_xdat(7, 5, 32, 4, 1, (32, 1, 1), [], fp16_code)),
    ])
    fp16_fallback_dis = emit_and_validate(
        tools, "compute_fp16_fallback", fp16_dxbc, ["--no-fp16"],
        ["stage=compute", "workgroup_x_divisor=1"],
        ["OpQuantizeToF16"], ["OpCapability Float16"],
    )
    assert_rcp_uses_float_one(fp16_fallback_dis)

    emit_and_validate(
        tools, "compute_fp16_native", fp16_dxbc, [],
        ["stage=compute", "workgroup_x_divisor=1"],
        ["OpCapability Float16"], [],
    )

    int16_asm = """
        .text
        v_pk_add_i16 v1, v0, v0
        v_pk_add_u16 v2, v1, v0
        v_lshlrev_b32_e32 v3, 2, v0
        buffer_store_dword v2, v3, s[0:3], 0 offen
        s_endpgm
    """
    int16_code = assemble_gfx1030(tools, "cs_int16", int16_asm)
    int16_dxbc = build_dxbc([
        (b"RTS0", build_rts0_descriptor_table([(1, 1, 0, 0)])),
        (b"XDAT", build_xdat(7, 5, 32, 4, 1, (32, 1, 1), [], int16_code)),
    ])
    emit_and_validate(
        tools, "compute_int16_fallback", int16_dxbc, ["--no-int16"],
        ["stage=compute", "workgroup_x_divisor=1"],
        [], ["OpCapability Int16"],
    )


def main() -> None:
    shader_tool, llvm_mc, objcopy, spirv_val, spirv_dis = sys.argv[1:6]
    with tempfile.TemporaryDirectory() as workdir:
        tools = ToolPaths(shader_tool, llvm_mc, objcopy, spirv_val, spirv_dis, workdir)
        run_graphics_checks(tools)
        run_compute_checks(tools)
        run_precision_checks(tools)


if __name__ == "__main__":
    main()
