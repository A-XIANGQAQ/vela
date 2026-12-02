#!/usr/bin/env python3
"""
Clean-room SPIR-V lowering for running AMD FSR 4.1.1 INT8 pre/post compute
shaders (from Vela's `provider/vela_assets/fsr411/general/1080/`) on Qualcomm
Adreno proprietary Vulkan drivers (QGLC) as well as Mesa Turnip:

  1. Remove `OpCapability Int8` (`OpSConvert %v4char` / `OpUConvert %v4uchar` ->
     `OpBitcast %uint`, and reverse `OpBitcast %v4uchar` -> `OpBitcast %v4char`
     -> `OpSConvert %v4int`), rewriting 8-bit vector pack/unpack sequences into
     exact 32-bit bitwise operations and `OpBitFieldSExtract`.
     Qualcomm QGLC miscompiles 8-bit packed conversions (zeroing odd bytes and
     dropping lanes 2 & 3).
  2. For `pass-01-npu.spv` (`skip_inter_store=True`), drop the redundant stores
     to the GPU U-Net intermediate buffer (`%_34`, DescriptorSet 2 Binding 0)
     immediately following each signed 4x8 pack, keeping only the 64-bit BDA
     writes to the shared NPU input buffer.
  3. Replace `OpSUDot %uint %a %b PackedVectorFormat4x8Bit` (used in `pass-28.spv`)
     and strip `OpCapability DotProduct*` / `SPV_KHR_integer_dot_product` with
     a pure 32-bit helper function `%_fix_sudot(a, b)` computing
     sum_{i=0..3} BitFieldSExtract(a, 8i, 8) * BitFieldUExtract(b, 8i, 8).

Every output module is assembled with `spirv-as` and validated with `spirv-val`.
"""
import argparse
import hashlib
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile


def find_spirv_tool(name: str, tools_dir: str | None) -> str:
    candidates = []
    if tools_dir:
        candidates.append(os.path.join(tools_dir, name))
        candidates.append(os.path.join(tools_dir, name + ".exe"))
    vk_sdk = os.environ.get("VULKAN_SDK")
    if vk_sdk:
        for sub in ("bin", "Bin"):
            candidates.append(os.path.join(vk_sdk, sub, name))
            candidates.append(os.path.join(vk_sdk, sub, name + ".exe"))
    for path in candidates:
        if os.path.isfile(path):
            return path
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"Could not locate '{name}'. Put SPIRV-Tools on PATH, set VULKAN_SDK, "
        "or pass --spirv-tools-dir."
    )


def spv_ver(path: str) -> str:
    with open(path, "rb") as f:
        hdr = struct.unpack("<IIIII", f.read(20))
    return f"spv{(hdr[1] >> 16) & 0xFF}.{(hdr[1] >> 8) & 0xFF}"


def patch_spv(
    in_spv: str,
    out_spv: str,
    work_dir: str,
    dis_bin: str,
    asm_bin: str,
    val_bin: str,
    skip_inter_store: bool = False,
    replace_sudot: bool = True,
) -> str:
    ver = spv_ver(in_spv)
    base = os.path.basename(out_spv)
    tmp_in = os.path.join(work_dir, base + ".in.spvasm")
    tmp_out = os.path.join(work_dir, base + ".out.spvasm")
    subprocess.run([dis_bin, in_spv, "-o", tmp_in], check=True)
    with open(tmp_in, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    has_int_type = any(re.match(r"\s*%int\s*=\s*OpTypeInt 32 1", l) for l in lines)
    assert any(re.match(r"\s*%uint\s*=\s*OpTypeInt 32 0", l) for l in lines), (
        f"No %uint in {in_spv}"
    )
    has_sudot = replace_sudot and any("OpSUDot" in l for l in lines)

    new_lines: list[str] = []
    const_inserted = False
    func_type_inserted = False
    pack_s = pack_u = unpack_s = skipped_stores = sudot_n = 0
    fix_idx = 0
    i = 0

    while i < len(lines):
        l = lines[i]
        # Strip Int8 capability/types
        if re.match(r"\s*OpCapability Int8\b", l):
            i += 1
            continue
        if re.match(r'\s*OpSourceExtension "GL_EXT_shader_8bit_storage"', l):
            i += 1
            continue
        if re.match(r"\s*%(u?char|v4u?char)\s*=\s*OpType(Int 8|Vector %u?char 4)", l):
            i += 1
            continue

        # Strip integer dot product capability/extension if replacing OpSUDot
        if has_sudot:
            if re.match(r"\s*OpCapability DotProduct(Input4x8BitPacked)?\b", l):
                i += 1
                continue
            if re.match(r'\s*OpExtension "SPV_KHR_integer_dot_product"', l):
                i += 1
                continue

        # Inject 32-bit helper constants right after first %uint OpConstant
        if not const_inserted and re.match(r"\s*%uint_\d+\s*=\s*OpConstant %uint ", l):
            new_lines.append(l)
            new_lines.append("   %_fix_u255 = OpConstant %uint 255")
            new_lines.append("     %_fix_u0 = OpConstant %uint 0")
            new_lines.append("     %_fix_u8 = OpConstant %uint 8")
            new_lines.append("    %_fix_u16 = OpConstant %uint 16")
            new_lines.append("    %_fix_u24 = OpConstant %uint 24")
            if has_sudot:
                new_lines.append("   %_fix_ft_sd = OpTypeFunction %uint %uint %uint")
                func_type_inserted = True
            const_inserted = True
            i += 1
            continue

        # Pattern A: OpSConvert %v4char -> OpBitcast %v4uchar -> OpBitcast %uint
        mA1 = re.match(r"\s*(%\S+)\s*=\s*OpSConvert %v4char (%\S+)", l)
        if mA1 and i + 2 < len(lines):
            mA2 = re.match(
                r"\s*(%\S+)\s*=\s*OpBitcast %v4uchar " + re.escape(mA1.group(1)) + r"\b",
                lines[i + 1],
            )
            if mA2:
                mA3 = re.match(
                    r"\s*(%\S+)\s*=\s*OpBitcast %uint " + re.escape(mA2.group(1)) + r"\b",
                    lines[i + 2],
                )
                if mA3:
                    src, dst = mA1.group(2), mA3.group(1)
                    k = fix_idx
                    fix_idx += 1
                    new_lines.extend([
                        f"  %_fx{k}_vu = OpBitcast %v4uint {src}",
                        f"  %_fx{k}_e0 = OpCompositeExtract %uint %_fx{k}_vu 0",
                        f"  %_fx{k}_e1 = OpCompositeExtract %uint %_fx{k}_vu 1",
                        f"  %_fx{k}_e2 = OpCompositeExtract %uint %_fx{k}_vu 2",
                        f"  %_fx{k}_e3 = OpCompositeExtract %uint %_fx{k}_vu 3",
                        f"  %_fx{k}_m0 = OpBitwiseAnd %uint %_fx{k}_e0 %_fix_u255",
                        f"  %_fx{k}_m1 = OpBitwiseAnd %uint %_fx{k}_e1 %_fix_u255",
                        f"  %_fx{k}_m2 = OpBitwiseAnd %uint %_fx{k}_e2 %_fix_u255",
                        f"  %_fx{k}_m3 = OpBitwiseAnd %uint %_fx{k}_e3 %_fix_u255",
                        f"  %_fx{k}_s1 = OpShiftLeftLogical %uint %_fx{k}_m1 %_fix_u8",
                        f"  %_fx{k}_s2 = OpShiftLeftLogical %uint %_fx{k}_m2 %_fix_u16",
                        f"  %_fx{k}_s3 = OpShiftLeftLogical %uint %_fx{k}_m3 %_fix_u24",
                        f"  %_fx{k}_o1 = OpBitwiseOr %uint %_fx{k}_m0 %_fx{k}_s1",
                        f"  %_fx{k}_o2 = OpBitwiseOr %uint %_fx{k}_o1 %_fx{k}_s2",
                        f"         {dst} = OpBitwiseOr %uint %_fx{k}_o2 %_fx{k}_s3",
                    ])
                    pack_s += 1
                    i += 3
                    if skip_inter_store and i + 1 < len(lines):
                        mAc = re.match(
                            r"\s*(%\S+)\s*=\s*OpAccessChain %_ptr_StorageBuffer_uint %_34 ",
                            lines[i],
                        )
                        mSt = re.match(
                            r"\s*OpStore (%\S+) " + re.escape(dst) + r"\s*$",
                            lines[i + 1],
                        )
                        if mAc and mSt and mAc.group(1) == mSt.group(1):
                            skipped_stores += 1
                            i += 2
                    continue

        # Pattern B: OpUConvert %v4uchar -> OpBitcast %uint
        mB1 = re.match(r"\s*(%\S+)\s*=\s*OpUConvert %v4uchar (%\S+)", l)
        if mB1 and i + 1 < len(lines):
            mB2 = re.match(
                r"\s*(%\S+)\s*=\s*OpBitcast %uint " + re.escape(mB1.group(1)) + r"\b",
                lines[i + 1],
            )
            if mB2:
                src, dst = mB1.group(2), mB2.group(1)
                k = fix_idx
                fix_idx += 1
                new_lines.extend([
                    f"  %_fx{k}_vu = OpBitcast %v4uint {src}",
                    f"  %_fx{k}_e0 = OpCompositeExtract %uint %_fx{k}_vu 0",
                    f"  %_fx{k}_e1 = OpCompositeExtract %uint %_fx{k}_vu 1",
                    f"  %_fx{k}_e2 = OpCompositeExtract %uint %_fx{k}_vu 2",
                    f"  %_fx{k}_e3 = OpCompositeExtract %uint %_fx{k}_vu 3",
                    f"  %_fx{k}_m0 = OpBitwiseAnd %uint %_fx{k}_e0 %_fix_u255",
                    f"  %_fx{k}_m1 = OpBitwiseAnd %uint %_fx{k}_e1 %_fix_u255",
                    f"  %_fx{k}_m2 = OpBitwiseAnd %uint %_fx{k}_e2 %_fix_u255",
                    f"  %_fx{k}_m3 = OpBitwiseAnd %uint %_fx{k}_e3 %_fix_u255",
                    f"  %_fx{k}_s1 = OpShiftLeftLogical %uint %_fx{k}_m1 %_fix_u8",
                    f"  %_fx{k}_s2 = OpShiftLeftLogical %uint %_fx{k}_m2 %_fix_u16",
                    f"  %_fx{k}_s3 = OpShiftLeftLogical %uint %_fx{k}_m3 %_fix_u24",
                    f"  %_fx{k}_o1 = OpBitwiseOr %uint %_fx{k}_m0 %_fx{k}_s1",
                    f"  %_fx{k}_o2 = OpBitwiseOr %uint %_fx{k}_o1 %_fx{k}_s2",
                    f"         {dst} = OpBitwiseOr %uint %_fx{k}_o2 %_fx{k}_s3",
                ])
                pack_u += 1
                i += 2
                continue

        # Pattern C: OpBitcast %v4uchar -> OpBitcast %v4char -> OpSConvert %v4int
        mC1 = re.match(r"\s*(%\S+)\s*=\s*OpBitcast %v4uchar (%\S+)", l)
        if mC1 and i + 2 < len(lines):
            mC2 = re.match(
                r"\s*(%\S+)\s*=\s*OpBitcast %v4char " + re.escape(mC1.group(1)) + r"\b",
                lines[i + 1],
            )
            if mC2:
                mC3 = re.match(
                    r"\s*(%\S+)\s*=\s*OpSConvert %v4int " + re.escape(mC2.group(1)) + r"\b",
                    lines[i + 2],
                )
                if mC3:
                    assert has_int_type, f"Need %int for unpack in {in_spv}"
                    src, dst = mC1.group(2), mC3.group(1)
                    k = fix_idx
                    fix_idx += 1
                    new_lines.extend([
                        f"  %_fx{k}_si = OpBitcast %int {src}",
                        f"  %_fx{k}_b0 = OpBitFieldSExtract %int %_fx{k}_si %_fix_u0 %_fix_u8",
                        f"  %_fx{k}_b1 = OpBitFieldSExtract %int %_fx{k}_si %_fix_u8 %_fix_u8",
                        f"  %_fx{k}_b2 = OpBitFieldSExtract %int %_fx{k}_si %_fix_u16 %_fix_u8",
                        f"  %_fx{k}_b3 = OpBitFieldSExtract %int %_fx{k}_si %_fix_u24 %_fix_u8",
                        f"         {dst} = OpCompositeConstruct %v4int %_fx{k}_b0 %_fx{k}_b1 %_fx{k}_b2 %_fx{k}_b3",
                    ])
                    unpack_s += 1
                    i += 3
                    continue

        # Pattern D: OpSUDot %uint %a %b PackedVectorFormat4x8Bit
        if has_sudot:
            mD = re.match(
                r"\s*(%\S+)\s*=\s*OpSUDot %uint (%\S+) (%\S+) PackedVectorFormat4x8Bit\s*$",
                l,
            )
            if mD:
                dst, a, b = mD.group(1), mD.group(2), mD.group(3)
                new_lines.append(f"         {dst} = OpFunctionCall %uint %_fix_sudot {a} {b}")
                sudot_n += 1
                i += 1
                continue

        new_lines.append(l)
        i += 1

    if has_sudot:
        assert func_type_inserted, f"Failed to insert %_fix_ft_sd in {in_spv}"
        new_lines.extend([
            " %_fix_sudot = OpFunction %uint None %_fix_ft_sd",
            "   %_sd_a = OpFunctionParameter %uint",
            "   %_sd_b = OpFunctionParameter %uint",
            " %_sd_lbl = OpLabel",
            "  %_sd_a0 = OpBitFieldSExtract %uint %_sd_a %_fix_u0 %_fix_u8",
            "  %_sd_a1 = OpBitFieldSExtract %uint %_sd_a %_fix_u8 %_fix_u8",
            "  %_sd_a2 = OpBitFieldSExtract %uint %_sd_a %_fix_u16 %_fix_u8",
            "  %_sd_a3 = OpBitFieldSExtract %uint %_sd_a %_fix_u24 %_fix_u8",
            "  %_sd_b0 = OpBitFieldUExtract %uint %_sd_b %_fix_u0 %_fix_u8",
            "  %_sd_b1 = OpBitFieldUExtract %uint %_sd_b %_fix_u8 %_fix_u8",
            "  %_sd_b2 = OpBitFieldUExtract %uint %_sd_b %_fix_u16 %_fix_u8",
            "  %_sd_b3 = OpBitFieldUExtract %uint %_sd_b %_fix_u24 %_fix_u8",
            "  %_sd_p0 = OpIMul %uint %_sd_a0 %_sd_b0",
            "  %_sd_p1 = OpIMul %uint %_sd_a1 %_sd_b1",
            "  %_sd_p2 = OpIMul %uint %_sd_a2 %_sd_b2",
            "  %_sd_p3 = OpIMul %uint %_sd_a3 %_sd_b3",
            "  %_sd_s0 = OpIAdd %uint %_sd_p0 %_sd_p1",
            "  %_sd_s1 = OpIAdd %uint %_sd_p2 %_sd_p3",
            "  %_sd_r  = OpIAdd %uint %_sd_s0 %_sd_s1",
            "            OpReturnValue %_sd_r",
            "            OpFunctionEnd",
        ])

    out_txt = "\n".join(new_lines) + "\n"
    for bad in ("%char", "%uchar", "%v4char", "%v4uchar", "OpCapability Int8"):
        assert bad not in out_txt, f"Leftover {bad} in {in_spv}"
    if has_sudot:
        assert "OpSUDot" not in out_txt, f"Leftover OpSUDot in {in_spv}"

    with open(tmp_out, "w", encoding="utf-8", newline="\n") as f:
        f.write(out_txt)
    os.makedirs(os.path.dirname(os.path.abspath(out_spv)), exist_ok=True)
    subprocess.run([asm_bin, "--target-env", ver, tmp_out, "-o", out_spv], check=True)
    subprocess.run([val_bin, "--target-env", ver, out_spv], check=True)
    with open(out_spv, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    print(
        f"OK {out_spv} ({ver}): pack_s={pack_s:2d} pack_u={pack_u:2d} "
        f"unpack_s={unpack_s} skip={skipped_stores} sudot={sudot_n:4d} "
        f"size={os.path.getsize(out_spv):6d}B sha256={sha}"
    )
    return sha


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    default_vela = repo_root / "provider" / "vela_assets" / "fsr411" / "general" / "1080"

    ap = argparse.ArgumentParser(
        description="Lower Vela FSR 4.1.1 1080p pre/post SPIR-V shaders for Adreno Vulkan compatibility."
    )
    ap.add_argument(
        "--vela-dir",
        default=str(default_vela),
        help="Path to Vela's fsr411/general/1080 directory (default: %(default)s)",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Destination 1080/ directory (writes performance/ and ultraperf/ subdirectories)",
    )
    ap.add_argument(
        "--spirv-tools-dir",
        default=None,
        help="Optional directory containing spirv-dis, spirv-as, spirv-val",
    )
    ap.add_argument(
        "--work-dir",
        default=None,
        help="Optional directory for intermediate .spvasm files (default: temp dir)",
    )
    args = ap.parse_args()

    dis_bin = find_spirv_tool("spirv-dis", args.spirv_tools_dir)
    asm_bin = find_spirv_tool("spirv-as", args.spirv_tools_dir)
    val_bin = find_spirv_tool("spirv-val", args.spirv_tools_dir)

    tmp_ctx = None
    work_dir = args.work_dir
    if not work_dir:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="spv-lower-")
        work_dir = tmp_ctx.name

    try:
        for preset in ("performance", "ultraperf"):
            src_dir = os.path.join(args.vela_dir, preset)
            dst_dir = os.path.join(args.out_dir, preset)
            os.makedirs(dst_dir, exist_ok=True)
            for name in ("pass-00.spv", "initializers.bin"):
                shutil.copy2(os.path.join(src_dir, name), os.path.join(dst_dir, name))
            patch_spv(
                os.path.join(src_dir, "pass-01.spv"),
                os.path.join(dst_dir, "pass-01-npu.spv"),
                work_dir,
                dis_bin,
                asm_bin,
                val_bin,
                skip_inter_store=True,
            )
            patch_spv(
                os.path.join(src_dir, "pass-28.spv"),
                os.path.join(dst_dir, "pass-28.spv"),
                work_dir,
                dis_bin,
                asm_bin,
                val_bin,
                replace_sudot=True,
            )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
