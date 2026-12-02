# Adreno-Safe SPIR-V Lowering for FSR 4.1.1 INT8 NPU Assets

`patch_spv_int8.py` generates the Adreno-compatible `1080/{performance,ultraperf}/` shader bundle (`pass-00.spv`, `pass-01-npu.spv`, `pass-28.spv`, `initializers.bin`) from Vela's `provider/vela_assets/fsr411/general/1080/` assets.

## What it does

1. **Removes `OpCapability Int8`** (`GL_EXT_shader_8bit_storage`, `%char`/`%uchar`/`%v4char`/`%v4uchar`), rewriting 8-bit pack/unpack sequences into pure 32-bit shifts/masks and `OpBitFieldSExtract`. This works around Qualcomm Adreno proprietary driver (QGLC) miscompilation of 8-bit vector conversions while remaining identical on Mesa Turnip.
2. **Drops dead GPU U-Net intermediate writes in `pass-01-npu.spv`**: omits the `%_34` (`DescriptorSet 2, Binding 0`) storage-buffer writes right after each signed 4x8 pack, leaving only the 64-bit BDA writes into the shared NPU input buffer.
3. **Lowers `OpSUDot` in `pass-28.spv`**: replaces `OpSUDot ... PackedVectorFormat4x8Bit` (and strips `OpCapability DotProduct*` / `SPV_KHR_integer_dot_product`) with an exact 32-bit helper function `%_fix_sudot`.

## Usage

Requires `spirv-dis`, `spirv-as`, and `spirv-val` (from the Vulkan SDK or `spirv-tools`, either on `PATH`, under `$VULKAN_SDK`, or passed via `--spirv-tools-dir`).

```sh
python npu/adreno/patch_spv_int8.py --out-dir /path/to/assets/1080
```
