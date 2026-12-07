"""Install the identical fail-closed pool cap and command shim in both arms."""
import os
from pathlib import Path

root = Path("/vllm-workspace/vllm-ascend")
allocator = root / "vllm_ascend/patch/platform/patch_kv_cache_utils.py"
old = ("    num_blocks = available_memory // (bytes_per_tuple * num_tuple_slots)\n"
       "    num_blocks = may_override_num_blocks(vllm_config, num_blocks)\n"
       "    if kv_arena_alignment.enabled(vllm_config):")
new = old.replace(
    "    num_blocks = may_override_num_blocks",
    """    if vllm_config.cache_config.num_gpu_blocks_override != 36919 or num_blocks < 36919:
        raise RuntimeError(f"Unsafe public hot64 arena pool: native capacity {num_blocks}, required 36919")
    logger.info("XMD_HOT64_ARENA_BUDGET native_blocks=%d bytes=%d", num_blocks, available_memory)
    num_blocks = may_override_num_blocks""",
)
source = allocator.read_text()
assert source.count(old) == 1
allocator.write_text(source.replace(old, new))
public = Path("/diagnostic/public-serve.sh").read_text()
old = 'argv = [*sys.argv[1:], "--host", "127.0.0.1", "--enable-prompt-tokens-details"]'
new = 'argv = [*sys.argv[1:], "--num-gpu-blocks-override", "36919", "--host", "127.0.0.1", "--enable-prompt-tokens-details"]'
assert public.count(old) == 1
public = public.replace(old, new).replace(
    '    "VLLM_SERVER_DEV_MODE", "VLLM_USE_V2_MODEL_RUNNER",',
    '    "XMD_DSV4_KV_ARENA_256", "VLLM_SERVER_DEV_MODE", "VLLM_USE_V2_MODEL_RUNNER",',
)
launcher = Path("/tmp/xmd-hot64-arena-serve.sh")
launcher.write_text(public)
os.chmod(launcher, 0o700)
