"""Compile the two admitted slot-writer keys before the first request."""

from fcntl import LOCK_EX, flock
from hashlib import sha256
from pathlib import Path

import torch

from vllm.logger import logger
from vllm.triton_utils import triton
from vllm_ascend.attention.xmd_swa_slot_core import encode_slots


def compile_slots(worker, blocks):
    if (not worker.use_v2_model_runner
            or triton.runtime.driver.active.get_current_target().arch != "Ascend910B1"):
        raise RuntimeError("SWA direct warmup requires the fixed R3 MRV2 910B1 runtime")
    if type(encode_slots) is not triton.runtime.jit.JITFunction or encode_slots.pre_run_hooks:
        raise RuntimeError("SWA direct warmup requires the original Triton binder")

    device = triton.runtime.driver.active.get_current_device()
    slot = torch.empty((96,), dtype=torch.int32, device="npu")
    out = torch.empty((96, 2), dtype=torch.int32, device=slot.device)
    if (slot.data_ptr() | out.data_ptr()) & 31:
        raise RuntimeError("SWA warmup does not match the production pointer alignment")
    cache_dir = Path(triton.knobs.cache.dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    kernel_cache, key_cache, _, _, binder = encode_slots.device_caches[device]
    with (cache_dir / ".xmd-swa-slot-warmup.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        for rows, block in sorted(blocks.items()):
            args = dict(slots=slot[:rows], output=out[:rows], rows=rows,
                        log_size=block.bit_length() - 1, tile=64, multibuffer=False)
            options = {"debug": encode_slots.debug or triton.knobs.runtime.debug,
                       "instrumentation_mode": triton.knobs.compilation.instrumentation_mode}
            _, specialization, bound_options = binder(**args, **options)
            key = triton.runtime.jit.compute_cache_key(key_cache, specialization, bound_options)
            compiled = encode_slots.warmup(grid=(3,), **args)
            if compiled is None or kernel_cache.get(key) is not compiled:
                raise RuntimeError("SWA warmup failed to bind the production key")
            binary = Path(compiled.metadata_group["encode_slots.npubin"])
            blob = binary.read_bytes()
            if not blob:
                raise RuntimeError("SWA warmup produced an empty device binary")
            logger.info("XMD_HOT32_SWA_SLOT_WARMUP rank=%d rows=%d block=%d key=%s sha256=%s",
                        worker.rank, rows, block, binary.parent.name, sha256(blob).hexdigest())
