"""Compile existing DFlash Prefill JIT keys from initialized DSpark buffers."""

from base64 import b32encode
from dataclasses import dataclass, field
from fcntl import LOCK_EX, flock
import os
from pathlib import Path
import re

import torch
from vllm.logger import logger
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.v2.spec_decode import prepare_dflash_inputs as stock
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


TILES = (64, 128, 256)
EXPECTED = {
    64: "MSB54DBO42GIKPJXWF7FZDMAYU7WX7V2KBMERVOMJT4UJXQTKWJA",
    128: "OQQQNOOPLAQYCEKG7BPNTHPI4ZKLZUC4IX26BC5CTMTXN667U4EA",
}
STEM = "_prepare_dflash_inputs_kernel"
POINTER_DTYPES = (torch.int32, torch.int64, torch.int32, torch.int32, torch.int32, torch.int64,
                  torch.int32, torch.int64, torch.int64, torch.int64, torch.float32, torch.int64,
                  torch.int64, torch.int32, torch.int64, torch.int64, torch.int32, torch.int32,
                  torch.int32, torch.float32, torch.int64, torch.int32)


@dataclass(frozen=True)
class Key:
    jit_key: str
    tile: int
    inputs: tuple = field(compare=False, hash=False, repr=False)


def key_directory(raw_hash):
    return b32encode(bytes.fromhex(raw_hash)).decode("ascii").rstrip("=")


class PrefillKeys(AscendTritonJitKernel[Key]):
    kernel = stock._prepare_dflash_inputs_kernel

    def __init__(self, rank, cache):
        super().__init__()
        self.rank = rank
        self.cache = cache

    @property
    def supports_parallel_compile(self):
        # Exclude an asynchronous compilation handle while reading returned artifacts.
        return False

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        return dict(compile_key.inputs)

    def compile(self, compile_key):
        # Serialize the new startup-only compiles across workers sharing this cache.
        self.cache.mkdir(parents=True, exist_ok=True)
        with (self.cache / ".xmd-dflash-prefill-warmup.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            before = {p.parent.name: p.stat().st_mtime_ns
                      for p in self.cache.glob(f"*/{STEM}.npubin")}
            compiled = self.kernel.warmup(grid=(1, 1), **self.warmup_inputs(compile_key))
            if hasattr(compiled, "result"):
                raise RuntimeError("DFlash artifact verification requires the synchronous registry path")
            device = triton.runtime.driver.active.get_current_device()
            kernel_cache = self.kernel.device_caches[device][0]
            if compiled is None or kernel_cache.get(compile_key.jit_key) is not compiled:
                raise RuntimeError("prefill warmup did not populate the expected Triton binder key")

            binary = Path(compiled.metadata_group[f"{STEM}.npubin"])
            source = Path(compiled.metadata_group[f"{STEM}.source"]).read_text()
            group = binary.parent.name
            lane = re.search(r"%ctx_lane = tt.make_range \{end = (\d+) : i32", source)
            expected = EXPECTED.get(compile_key.tile, group)
            if (group != key_directory(compiled.hash) or group != expected or binary.stat().st_size <= 0
                    or lane is None or int(lane[1]) != compile_key.tile):
                raise RuntimeError(f"wrong DFlash warmup artifact for tile {compile_key.tile}: {group}")
            unchanged_binary = before.get(group) == binary.stat().st_mtime_ns
        logger.info("XMD_DFLASH_PREFILL_WARMUP rank=%d tile=%d key=%s binary_already_present=%s",
                    self.rank, compile_key.tile, group, unchanged_binary)


def launch_inputs(worker, gid, group_index):
    runner = worker.model_runner
    spec = runner.speculator
    output = spec.input_buffers
    target = spec.target_input_buffers
    tables = spec.block_tables
    table = tables.input_block_tables[gid]
    sampling = runner.sampler.sampling_states
    # Prepare-inputs sampler outputs are transient int32. The two target int32
    # vectors are real allocated alignment proxies and are never read/written
    # because this code compiles only. The indexed mapping is a similar proxy.
    pointers = (output.input_ids, output.positions, output.query_start_loc, output.seq_lens,
                tables.slot_mappings[gid], spec.context_positions, spec._context_slot_mappings[group_index],
                spec.sample_indices, spec.sample_pos, spec.sample_idx_mapping, spec.temperature, spec.seeds,
                target.positions, target.query_start_loc, spec.idx_mapping, runner.req_states.last_sampled_tokens,
                runner.req_states.next_prefill_tokens, target.seq_lens, target.dcp_local_seq_lens,
                sampling.temperature.gpu, sampling.seeds.gpu, table)
    if (tuple(t.dtype for t in pointers) != POINTER_DTYPES
            or any(not t.data_ptr() or t.data_ptr() % 16 for t in pointers)
            or table.ndim != 2 or not all(table.shape)
            or table.stride(1) != 1 or table.stride(0) < table.shape[1]):
        raise ValueError("initialized DSpark pointers differ from the observed R3 signature")
    kernel_size = tables.kernel_block_sizes[gid]
    physical_size = worker.vllm_config.cache_config.block_size
    if kernel_size <= 0 or physical_size % kernel_size:
        raise ValueError("invalid physical/kernel draft KV geometry")
    scalars = (table.stride(0), spec.parallel_drafting_token_id, kernel_size, spec.num_query_per_req,
               spec.num_speculative_steps, spec.max_num_reqs, spec.max_num_tokens, spec.max_model_len, tables.cp_rank)
    constants = {
        "KV_CACHE_BLOCK_SIZE": physical_size, "SAMPLE_FROM_ANCHOR": spec.sample_from_anchor,
        "PAD_SLOT_ID": stock.PAD_SLOT_ID, "CP_SIZE": spec.dcp_size, "CP_INTERLEAVE": tables.cp_interleave,
        "QUERY_BLOCK_SIZE": stock._QUERY_BLOCK_SIZE, "SAMPLE_BLOCK_SIZE": stock._SAMPLE_BLOCK_SIZE,
        "REQUEST_PADDING_BLOCK_SIZE": stock._REQUEST_PADDING_BLOCK_SIZE,
        "SAMPLE_PADDING_BLOCK_SIZE": stock._SAMPLE_PADDING_BLOCK_SIZE,
        "QUERY_PADDING_BLOCK_SIZE": stock._QUERY_PADDING_BLOCK_SIZE,
    }
    return pointers, scalars, constants


def register(worker, registry):
    cfg = worker.vllm_config
    parallel = cfg.parallel_config
    spec = worker.model_runner.speculator
    if (os.getenv("DSV4_PROFILE") != "hot32" or os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1") != "0"
            or not worker.use_v2_model_runner or cfg.model_config.architecture != "DeepseekV4ForCausalLM"
            or not isinstance(spec, AscendDSparkSpeculator) or not cfg.cache_config.enable_prefix_caching
            or cfg.kv_transfer_config is not None or spec.enable_adaptive_verification
            or (parallel.data_parallel_size, parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
                parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size) != (1, 8, 1, 1, 1)
            or (spec.sample_from_anchor, spec.num_query_per_req, spec.num_speculative_steps) != (True, 7, 7)
            or spec.vllm_config.speculative_config.method != "dspark"
            or triton.runtime.driver.active.get_current_target().arch != "Ascend910B1"):
        raise ValueError("explicit DFlash warmup is limited to the fixed hot32 R3 DSpark path")
    kernel = stock._prepare_dflash_inputs_kernel
    jit = triton.runtime.jit
    if type(kernel) is not jit.JITFunction or kernel.pre_run_hooks:
        raise ValueError("DFlash expected a plain Triton JIT function with no pre-run hooks")
    device = triton.runtime.driver.active.get_current_device()
    _, key_cache, _, _, binder = kernel.device_caches[device]
    options = {"debug": kernel.debug or triton.knobs.runtime.debug,
               "instrumentation_mode": triton.knobs.compilation.instrumentation_mode}
    keys = set()
    for index, gid in enumerate(spec.draft_kv_cache_group_ids):
        real, scalars, constants = launch_inputs(worker, gid, index)
        pointers = tuple(TritonWarmupTensor(t.dtype, aligned=True, shape=tuple(t.shape), strides=tuple(t.stride()))
                         for t in real)
        for tile in TILES:
            warm = {**dict(zip(kernel.arg_names, pointers + scalars)), **constants, "BLOCK_SIZE": tile}
            native = {**dict(zip(kernel.arg_names, real + scalars)), **constants, "BLOCK_SIZE": tile}
            if warm.keys() != set(kernel.arg_names):
                raise ValueError("DFlash input ABI changed")
            _, warm_spec, warm_options = binder(**warm, **options)
            _, native_spec, native_options = binder(**native, **options)
            warm_key = jit.compute_cache_key(key_cache, warm_spec, warm_options)
            if warm_key != jit.compute_cache_key(key_cache, native_spec, native_options):
                raise ValueError("compile-only pointer placeholders changed the Triton specialization")
            keys.add(Key(warm_key, tile, tuple(warm.items())))
    if len(keys) != len(TILES):
        raise ValueError("real DSpark KV groups do not share the three frozen Prefill keys")
    with registry.activate():
        PrefillKeys(worker.rank, Path(triton.knobs.cache.dir)).register_warmup(tuple(sorted(keys, key=lambda k: k.tile)))
    return len(keys)
