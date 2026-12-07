"""Initialize one group and scratch per TP rank before native KV profiling."""

from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from vllm.distributed import get_tp_group

from . import hot64_c4_grouped_recovery as warm
from . import hot64_g4_all_layers as runtime
from .hot64_g4_all_layer_weights import prepare_weights
from .hot64_g4_all_layer_release import validate_release


@torch.inference_mode()
def install_weights(runner, dummy):
    mode = runtime.MODE
    if mode == "off":
        return
    if dummy or getattr(runner, "_xmd_g4_target_layers", None) is not None:
        raise ValueError("G4 all-layer startup requires one real load")
    if (os.getenv("HCCL_BUFFSIZE") != "1024" or os.getenv("XMD_HOT64_G4_SUBGROUP_BUFFER") != "96"
            or os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1") != "0"):
        raise ValueError("G4 requires world 1024, subgroup 96 and FC1 off")
    if mode == "shadow" and not Path(os.environ["XMD_HOT64_G4_ALL_LAYER_RECEIPTS"]).is_dir():
        raise ValueError("G4 shadow requires an isolated receipt directory")
    if mode == "active":
        runner._xmd_g4_min_verified_pages = validate_release()
    cfg = runner.vllm_config
    parallel, spec = cfg.parallel_config, cfg.speculative_config
    ranks = (parallel.tensor_parallel_size, parallel.data_parallel_size, parallel.pipeline_parallel_size,
             parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size)
    if (ranks != (8, 1, 1, 1, 1) or parallel.use_sequence_parallel_moe
            or getattr(parallel, "enable_dbo", False) or cfg.lora_config is not None
            or cfg.kv_transfer_config is not None or not cfg.cache_config.enable_prefix_caching
            or cfg.model_config.hf_text_config.model_type != "deepseek_v4"
            or spec is None or (spec.method, spec.num_speculative_tokens) != ("dspark", 7)
            or getattr(spec, "enable_adaptive_verification", False)):
        raise ValueError("G4 only supports fixed DeepSeek V4 DP1/TP8 DSpark7 without split topology")

    from vllm_ascend.models.deepseek_v4.model import DeepseekV4Attention

    tp = get_tp_group()
    if dist.get_world_size() != 8 or list(tp.ranks) != list(range(8)):
        raise ValueError("G4 requires the ordered eight-rank target group")
    rank, first = tp.rank_in_group, tp.rank_in_group // 4 * 4
    before = int(torch.npu.memory_allocated(runner.device))
    # Every rank takes the same subgroup creation paths before rank-local I/O.
    comm = None
    for begin in (0, 4):
        subgroup = dist.new_group(list(range(begin, begin + 4)), backend="hccl", timeout=timedelta(seconds=120), **warm.subgroup_options(torch_npu))
        if begin == first:
            comm = subgroup
    error = None
    try:
        layer_map = {}
        for module in runner.model.modules():
            if not isinstance(module, DeepseekV4Attention):
                continue
            prefix = module.dsa_attn.prefix
            if ".mtp." in prefix or "draft" in prefix:
                continue
            if module.compress_ratio != 4:
                continue
            if module.layer_idx in layer_map or f".layers.{module.layer_idx}.self_attn" not in prefix:
                raise ValueError("duplicate or non-target C4 model layer")
            layer_map[module.layer_idx] = module
        if tuple(sorted(layer_map)) != runtime.LAYERS:
            raise ValueError("loaded C4 target layer set differs")
        checkpoint = Path(cfg.model_config.model)
        index = json.loads((checkpoint / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
        disk = json.loads((checkpoint / "config.json").read_text())
        if any(disk["compress_ratios"][number] != 4 for number in runtime.LAYERS):
            raise ValueError("checkpoint compressor layout differs")
        for number in runtime.LAYERS:
            layer = layer_map[number]
            impl = layer.dsa_attn.dsa_attn.impl
            if (layer.indexer is None or layer.compressor is None or impl.indexer is not layer.indexer
                    or layer.indexer.skip_topk or layer.indexer.use_index_cache
                    or getattr(impl, "xmd_c4_shadow_weights", None) is not None):
                raise ValueError(f"layer {number} requires the original uncached indexer and compressor")
            impl.xmd_c4_shadow_weights = prepare_weights(layer, checkpoint, index, number, rank, first, comm)
        example = layer_map[2].dsa_attn.dsa_attn.impl
        scratch = warm.allocate(example.xmd_c4_shadow_weights, rank)
        for number in runtime.LAYERS:
            layer_map[number].dsa_attn.dsa_attn.impl.xmd_hot32_g4_recovery_scratch = scratch
    except (AttributeError, KeyError, OSError, TypeError, RuntimeError, ValueError) as exc:
        error = repr(exc)

    def agree(ok):
        return runtime.vote(tp, ok, 8355, b"g4-all-layer-startup-v1")

    if not agree(error is None):
        raise RuntimeError(f"G4 all-layer weight/scratch preprofile failed on this cohort: {error}")
    first_trial = warm.canary(scratch, rank, first, 0, agree)
    if not agree(first_trial["exact"]):
        raise RuntimeError("G4 all-layer first canary changed subgroup order")
    second_trial = warm.canary(scratch, rank, first, 1, agree)
    if not agree(second_trial["exact"] and second_trial["external_delta"] == 0):
        raise RuntimeError("G4 all-layer second canary did not reuse the communicator")
    after = int(torch.npu.memory_allocated(runner.device))
    added = after - before
    if not agree(2 * warm.PAYLOAD_BYTES + 21 * 128 <= added <= 2 * warm.PAYLOAD_BYTES + 21 * 4096):
        raise RuntimeError("activation additional allocations exceed the two wide buffers and layer sinks")
    runner.model_memory_usage += added
    runner._xmd_g4_target_layers = {number: layer_map[number] for number in runtime.LAYERS}
    print("HOT64_G4_ALL_LAYER_STARTUP " + json.dumps(dict(
        rank=rank, mode=mode, layers=runtime.LAYERS, subgroup=first, stream=scratch.stream_id,
        payload_bytes=warm.PAYLOAD_BYTES, added_torch_bytes=added, subgroup_buffer_mib=96, architecture="native_q_g4_two_a2a_v1",
        first=first_trial, second=second_trial, model_memory_usage=int(runner.model_memory_usage),
    ), sort_keys=True), flush=True)
