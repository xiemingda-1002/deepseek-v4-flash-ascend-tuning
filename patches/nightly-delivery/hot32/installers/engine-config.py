"""Inspect the actual DFlash R3 serve CLI without creating an engine."""

import os

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.cli.main import main
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.usage.usage_lib import UsageContext


def check(args):
    args.model = args.model_tag
    create = AsyncEngineArgs.from_cli_args(args).create_engine_config
    config = create(usage_context=UsageContext.OPENAI_API_SERVER)
    parallel = config.parallel_config
    spec = config.speculative_config
    arm = os.environ["XMD_HOT32_SWA_ARM"]
    if not (arm in ("baseline", "candidate")
            and config.model_config.architecture == "DeepseekV4ForCausalLM"
            and (parallel.data_parallel_size, parallel.tensor_parallel_size, parallel.pipeline_parallel_size)
            == (1, 8, 1) and not parallel.use_sequence_parallel_moe
            and (spec.method, spec.num_speculative_tokens) == ("dspark", 7)
            and config.cache_config.enable_prefix_caching and config.cache_config.num_gpu_blocks_override == 37428
            and config.scheduler_config.max_num_batched_tokens == 16384
            and config.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
            and (config.profiler_config is None or config.profiler_config.profiler is None)
            and os.environ["VLLM_ASCEND_ENABLE_FLASHCOMM1"] == "0"
            and os.environ["XMD_DSV4_MTP_STASH_ALIAS"] == "1"
            and os.environ["XMD_DFLASH_PREFILL_WARMUP"] == "1"
            and "XMD_DSV4_HOT32_DIRECT_OPROJ" not in os.environ
            and "XMD_HOT32_C75_ADD" not in os.environ):
        raise ValueError("fixed SWA DFlash R3 service configuration differs")
    if arm == "candidate":
        from vllm_ascend.attention.xmd_swa_slot_direct import encode_swa_direct
        from vllm_ascend.model_executor.warmup.xmd_hot32_swa_slot_keys import compile_slots

        if not callable(encode_swa_direct) or not callable(compile_slots):
            raise ValueError("SWA kernel or warmup API could not be imported")
    print("HOT32_SWA_FORMAL_ENGINE_PASS")


ServeSubcommand.cmd = staticmethod(check)
main()
