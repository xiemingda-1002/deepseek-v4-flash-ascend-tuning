from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import os
from .hot64_g4_config import PAGES, ROWS

_ACTIVE = ContextVar("hot64_g4_all_layer_wave", default=None)

@dataclass
class Witness:
    tail: str
    grants: dict
    rows: int
    ordered: bool = False
    attached_groups: int = 0
    rejected: str | None = None
    checks: list = field(default_factory=list)
    indexers: list = field(default_factory=list)


def qualify(config, output):
    p = config.parallel_config
    if ((p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
         p.prefill_context_parallel_size, p.decode_context_parallel_size) != (1, 8, 1, 1, 1)
            or p.use_sequence_parallel_moe or getattr(p, "enable_dbo", False)
            or config.lora_config is not None or config.kv_transfer_config is not None
            or not config.cache_config.enable_prefix_caching
            or config.model_config.hf_text_config.model_type != "deepseek_v4"):
        return None
    spec = config.speculative_config
    if spec is None or (spec.method, spec.num_speculative_tokens) != ("dspark", 7):
        return None
    grants = output.num_scheduled_tokens
    drafts = output.scheduled_spec_decode_tokens
    new = output.scheduled_new_reqs
    rows = output.total_num_scheduled_tokens
    if rows not in ROWS or len(new) != 1 or len(grants) != (rows - 8275) // 8 + 1:
        return None
    tail, = new
    if (tail.prompt_len != 65619 or tail.num_computed_tokens != 57344 or grants.get(tail.req_id) != 8275
            or set(drafts) != set(grants) - {tail.req_id}
            or any(grants[r] != 8 or len(tokens) != 7 for r, tokens in drafts.items())
            or rows != 8275 + 8 * len(drafts)):
        return None
    mode = os.getenv("XMD_HOT64_G4_ALL_LAYER_MODE")
    if mode == "shadow" and not tail.req_id.startswith(f"chatcmpl-xmd-hot64-g4-q{rows}-tail-11"):
        return None
    return Witness(tail.req_id, grants, rows)


def mark_batch(batch_desc, batch_req_state):
    w = _ACTIVE.get()
    if w is None:
        return
    reqs = tuple(batch_req_state.req_ids)
    w.ordered = (batch_desc.cg_mode.name == "NONE" and len(reqs) == len(w.grants)
                 and set(reqs) == set(w.grants) and reqs[-1] == w.tail)


"""Keep scheduler witness and the one admitted execution in the runner scope."""

@contextmanager
def wave_scope(runner, output, *, dummy_run, is_profile):
    from . import hot64_g4_all_layers as runtime

    if runtime.MODE == "off" or dummy_run or is_profile:
        yield
        return
    witness = qualify(runner.vllm_config, output)
    token = _ACTIVE.set(witness)
    try:
        if witness is not None:
            witness.target_layers = runner._xmd_g4_target_layers
            if runner.kv_cache_config.num_blocks != PAGES:
                raise RuntimeError("G4 KV capacity differs from the fixed shadow/baseline contract")
        yield
        if witness is not None:
            runtime.finish_wave(witness)
    finally:
        _ACTIVE.reset(token)
