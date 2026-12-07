"""Fixed R3 G4 runtime. Keep native output in shadow mode."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group

from . import hot64_c4_grouped_math as math
from . import hot64_c4_grouped_recovery as warm
from .hot64_c4_grouped_scope import _ACTIVE


MODE = os.getenv("XMD_HOT64_G4_ALL_LAYER_MODE", "off")
if MODE not in {"off", "shadow", "active"}:
    raise ValueError("invalid G4 all-layer mode")

from .hot64_g4_config import LAYERS, ROWS
GROUP, WIDTH, TAIL, PREFIX, OUT = 4, 2069, 8275, 57344, 1024
_SHADOW_DONE = set()
_LAYER = ContextVar("hot64_g4_all_layer", default=None)


def otp_enabled():
    from vllm_ascend.utils import oproj_tp_enable

    return oproj_tp_enable()


def vote(tp, ready, rows, signature):
    records = math._cohort_status(tp, ready, rows, GROUP, list(sha256(signature).digest()))
    return len(records) == 8 and all(row[0] == 1 and row[1:] == records[0][1:] for row in records)


def view_id(tensor):
    return tensor.data_ptr(), tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device


@dataclass(frozen=True)
class Part:
    tokens: slice
    requests: slice
    offsets: object
    ends: object
    qli_ends: object
    residual: object
    qli_metadata: object
    sas_metadata: object


@dataclass(frozen=True)
class Binding:
    layer: int
    name: str
    impl: object
    weights: object
    qli: object
    ori_table: object
    cmp_table: object
    offsets: object
    ends: object


@dataclass
class Frame:
    binding: Binding
    plan: object
    short_indices: object = None
    long_indices: object = None
    native_indices: object = None
    shadow_raw: object = None
    shadow_cos: object = None
    shadow_sin: object = None
    checks: object = None
    padding: object = None


def bind_layer(number, attention, metadata, rows, offset_id, end_id):
    wrapped = attention.dsa_attn.dsa_attn
    impl, name = wrapped.impl, wrapped.layer_name
    weights = impl.xmd_c4_shadow_weights
    if (number != attention.layer_idx or impl.compress_ratio != 4 or impl.n_local_heads != 8
            or impl.head_dim != 512 or impl.n_local_groups != 1 or impl.window_size != 128
            or impl.turboquant is not None or not impl.multistream_dsv4_dsa_overlap
            or impl.indexer.skip_topk or impl.indexer.use_index_cache
            or impl.wq_b.bias is not None or not impl.wo_b.reduce_results
            or weights.group != GROUP or impl.enable_pcp_o_proj_weight_sharding):
        raise ValueError(f"C4 layer {number} differs from the validated eager ABI")
    layer = impl._get_layer_metadata(name, metadata)
    c4 = layer.attention.req_metadata
    swa = layer.swa.req_metadata
    qli, _ = impl.indexer._get_indexer_cache_metadata(layer.indexer)
    if (layer.attention.num_actual_tokens != rows or layer.attention.num_prefills != 1
            or layer.attention.num_decodes != (rows - TAIL) // 8
            or c4.cu_cmp_seqlen_list is not None or swa.vision_swa_indices is not None
            or swa.dspark_swa_indices is not None or swa.use_sparse_flash_mla_for_draft
            or (swa.ori_win_left is not None and swa.ori_win_left != 127)
            or (swa.ori_win_right is not None and swa.ori_win_right != 0)
            or view_id(c4.query_start_loc) != offset_id or view_id(qli.qli_cu_seqlens_q) != offset_id
            or view_id(c4.seq_lens) != end_id or view_id(qli.seq_lens) != end_id):
        raise ValueError(f"C4 layer {number} changed ordered wave metadata")
    n = (rows - TAIL) // 8 + 1
    if any(len(table.shape) != 2 or table.shape[0] != n or table.dtype != torch.int32
           or table.device != c4.seq_lens.device
           for table in (c4.block_table, swa.block_table, qli.block_table)):
        raise ValueError(f"C4 layer {number} changed the device block table ABI")
    if (getattr(qli, "use_hot32_qli", False) or qli.qli_metadata is None or c4.sas_metadata is None
            or tuple(qli.qli_seqused_k.shape) != (n,) or tuple(qli.qli_cmp_residual_k.shape) != (n,)
            or weights.sinks.shape != (32,) or weights.sinks.dtype != torch.float32):
        raise ValueError(f"C4 layer {number} is missing required native descriptors")
    warm.buffers(impl, weights, GROUP, WIDTH, c4.seq_lens.device)
    return Binding(number, name, impl, weights, qli, swa.block_table, c4.block_table,
                   c4.query_start_loc, c4.seq_lens)


def build_part(tokens, requests, offsets, ends, max_q, max_k, heads):
    ops = torch.ops._C_ascend
    compressed, residual = ends // 4, ends % 4
    qli = ops.npu_quant_lightning_indexer_v2_metadata(
        64, 1, 128, 512, 2, batch_size=ends.numel(), max_seqlen_q=max_q, max_seqlen_k=max_k // 4,
        cu_seqlens_q=offsets, seqused_k=compressed, cmp_residual_k=residual, device=str(ends.device),
        layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=4,
    )
    sas = ops.npu_sparse_attn_sharedkv_metadata(
        num_heads_q=heads, num_heads_kv=1, head_dim=512, cu_seqlens_q=offsets, cu_seqlens_ori_kv=offsets,
        seqused_kv=ends, batch_size=ends.numel(), device=str(ends.device), max_seqlen_q=max_q,
        max_seqlen_kv=max_k, cmp_topk=512, has_ori_kv=True, has_cmp_kv=True, cmp_ratio=4,
        ori_mask_mode=4, cmp_mask_mode=3, ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="PA_ND",
    )
    return Part(tokens, requests, offsets, ends, compressed, residual, qli, sas)


def prepare_wave(model_state, input_batch, cudagraph_mode, for_capture, attn_groups):
    witness = _ACTIVE.get()
    if MODE == "off" or witness is None:
        return
    rank_group = get_tp_group()
    rank = rank_group.rank_in_group
    begin = perf_counter_ns()
    error = None
    bindings = {}
    try:
        if (not witness.ordered or cudagraph_mode.name != "NONE" or for_capture
                or otp_enabled() or model_state.pcp_context is not None
                or model_state.device_metadata is not None
                or getattr(model_state, "decoder_replay", None) is not None
                or input_batch.num_tokens != witness.rows or input_batch.num_tokens_after_padding != witness.rows
                or any(getattr(group.get_metadata_builder(0), "_device_metadata_enabled", False)
                       for groups in attn_groups for group in groups)):
            raise ValueError("G4 only supports the qualified unpadded target eager lane")
        n, decode = input_batch.num_reqs, witness.rows - TAIL
        req_ids = tuple(input_batch.req_ids)
        offsets = input_batch.query_start_loc
        ends = input_batch.seq_lens
        if (witness.rows not in ROWS or n * 8 != decode + 8 or input_batch.num_reqs_after_padding != n
                or len(req_ids) != n or set(req_ids) != set(witness.grants) or req_ids[-1] != witness.tail
                or list(input_batch.query_start_loc_np[:n + 1]) != [*range(0, decode + 1, 8), witness.rows]
                or offsets.dtype != torch.int32 or ends.dtype != torch.int32
                or tuple(offsets.shape) != (n + 1,) or tuple(ends.shape) != (n,) or ends.device != offsets.device):
            raise ValueError("G4 received a different physical or scheduler layout")
        offset_id, end_id = view_id(offsets), view_id(ends)
        checked_qli = set()
        for number, attention in witness.target_layers.items():
            item = bind_layer(number, attention, model_state.attn_metadata, witness.rows, offset_id, end_id)
            bindings[item.name] = item
            qli = item.qli
            compressed_id = view_id(qli.qli_seqused_k), view_id(qli.qli_cmp_residual_k)
            if compressed_id not in checked_qli:
                if not torch.equal(4 * qli.qli_seqused_k + qli.qli_cmp_residual_k, ends):
                    raise ValueError("native SAS and QLI lengths are not identical")
                checked_qli.add(compressed_id)
        if tuple(item.layer for item in bindings.values()) != LAYERS:
            raise ValueError("G4 did not bind all 21 target layers at admission")
        lengths = ends.tolist()  # One exact device-length snapshot for all layers.
        if lengths[-1] != PREFIX + TAIL or min(lengths[:-1]) < 8:
            raise ValueError("G4 lengths disagree with the frozen tail or grants")
        first, stop, width, _, local_offsets, local_lengths = math.stripe_geometry(
            [0, TAIL], [lengths[-1]], GROUP, rank
        )
        if width != WIDTH:
            raise ValueError("G4 stride differs from the resident communication scratch")
        short = build_part(slice(0, decode), slice(0, n - 1), offsets[:-1], ends[:-1], 8, max(lengths[:-1]), 8)
        long = build_part(slice(decode + first, decode + stop), slice(n - 1, n),
                          torch.tensor(local_offsets, dtype=torch.int32, device=ends.device),
                          ends[-1:] - (TAIL - stop), stop - first, local_lengths[0], 32)
        hbm_before = warm.sample(ends.device) if MODE == "shadow" else None
        ready = (req_ids, tuple(witness.grants[key] for key in req_ids), lengths,
                 tuple(item.layer for item in bindings.values()), MODE)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        ready, error = None, repr(exc)
    payload = json.dumps(ready, separators=(",", ":")).encode()
    if not vote(rank_group, ready is not None, witness.rows, payload):
        witness.active_rejected = error or "another rank rejected the wave"
        return
    witness.active_plan = (bindings, short, long)
    witness.active_order = []
    witness.active_checks = {}
    witness.active_signature = sha256(payload).hexdigest()
    witness.active_signature_parts = ready
    witness.active_rank = rank
    witness.active_preparation_ns = perf_counter_ns() - begin
    witness.shadow_hbm_before = hbm_before
    witness.shadow_begin_ns = begin


@contextmanager
def enter_layer(impl, name, rows, padded, cache_prepared):
    witness = _ACTIVE.get()
    plan = getattr(witness, "active_plan", None)
    if plan is None or name not in plan[0]:
        yield None
        return
    binding = plan[0][name]
    if (binding.impl is not impl or rows != witness.rows or padded != rows or cache_prepared
            or len(witness.active_order) >= len(LAYERS)
            or LAYERS[len(witness.active_order)] != binding.layer):
        # Starting one rank's native fallback after the TP vote would hang peers.
        raise RuntimeError("committed G4 layer changed writer or collective scope")
    witness.active_order.append(binding.layer)
    frame = Frame(binding, plan)
    token = _LAYER.set(frame)
    try:
        yield frame
    finally:
        _LAYER.reset(token)


def current_layer():
    return _LAYER.get()


def select_topk(frame, operator, args, metadata):
    if (metadata is not frame.binding.qli or args["layout_q"] != "TND" or args["layout_k"] != "PA_BBND"
            or (args["topk"], args["quant_mode"], args["mask_mode"], args["cmp_ratio"]) != (512, 2, 3, 4)
            or args["query"].shape[1:] != (64, 128) or args["query"].dtype != torch.int8
            or frame.short_indices is not None):
        raise RuntimeError("committed G4 QLI ABI or one-call scope changed")
    if MODE == "shadow":
        frame.native_indices = operator(**args)[0]
    outputs = []
    for part in frame.plan[1:]:
        info = dict(args, cu_seqlens_q=part.offsets, seqused_k=part.qli_ends, cmp_residual_k=part.residual,
                    block_table=metadata.block_table[part.requests], metadata=part.qli_metadata)
        for key in ("query", "weights", "query_dequant_scale"):
            info[key] = args[key][part.tokens]
            if not info[key].is_contiguous():
                raise RuntimeError(f"committed G4 QLI input {key} changed strides")
        outputs.append(operator(**info)[0])
    frame.short_indices, frame.long_indices = outputs
    # IndexCache is forbidden at startup and at wave admission. Only the active
    # SAS hook consumes these split values; stock/writer APIs stay as before.
    return frame.native_indices if MODE == "shadow" else frame


from .hot64_g4_activation_attention import attend, capture_projection, finish_shadow


def finish_wave(witness):
    if getattr(witness, "active_plan", None) is None:
        return
    if tuple(witness.active_order) != LAYERS:
        raise RuntimeError("committed G4 wave did not execute all 21 layers")
    if MODE == "active":
        only_once = getattr(finish_wave, "_recorded", set())
        if witness.rows not in only_once:
            only_once.add(witness.rows)
            finish_wave._recorded = only_once
            path = Path(os.environ["XMD_HOT64_G4_ALL_LAYER_RECEIPTS"]) / f"active-rank{witness.active_rank}.jsonl"
            with path.open("a") as output:
                output.write(json.dumps(dict(rank=witness.active_rank, rows=witness.rows,
                                             wave=witness.active_signature, order=witness.active_order,
                                             preparation_ns=witness.active_preparation_ns)) + "\n")
    if MODE == "shadow":
        if tuple(map(int, witness.active_checks)) != LAYERS:
            raise RuntimeError("G4 shadow missed one or more target layer receipts")
        root = Path(os.environ["XMD_HOT64_G4_ALL_LAYER_RECEIPTS"])
        receipt = dict(rank=witness.active_rank, rows=witness.rows, mode=MODE,
                       wave=witness.active_signature, signature_parts=witness.active_signature_parts,
                       batch=sorted(witness.grants.items()), hits=PREFIX,
                       preparation_ns=witness.active_preparation_ns,
                       order=witness.active_order, changes=witness.active_checks, active_output=False,
                       elapsed_shadow_ns=perf_counter_ns() - witness.shadow_begin_ns,
                       hbm_before=witness.shadow_hbm_before,
                       hbm_after=warm.sample(witness.active_plan[1].ends.device))
        with (root / f"g4-all-layer-rank{witness.active_rank}.jsonl").open("a") as output:
            output.write(json.dumps(receipt, sort_keys=True) + "\n")
        if all(not any(counts) for counts in witness.active_checks.values()):
            _SHADOW_DONE.add(witness.rows)
