"""Use the original full Q and return restored native-layout SAS."""
from contextlib import contextmanager

import torch
import torch.distributed as dist

from . import hot64_c4_grouped_math as math
from . import hot64_c4_grouped_recovery as warm
from .hot64_g4_activation_transport import forward, reverse


def attend(frame, operator, args, q, qr, scale, cos, sin):
    # The module has already enforced its all-rank one-wave admission.
    from .hot64_g4_all_layers import GROUP, MODE, TAIL, WIDTH, _ACTIVE

    binding = frame.binding
    impl, sinks = binding.impl, binding.weights
    if (operator is not torch.ops._C_ascend.npu_sparse_attn_sharedkv or scale is not None
            or qr.shape != (len(q), 1024) or q.shape[1:] != (8, 512) or q.dtype != torch.bfloat16
            or qr.dtype != torch.bfloat16 or args.get("cu_seqlens_cmp_kv") is not None
            or args.get("ori_sparse_indices") is not None or args.get("return_softmax_lse", False)
            or args["cmp_sparse_indices"] is not (frame.native_indices if MODE == "shadow" else frame)
            or args["ori_block_table"] is not binding.ori_table or args["cmp_block_table"] is not binding.cmp_table
            or args["cu_seqlens_q"] is not binding.offsets or args["seqused_kv"] is not binding.ends
            or args["cu_seqlens_ori_kv"] is not binding.offsets
            or (args["layout_q"], args["layout_kv"], args["ori_win_left"], args["ori_win_right"],
                args["cmp_ratio"], args["ori_mask_mode"], args["cmp_mask_mode"]) != ("TND", "PA_ND", 127, 0, 4, 4, 3)):
        raise RuntimeError("committed activation SAS or native full Q ABI changed")
    short, long = frame.plan[1:]
    if frame.short_indices is None or frame.long_indices is None:
        raise RuntimeError("committed activation transfer ran before both QLI pieces")
    if MODE == "shadow":
        original = operator(q, **args)[0]

    def sparse(part, projected, indices, part_sinks):
        return operator(projected, **dict(
            args, cmp_sparse_indices=indices, cu_seqlens_q=part.offsets, cu_seqlens_ori_kv=part.offsets,
            seqused_kv=part.ends, sinks=part_sinks, ori_block_table=binding.ori_table[part.requests],
            cmp_block_table=binding.cmp_table[part.requests], metadata=part.sas_metadata,
        ))[0]

    scratch_send, scratch_recv = warm.buffers(impl, sinks, GROUP, WIDTH, q.device)

    def exchange(dst, src):
        dist.all_to_all_single(dst.view(-1), src.view(-1), group=sinks.comm)

    count = long.tokens.stop - long.tokens.start
    native_short = short.tokens.stop
    q_long = forward(q[native_short:], scratch_send, scratch_recv, count, exchange)
    if MODE == "shadow":
        stripe = _ACTIVE.get().active_rank % GROUP
        own_heads = slice(stripe * 8, (stripe + 1) * 8)
        local_q_diff = math._bits(q_long[:, own_heads], q[long.tokens])
    short_result = sparse(short, q[short.tokens], frame.short_indices, args["sinks"])
    grouped_sas = sparse(long, q_long, frame.long_indices, sinks.sinks)
    restored = reverse(grouped_sas, scratch_send, scratch_recv, count, exchange)
    full = torch.cat((short_result, restored), dim=0)
    if MODE == "active":
        return full

    # Short rows stay local. The remaining bits are back in native request and
    # head order, so comparing all eight public shadow ranks checks all heads.
    frame.checks = [
        math._bits(frame.short_indices, frame.native_indices[short.tokens]),
        math._bits(frame.long_indices, frame.native_indices[long.tokens]),
        local_q_diff,
        math._bits(short_result, original[short.tokens]),
        math._bits(restored, original[native_short:]),
    ]
    frame.padding = torch.count_nonzero(scratch_recv.flatten(0, 1)[TAIL:].view(torch.int16))
    frame.shadow_raw, frame.shadow_cos, frame.shadow_sin = full, cos, sin
    return original


@contextmanager
def capture_projection(frame):
    from .hot64_g4_all_layers import _LAYER

    token = _LAYER.set(frame)
    try:
        yield
    finally:
        _LAYER.reset(token)


def finish_shadow(frame, inverse, stock_latent):
    """Compare against the real original inverse and latent before native wo_b."""
    from .hot64_g4_all_layers import _ACTIVE

    impl = frame.binding.impl
    if frame.shadow_raw is None or frame.checks is None:
        raise RuntimeError("committed activation shadow did not produce restored SAS")
    short = frame.plan[1]
    actual_inverse = inverse.view(-1, 8, 512)
    other_inverse = frame.shadow_raw
    math._rotate(impl, other_inverse, frame.shadow_cos, frame.shadow_sin, True)
    other_latent = impl._wo_a_bmm(other_inverse.view(-1, 1, 4096)).reshape(-1, 1024)
    counts = torch.stack([
        *frame.checks,
        math._bits(other_inverse[short.tokens], actual_inverse[short.tokens]),
        math._bits(other_inverse[short.tokens.stop:], actual_inverse[short.tokens.stop:]),
        math._bits(other_latent, stock_latent), frame.padding,
    ]).cpu().tolist()
    _ACTIVE.get().active_checks[str(frame.binding.layer)] = counts
    frame.shadow_raw = None
