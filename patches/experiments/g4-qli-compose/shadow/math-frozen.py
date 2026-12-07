import hashlib
import json
import torch
import torch.distributed as dist
import torch_npu

def stripe_geometry(offsets, ends, group, rank):
    if (group not in (2, 4, 8) or not 0 <= rank < 8
            or len(offsets) != len(ends) + 1 or not ends or offsets[0] != 0
            or any(not 0 < b-a <= end for a, b, end in zip(offsets, offsets[1:], ends))):
        raise ValueError("invalid stripe or causal request metadata")
    width = (offsets[-1] + group - 1) // group
    start = rank % group * width
    stop = min(start + width, offsets[-1])
    if start >= stop:
        raise ValueError("empty subgroup stripe")
    requests, local_offsets, local_ends = [], [0], []
    for request, (left, right, end) in enumerate(zip(offsets, offsets[1:], ends)):
        a, b = max(left, start), min(right, stop)
        if a < b:
            requests.append(request)
            local_offsets.append(local_offsets[-1] + b - a)
            local_ends.append(end - (right - b))
    if local_offsets[-1] != stop - start:
        raise ValueError("incomplete stripe")
    return start, stop, width, requests, local_offsets, local_ends


def _bits(before, after):
    if before.dtype != after.dtype or before.shape != after.shape:
        raise ValueError("shadow output shape or dtype changed")
    if before.dtype == torch.bfloat16:
        before, after = before.contiguous().view(torch.int16), after.contiguous().view(torch.int16)
    return (before != after).sum()


def _rotate(impl, x, cos, sin, inverse):
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    negate = inverse and get_current_hardware_profile().supports(
        HardwareCapability.INPLACE_PARTIAL_ROTARY_MUL_NEGATE_SIN
    )
    torch.ops._C_ascend.inplace_partial_rotary_mul(
        x.unsqueeze(1), cos, -sin if inverse and not negate else sin,
        rotary_mode="interleave", partial_slice=[impl.nope_head_dim, impl.head_dim], negate_sin=negate,
    )


def _local(impl, probe, weights, rank, signature):
    from vllm_ascend.device.device_op import DeviceOperator

    qli, sas = probe["qli"], probe["sas"]
    if probe["calls"] != 1 or probe["indices"] is not sas["cmp_sparse_indices"]:
        raise ValueError("no exact same-dispatch stock QLI/SAS identity")
    if (qli["layout_q"], qli["layout_k"], qli["cmp_ratio"], qli["topk"], qli["quant_mode"],
            sas["layout_kv"], sas["cmp_ratio"], sas["ori_win_left"], sas["ori_win_right"]) != (
                "TND", "PA_BBND", 4, 512, 2, "PA_ND", 4, 127, 0):
        raise ValueError("unsupported C4/QLI ABI")
    if any(sas.get(key) is not None for key in ("ori_sparse_indices", "cu_seqlens_cmp_kv")):
        raise ValueError("unsupported explicit SAS geometry")
    q = probe["q"]
    qr, scale = probe["qr"], probe["scale"]
    if q.shape != (probe["rows"], 8, 512) or qr.shape != (probe["rows"], 1024):
        raise ValueError("stock activation shape does not match active rows")
    if qli["query"].size(0) != probe["rows"] or impl.wq_b.bias is not None:
        raise ValueError("missing full QLI query or unsupported Q projection bias")
    device = q.device
    orig_offsets = sas["cu_seqlens_q"].cpu().tolist()
    orig_ends = sas["seqused_kv"][:len(orig_offsets)-1].cpu().tolist()
    if orig_offsets[-1] != probe["rows"] or qli["cu_seqlens_q"].cpu().tolist() != orig_offsets:
        raise ValueError("QLI and SAS row mappings differ")
    batch = len(orig_ends)
    raw = 4 * qli["seqused_k"][:batch] + qli["cmp_residual_k"][:batch]
    if raw.cpu().tolist() != orig_ends:
        raise ValueError("QLI and SAS request lengths differ")
    geometry = json.dumps((orig_offsets, orig_ends), separators=(",", ":")).encode()
    signature[:] = list(hashlib.sha256(geometry).digest())
    start, stop, width, reqs, offsets, ends = stripe_geometry(orig_offsets, orig_ends, weights.group, rank)
    row = slice(start, stop)
    ids = torch.tensor(reqs, dtype=torch.int64, device=device)
    q_offsets = torch.tensor(offsets, dtype=torch.int32, device=device)
    full = torch.tensor(ends, dtype=torch.int32, device=device)
    compressed = full // 4
    residual = full % 4
    attrs = {key: qli[key] for key in ("layout_q", "layout_k", "mask_mode", "cmp_ratio")}
    ops = torch.ops._C_ascend
    qli_meta = ops.npu_quant_lightning_indexer_v2_metadata(
        qli["query"].size(1), qli["key"].size(-2), qli["query"].size(2),
        qli["topk"], qli["quant_mode"], batch_size=len(reqs),
        max_seqlen_q=max(b-a for a, b in zip(offsets, offsets[1:])),
        max_seqlen_k=max(end // 4 for end in ends), cu_seqlens_q=q_offsets,
        seqused_k=compressed, cmp_residual_k=residual, **attrs,
    )
    info = dict(qli, cu_seqlens_q=q_offsets, seqused_k=compressed, cmp_residual_k=residual,
                block_table=qli["block_table"].index_select(0, ids), metadata=qli_meta)
    for name in ("query", "weights", "query_dequant_scale"):
        info[name] = qli[name][row].contiguous()
    indices, _ = ops.npu_quant_lightning_indexer_v2(**info)

    if scale is None:
        quant, pertoken = impl.cv_wq_b.quantize(qr[row])
    else:
        quant, pertoken = qr[row], scale[row]
    if quant.dtype != torch.int8 or pertoken is None:
        raise ValueError("C4 shadow requires the native INT8 Q projection path")
    projected = torch_npu.npu_quant_matmul(
        quant, weights.q_weight, weights.q_scale, pertoken_scale=pertoken,
        bias=None, output_dtype=q.dtype,
    ).view(stop-start, weights.group * 8, 512)
    projected = DeviceOperator.apply_dsa_q_rms(projected, impl.eps, impl.q_norm_without_weight)
    cos, sin = probe["cos"][row], probe["sin"][row]
    _rotate(impl, projected, cos, sin, False)
    heads = slice((rank % weights.group) * 8, (rank % weights.group + 1) * 8)
    if weights.first_rank != rank // weights.group * weights.group:
        raise ValueError("wrong subgroup weight stripe")
    if not torch.equal(weights.sinks[heads], sas["sinks"]):
        raise ValueError("loaded grouped sink differs from live stock sink")

    settings = {name: sas[name] for name in ("cmp_ratio", "ori_mask_mode", "cmp_mask_mode",
                                             "ori_win_left", "ori_win_right", "layout_q", "layout_kv")}
    meta = ops.npu_sparse_attn_sharedkv_metadata(
        num_heads_q=weights.group * 8, num_heads_kv=1, head_dim=512,
        cu_seqlens_q=q_offsets, cu_seqlens_ori_kv=q_offsets, seqused_kv=full, batch_size=len(reqs),
        device=str(device), max_seqlen_q=max(b-a for a, b in zip(offsets, offsets[1:])),
        max_seqlen_kv=max(ends), cmp_topk=512, has_ori_kv=True, has_cmp_kv=True, **settings,
    )
    local_sas = dict(sas, cmp_sparse_indices=indices, cu_seqlens_q=q_offsets,
                     cu_seqlens_ori_kv=q_offsets, seqused_kv=full, metadata=meta, sinks=weights.sinks,
                     ori_block_table=sas["ori_block_table"].index_select(0, ids),
                     cmp_block_table=sas["cmp_block_table"].index_select(0, ids))
    out = probe["attn_op"](projected, **local_sas)[0]
    sas_bits = _bits(out[:, heads], probe["attn_raw"][row])
    # Apply inverse RoPE only to shadow SAS storage. Stock mutates its own
    # o_proj_input copy on return; the shadow never writes stock Q/KV or latent.
    _rotate(impl, out, cos, sin, True)
    inverse_bits = _bits(out[:, heads], probe["attn_inverse"][row])
    latent = torch_npu.npu_transpose_batchmatmul(
        out.view(stop-start, weights.group, 4096), weights.o_weight, bias=None, scale=None,
        perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2), batch_split_factor=1,
    )
    send = torch.zeros((weights.group, width, 1024), dtype=torch.bfloat16, device=device)
    recv = torch.empty_like(send)
    send[:, :stop-start].copy_(latent.transpose(0, 1))
    comparisons = torch.stack((_bits(indices, probe["indices"][row]),
                               _bits(projected[:, heads], q[row]), sas_bits, inverse_bits))
    counts = comparisons.cpu().tolist()
    return start, stop, send, recv, counts


def _cohort_status(tp, success, rows, group, signature):
    # This diagnostic status exchange uses the existing host TP group.
    # A first WORLD HCCL operation would allocate an extra device communicator.
    if list(tp.ranks) != list(range(8)) or dist.get_backend(tp.cpu_group) != "gloo":
        raise RuntimeError("C4 shadow requires the canonical ordered TP8 Gloo group")
    control = torch.tensor([int(success), rows, group, *signature], dtype=torch.int32, device="cpu")
    cohort = [torch.empty_like(control) for _ in tp.ranks]
    dist.all_gather(cohort, control, group=tp.cpu_group)
    return [record.tolist() for record in cohort]
