"""Warm the exact G4 shadow collective before the native KV memory profile."""

from dataclasses import dataclass
import json
import os

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group

from . import hot64_c4_grouped_math as math


GROUP, ROWS_PER_DESTINATION, LATENT_WIDTH = 4, 2069, 1024
SHAPE = (GROUP, ROWS_PER_DESTINATION, 8, 512)
PAYLOAD_BYTES = GROUP * ROWS_PER_DESTINATION * 8 * 512 * 2


def subgroup_options(torch_npu):
    policy = os.environ["XMD_HOT64_G4_SUBGROUP_BUFFER"]
    if policy == "inherit":
        return {}
    if policy != "96":
        raise ValueError("unknown G4 subgroup buffer policy")
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_buffer_size": 96}
    if options.hccl_config != {"hccl_buffer_size": 96}:
        raise RuntimeError("G4 HCCL Python binding did not retain its explicit config")
    return {"pg_options": options}


@dataclass(frozen=True)
class Scratch:
    send: torch.Tensor
    recv: torch.Tensor
    comm: object
    stream_id: int
    addresses: tuple


def sample(device):
    free, total = torch.npu.mem_get_info(device)
    return dict(free=int(free), total=int(total), allocated=int(torch.npu.memory_allocated(device)),
                reserved=int(torch.npu.memory_reserved(device)))


def external_delta(before, after):
    return before["free"] - after["free"] - (after["reserved"] - before["reserved"])


def allocate(weights, rank):
    if (weights.group != GROUP or weights.first_rank != rank // GROUP * GROUP
            or dist.get_world_size(weights.comm) != GROUP
            or dist.get_rank(weights.comm) != rank - weights.first_rank):
        raise ValueError("G4 ordering differs from the loaded contiguous subgroup")
    device = weights.sinks.device
    send = torch.empty(SHAPE, dtype=torch.bfloat16, device=device)
    recv = torch.empty_like(send)
    return Scratch(send, recv, weights.comm, torch.npu.current_stream(device).stream_id,
                   (send.data_ptr(), recv.data_ptr()))


def buffers(impl, weights, group, width, device):
    scratch = impl.xmd_hot32_g4_recovery_scratch
    send, recv = scratch.send, scratch.recv
    if ((group, width) != (GROUP, ROWS_PER_DESTINATION) or scratch.comm is not weights.comm
            or torch.npu.current_stream(device).stream_id != scratch.stream_id
            or scratch.addresses != (send.data_ptr(), recv.data_ptr())
            or send.data_ptr() == recv.data_ptr()
            or any(buff.shape != SHAPE or buff.device != device or buff.dtype != torch.bfloat16
                   or not buff.is_contiguous() for buff in (send, recv))):
        raise ValueError("live G4 exchange does not match the pre-profile communicator, stream or exact storage")
    return send, recv


def canary(scratch, rank, first, attempt, agree):
    send, recv = scratch.send, scratch.recv
    device = send.device
    base = attempt * 32 + 1
    error = None
    try:
        for dest in range(GROUP):
            send[dest].fill_(base + rank * GROUP + dest)
        recv.fill_(-1)
        torch.npu.synchronize(device)
        before = sample(device)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        error = repr(exc)
    if not agree(error is None):
        raise RuntimeError(f"G4 startup canary input preparation failed: {error}")
    dist.all_to_all_single(recv.view(-1), send.view(-1), group=scratch.comm)
    torch.npu.synchronize(device)
    after = sample(device)
    correct = all(bool((recv[src] == base + (first + src) * GROUP + rank - first).all().item())
                  for src in range(GROUP))
    return dict(before=before, after=after, external_delta=external_delta(before, after), exact=correct)


def preprofile(runner, group_value, prepare_weights):
    if (group_value != "4" or os.getenv("HCCL_BUFFSIZE") != "1024"
            or getattr(runner, "_xmd_hot64_g4_preprofile_done", False)):
        raise ValueError("G4 startup reservation must happen exactly once")
    tp = get_tp_group()
    rank = tp.rank_in_group
    original = int(torch.npu.memory_allocated(runner.device))

    def agree(ok):
        cohort = math._cohort_status(tp, ok, 8363, GROUP, [0] * 32)
        return len(cohort) == 8 and all(record[0] == 1 and record[1:] == cohort[0][1:] for record in cohort)

    # The frozen loader completes common subgroup creation before rank-specific
    # checkpoint reads and conversions. Do not enter A2A on partial allocation.
    error = None
    try:
        impl = prepare_weights(runner, group_value)
        weights = impl.xmd_c4_shadow_weights
        scratch = allocate(weights, rank)
    except (AttributeError, OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        error = repr(exc)
    if not agree(error is None):
        raise RuntimeError(f"G4 pre-profile local weight or scratch allocation failed: {error}")

    impl.xmd_hot32_g4_recovery_scratch = scratch
    first = canary(scratch, rank, weights.first_rank, 0, agree)
    if not agree(first["exact"]):
        raise RuntimeError("G4 first startup canary changed source or destination layout")
    second = canary(scratch, rank, weights.first_rank, 1, agree)
    if not agree(second["exact"]):
        raise RuntimeError("G4 second startup canary changed source or destination layout")
    allocated_after = int(torch.npu.memory_allocated(runner.device))
    added = allocated_after - original
    if not agree(2 * PAYLOAD_BYTES + 128 <= added <= 2 * PAYLOAD_BYTES + 4096):
        raise RuntimeError("persistent post-load Torch scratch was not accounted")
    # The stock model profiler already closed. Count only the Torch allocated
    # delta. External HCCL bytes remain visible to the native non-Torch path.
    runner.model_memory_usage += added
    runner._xmd_hot64_g4_preprofile_done = True
    print("HOT64_C4_G4_PREPROFILE " + json.dumps(dict(
        rank=rank, first_rank=weights.first_rank, group=GROUP, stream=scratch.stream_id,
        shape=list(SHAPE), payload_bytes=PAYLOAD_BYTES, torch_allocated_before=original,
        torch_allocated_after=allocated_after, added_torch_bytes=added,
        model_memory_usage=int(runner.model_memory_usage), first=first, second=second,
        subgroup_buffer_policy=os.environ["XMD_HOT64_G4_SUBGROUP_BUFFER"], world_hccl_buffsize="1024",
    ), sort_keys=True), flush=True)


def live_exchange(impl, weights, send, recv):
    """The startup scratch and ProcessGroup stay alive through real Q8363."""
    warmed_send, warmed_recv = buffers(impl, weights, GROUP, ROWS_PER_DESTINATION, send.device)
    if send is not warmed_send or recv is not warmed_recv:
        raise ValueError("live shadow attempted an un-warmed G4 exchange")
    # The shadow's numeric checks already drain local work before its Gloo vote.
    before = sample(send.device)
    dist.all_to_all_single(recv.view(-1), send.view(-1), group=weights.comm)
    torch.npu.synchronize(send.device)
    after = sample(send.device)
    return dict(before=before, after=after, external_delta=external_delta(before, after),
                stream=torch.npu.current_stream(send.device).stream_id, reused=True)
