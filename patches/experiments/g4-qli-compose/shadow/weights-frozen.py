"""Read only small layer sinks, preserving all existing Q/O parameters."""
from dataclasses import dataclass

import torch
from safetensors import safe_open


@dataclass(frozen=True)
class GroupSinks:
    group: int
    first_rank: int
    sinks: torch.Tensor
    comm: object


def prepare_weights(layer, checkpoint, index, number, rank, first, comm):
    key = f"layers.{number}.attn.attn_sink"
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as store:
        tensor = store.get_slice(key)
        if tuple(tensor.get_shape()) != (64,):
            raise ValueError(f"layer {number} checkpoint sink layout differs")
        sinks = tensor[first * 8:(first + 4) * 8]
    original = layer.attn_sink
    local = slice((rank - first) * 8, (rank - first + 1) * 8)
    if (tuple(original.shape) != (8,) or original.dtype != torch.float32 or sinks.dtype != torch.float32
            or not torch.equal(original.cpu().contiguous().view(torch.int32), sinks[local].contiguous().view(torch.int32))):
        raise ValueError(f"layer {number} grouped sinks differ from native loaded bits")
    return GroupSinks(4, first, sinks.to(original.device), comm)
