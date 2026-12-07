"""Small scalar-page DSA slot encoding for the 910B metadata path."""
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def encode_slots(slots, output, rows: tl.constexpr, log_size: tl.constexpr,
                 tile: tl.constexpr):
    # One contiguous store per program. Adjacent output locations belong to
    # the same input slot and hold quotient then remainder.
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    slot = tl.load(slots + (offset >> 1), offset < rows * 2, other=-1)
    value = tl.where((offset & 1) == 0, slot >> log_size, slot & ((1 << log_size) - 1))
    value = tl.where(slot >= 0, value, -1).to(tl.int32)
    tl.store(output + offset, value, offset < rows * 2)


def geometry(slots, block_size):
    if (type(block_size) is not int or not 2 <= block_size <= 4096
            or block_size & (block_size - 1)
            or slots.ndim != 1 or slots.stride(0) != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or not 1 <= slots.numel() <= 256):
        return None
    return slots.numel(), block_size.bit_length() - 1


def encode_if_supported(slots, block_size, *, out=None):
    dims = geometry(slots, block_size)
    if slots.device.type != "npu" or dims is None:
        return None
    rows, log_size = dims
    if out is None:
        out = torch.empty((rows, 2), dtype=torch.int32, device=slots.device)
    elif (out.device != slots.device or out.shape != (rows, 2) or out.dtype != torch.int32
          or not out.is_contiguous()
          or out.untyped_storage().data_ptr() == slots.untyped_storage().data_ptr()):
        return None
    encode_slots[(triton.cdiv(rows * 2, 64),)](slots, out, rows, log_size, 64, multibuffer=False)
    return out
