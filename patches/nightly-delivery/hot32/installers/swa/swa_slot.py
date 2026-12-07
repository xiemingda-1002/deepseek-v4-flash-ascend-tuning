"""Narrow direct writer for the two measured MRV2 SWA metadata shapes."""
import torch

from .xmd_swa_slot_core import encode_slots


def eligible(slots, block_size, out):
    rows = slots.numel()
    return (
        slots.device.type == "npu"
        and out.device == slots.device
        and slots.dtype == out.dtype == torch.int32
        and slots.shape == (rows,)
        and rows in (88, 96)
        and out.shape == (rows, 2)
        and slots.stride() == (1,)
        and out.stride() == (2, 1)
        and type(block_size) is int
        and 2 <= block_size <= 4096
        and block_size & (block_size - 1) == 0
        and (slots.data_ptr() | out.data_ptr()) & 31 == 0
        and out.storage_offset() == 0
        and out.untyped_storage().data_ptr() != slots.untyped_storage().data_ptr()
    )


def encode_swa_direct(slots, block_size, out):
    if not eligible(slots, block_size, out):
        return False
    rows = slots.numel()
    encode_slots[((rows * 2 + 63) // 64,)](
        slots, out, rows, block_size.bit_length() - 1, 64, multibuffer=False
    )
    return True
