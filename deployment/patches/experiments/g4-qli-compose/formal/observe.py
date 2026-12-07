"""Log each measured native G4 completion without reading device tensors."""
import json
import os
from pathlib import Path
from time import time_ns

OUT = Path("/xmd-c4-receipts")
_DESCRIPTORS = {}


def record(witness):
    now = time_ns()
    line = json.dumps(dict(ts_ns=now, rank=witness.active_rank, rows=witness.rows,
                           wave=witness.active_signature, prep_ns=witness.active_preparation_ns,
                           layer_count=len(witness.active_order)), separators=(",", ":"))
    rank = witness.active_rank
    if rank not in _DESCRIPTORS:
        _DESCRIPTORS[rank] = os.open(OUT / f"formal-activations-rank{rank}.jsonl",
                                     os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    body = (line + "\n").encode()
    if os.write(_DESCRIPTORS[rank], body) != len(body):
        raise OSError("incomplete formal observation record")
