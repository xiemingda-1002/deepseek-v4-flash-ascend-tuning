"""Log actual completed L2 QLI512 submissions, avoiding device synchronization."""
import json
import os
from pathlib import Path
import re
from time import time_ns

from vllm.distributed import get_tp_group

OUT = Path("/xmd-c4-receipts")
_LAYER2 = re.compile(r"\.layers\.2(?:\.|$)")
_FD = {}


def record(layer, rows):
    if not _LAYER2.search(layer):
        return
    if rows not in (4259, 4267):
        raise RuntimeError("the bounded QLI512 alias saw an unadmitted geometry")
    rank = get_tp_group().rank_in_group
    raw = (json.dumps(dict(ts_ns=time_ns(), rank=rank, rows=rows), separators=(",", ":")) + "\n").encode()
    if rank not in _FD:
        _FD[rank] = os.open(OUT / f"qli512-l2-rank{rank}.jsonl", os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    if os.write(_FD[rank], raw) != len(raw):
        raise OSError("incomplete QLI512 route receipt")
