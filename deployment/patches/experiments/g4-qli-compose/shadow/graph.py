"""Record two native graph reuses per decode bucket after both G4 proof waves."""
import json
import os
from pathlib import Path

from vllm.distributed import get_tp_group

_COUNTS = {}


def record(manager, desc):
    from vllm_ascend.models.deepseek_v4.hot64_g4_all_layers import _SHADOW_DONE, MODE, ROWS

    rows = desc.num_tokens
    count = _COUNTS.get(rows, 0)
    if (MODE != "shadow" or _SHADOW_DONE != set(ROWS)
            or manager is not manager.model_runner.cudagraph_manager
            or rows not in (88, 96) or desc.cg_mode.name != "FULL"
            or desc.num_reqs != rows // 8 or count >= 2):
        return
    rank = get_tp_group().rank_in_group
    graph = manager.graphs[desc]
    _COUNTS[rows] = count + 1
    root = Path(os.environ["XMD_HOT64_G4_ALL_LAYER_RECEIPTS"])
    with (root / f"native-full-rank{rank}.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(rows=rows, rank=rank, mode="FULL", graph=id(graph),
                                     counter=count + 1, after=list(ROWS))) + "\n")
