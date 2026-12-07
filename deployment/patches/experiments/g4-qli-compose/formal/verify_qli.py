"""Check 32K alias use on all ranks and strict exclusion in the scored 64K phase."""
from collections import Counter
import json


def verify_qli(root, windows):
    phases = []
    for rank in range(8):
        path = root / f"c4/qli512-l2-rank{rank}.jsonl"
        seq = []
        prev = 0
        for line in path.read_text().splitlines():
            row = json.loads(line)
            ts, rows = row["ts_ns"], row["rows"]
            if row["rank"] != rank or rows not in (4259, 4267) or type(ts) is not int or ts <= prev:
                raise ValueError("invalid timestamped QLI512 L2 receipt")
            prev = ts
            if windows[65536][0] <= ts <= windows[65536][1]:
                raise ValueError("QLI512 alias entered the native hot64 formal lane")
            if windows[32768][0] <= ts <= windows[32768][1]:
                seq.append(rows)
        if set(seq) != {4259, 4267}:
            raise ValueError(f"rank {rank} did not observe both admitted QLI512 shapes in scored hot32")
        phases.append(seq)
    if any(seq != phases[0] for seq in phases):
        raise ValueError("actual scored QLI512 L2 shape order differs across eight ranks")
    return dict(scored_l2_waves_by_shape=dict(Counter(phases[0])), ranks=8, hot64_alias_calls=0)
