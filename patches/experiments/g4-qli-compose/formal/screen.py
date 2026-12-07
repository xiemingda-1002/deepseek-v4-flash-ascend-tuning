"""Optional historical throughput floor for early termination of a fresh pair."""
import json
from math import isfinite
from pathlib import Path
import sys

score = json.loads(Path(sys.argv[1]).read_bytes())
floor = float(sys.argv[2])
if score["matched_cache_contract"] is not True or not isfinite(floor) or floor < 0:
    raise ValueError("screening must use a valid scored contract and non-negative threshold")
passed = score["tok_s"] >= floor
print(json.dumps(dict(tok_s=score["tok_s"], floor_tok_s=floor, passed=passed), indent=2))
raise SystemExit(0 if passed else 1)
