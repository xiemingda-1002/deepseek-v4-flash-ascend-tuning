"""Submit 32K and 64K together after the isolated-length performance rounds."""

import argparse
from functools import partial
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def request(length, *, endpoint, model):
    base = 1001 if length == 32768 else 2001
    prompt = [base + i % 97 for i in range(length)]
    payload = dict(model=model, prompt=prompt, max_tokens=8, ignore_eos=True, temperature=0)
    call = Request(endpoint.rstrip("/") + "/v1/completions", data=json.dumps(payload).encode(),
                   headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with urlopen(call, timeout=600) as response:
        usage = json.load(response)["usage"]
    end = time.monotonic()
    if usage["prompt_tokens"] != length or usage["completion_tokens"] != 8:
        raise ValueError(f"unexpected mixed request usage: {usage}")
    return dict(input_tokens=length, start=start, end=end, latency_s=end - start, usage=usage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18731")
    parser.add_argument("--model", default="dsv4")
    args = parser.parse_args()
    with ThreadPoolExecutor(2) as clients:
        results = list(clients.map(partial(request, endpoint=args.endpoint, model=args.model), (32768, 65536)))
    overlap = min(row["end"] for row in results) - max(row["start"] for row in results)
    if overlap <= 0:
        raise ValueError("the two mixed requests did not overlap")
    for row in results:
        del row["start"], row["end"]
    args.output.write_text(json.dumps(dict(overlap_s=overlap, completed=results), indent=2) + "\n")
