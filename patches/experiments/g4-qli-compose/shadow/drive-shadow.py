"""Run a bounded prewarmed 10-decode+2-new-request public fixture."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from threading import Event
from time import monotonic
from urllib.request import Request, urlopen
from uuid import uuid4

API = "http://127.0.0.1:18731"


def send(payload):
    return urlopen(Request(API+"/v1/chat/completions", json.dumps(payload).encode(),
                           {"Content-Type":"application/json"}), timeout=150)


def load_inputs(case, archive):
    native = json.loads((archive/"verdict.json").read_text())
    assert native["complete"] and native["per_id_exact"] and native["hit_matches"]
    records = next((archive/"outputs").rglob("gsm8k_details.jsonl"))
    manifest = json.loads((case/"input-manifest.json").read_text())["inputs"]
    rows = {}
    for line in records.read_text().splitlines():
        item = json.loads(line)
        index = int(item["id"])
        if index >= 12:
            continue
        payload = item["input"]
        digest = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        assert digest == manifest[str(index)][1]
        rows[index] = (payload, digest, manifest[str(index)][0])
    assert set(rows) == set(range(12))
    return rows


def run(case, archive, receipt, decode_count):
    rows = load_inputs(case, archive)
    defaults = dict(model="dsv4",temperature=0,ignore_eos=True,cache_salt=uuid4().hex)
    with send(dict(defaults,messages=json.loads((case/"warm.json").read_text()),max_tokens=1)) as reply:
        prime = json.load(reply)["usage"]
    assert prime["prompt_tokens"] == 59065 and prime["completion_tokens"] == 1

    ready = {i: Event() for i in range(decode_count)}

    def generate(idx, pair):
        messages, digest, length = rows[idx]
        limit = 32 if pair else 512
        name = f"xmd-hot64-g4-q{8275 + decode_count * 8}-{'tail' if pair else 'decode'}-{idx:02d}"
        payload = dict(defaults,messages=messages,request_id=name,return_token_ids=True,
                       max_tokens=limit,stream=True,stream_options={"include_usage":True})
        sent_at = monotonic()
        info = None
        ids = []
        response_id = None
        first_s = None
        with send(payload) as reply:
            for line in reply:
                if not line.startswith(b"data:") or line.strip()==b"data: [DONE]":
                    continue
                item=json.loads(line[5:])
                response_id=item["id"]
                if item.get("usage"):
                    info=item["usage"]
                for choice in item.get("choices", []):
                    ids.extend(choice.get("token_ids") or ())
                    delta = choice.get("delta", {})
                    if first_s is None and (ids or any(delta.get(f) for f in
                                                       ("content","reasoning","reasoning_content"))):
                        first_s=monotonic()-sent_at
                if not pair and len(ids) >= 8:
                    ready[idx].set()
        assert response_id.startswith(f"chatcmpl-{name}"), response_id
        assert len(ids)==limit and first_s is not None
        assert info["prompt_tokens"]==length and info["completion_tokens"]==limit
        assert info["prompt_tokens_details"]["cached_tokens"]==57344
        return dict(name=name, id=response_id, usage=info, input_sha256=digest, token_ids=ids,
                    first_s=first_s, wall_s=monotonic()-sent_at)

    with ThreadPoolExecutor(max_workers=12) as pool:
        dec = [pool.submit(generate,i,False) for i in range(decode_count)]
        deadline=monotonic()+150
        for item in ready.values():
            if not item.wait(max(0,deadline-monotonic())):
                raise RuntimeError("fixture did not establish eleven live Decode requests")
        if any(f.done() for f in dec):
            raise RuntimeError("one of eleven Decode requests ended before Q8363 tail submission")
        trials=[pool.submit(generate,11,True).result()]
        return dict(status="complete", decoding=[f.result() for f in dec],
                    paired=trials, prime=prime,
                    cache_salt_sha256=hashlib.sha256(defaults["cache_salt"].encode()).hexdigest())


if __name__=="__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--check-inputs":
        rows = load_inputs(*map(Path, sys.argv[2:4]))
        print(json.dumps({i: [length, digest] for i, (_, digest, length) in rows.items()}, sort_keys=True))
        raise SystemExit(0)
    case, archive, work = map(Path, sys.argv[1:4])
    work.mkdir()
    out = work / "client.json"
    out.write_text(json.dumps(run(case, archive, out, int(sys.argv[4])), indent=2) + "\n")
