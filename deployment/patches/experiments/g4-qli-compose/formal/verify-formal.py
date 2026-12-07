"""Validate the official 32K→64K shared-instance formal candidate and control."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re

PAGES = 37428
SHAPES = {8355, 8363}
FORMAT = "HOT64_G4_PORT_CONFIG "
OBSERVER = "HOT64_G4_FORMAL_OBSERVER "


def load(path):
    return json.loads(path.read_bytes())


def startup(shadow_kit, root, expected):
    log = (root / "startup.log").read_text(errors="replace")
    launch, = [json.loads(line[len(FORMAT):]) for line in log.splitlines() if line.startswith(FORMAT)]
    observer, = [line[len(OBSERVER):] for line in log.splitlines() if line.startswith(OBSERVER)]
    if "HOT64_QLI_FORMAL_L2_OBSERVER_PASS" not in log or "DSV4_HOT_SHARED_QLI_MODE 1" not in log:
        raise ValueError("official composition must install the proven 32K alias selector")
    if launch.get("qli_mode") != 1 or launch["mode"] != expected or launch["argv"][launch["argv"].index("--num-gpu-blocks-override") + 1] != str(PAGES):
        raise ValueError("effective launch mode or fixed page count differs")
    if expected == "active":
        from hashlib import sha256

        source = sha256((shadow_kit / "runtime.py").read_bytes()).hexdigest()
        pattern = rf"active source={source} observed=[a-f0-9]{{64}} helper=[a-f0-9]{{64}}"
        if re.fullmatch(pattern, observer) is None:
            raise ValueError("active observer did not retain the original shadow-authorized runtime")
    elif observer != "stock-no-runtime":
        raise ValueError("control used the active path")
    return launch


def metrics(path):
    text = path.read_text()
    labels, = re.findall(r"^vllm:cache_config_info\{([^}]+)\} 1(?:\.0)?$", text, re.M)
    labels = dict(re.findall(r'(\w+)="([^"]*)"', labels))
    expected = dict(num_gpu_blocks=str(PAGES), num_gpu_blocks_override=str(PAGES), enable_prefix_caching="True")
    if any(labels.get(k) != v for k, v in expected.items()) or int(labels["kv_cache_size_tokens"]) < 68000:
        raise ValueError(f"fixed physical capacity differs at {path}")
    values = re.findall(r"^vllm:num_preemptions_total(?:\{[^}]+\})? (\S+)$", text, re.M)
    if not values or any(not isfinite(float(x)) or not float(x).is_integer() or float(x) < 0 for x in values):
        raise ValueError("missing or invalid preemption counters")
    return labels, sum(map(float, values))


def request_contract(root, length):
    arm = root / f"hot{length // 1024}" / "paired/prewarm"
    verdict = load(arm / "verdict.json")
    score = load(root / f"hot-{length}.json")
    hit = {32768: 28672, 65536: 57344}[length]
    counts = verdict["counters"]
    before, after = (arm / f"{which}-formal.prom" for which in ("before", "after"))
    pages_a, preemptions_a = metrics(before)
    pages_b, preemptions_b = metrics(after)
    token_total = verdict["metrics"]["Total Generated Tokens"]["total"]
    tok_s = float(verdict["metrics"]["Output Token Throughput"]["total"].split()[0])
    if (verdict["complete"] is not True or verdict["per_id_exact"] is not True
            or verdict["hit_matches"] is not True or token_total != 48 * 1024
            or verdict["cached_tokens_by_id"] != {str(i): hit for i in range(48)}
            or counts["hits"] != 48 * hit or counts["drafts"] <= 0
            or counts["draft_tokens"] != 7 * counts["drafts"]
            or not isfinite(tok_s) or tok_s <= 0 or tok_s != score["tok_s"]
            or score["matched_cache_contract"] is not True
            or pages_a != pages_b or preemptions_a != preemptions_b):
        raise ValueError(f"{length} official frozen workload, score, DSpark7, hits or capacity differs")
    window = before.stat().st_mtime_ns, after.stat().st_mtime_ns
    if window[0] >= window[1]:
        raise ValueError("invalid scored metrics window")
    return dict(length=length, tok_s=tok_s, requests=48, output_tokens=token_total,
                target=score["sibyl_tok_s"], matched_kv=pages_a,
                hits_each=hit, hit_fraction=verdict["hit_fraction"], new_preemptions=0,
                drafts=counts["drafts"], draft_tokens=counts["draft_tokens"], accepted=counts["accepted"],
                formal_ns=list(window))


def verify_activations(root, mode, windows):
    receipts = root / "c4"
    activates = sorted(receipts.glob("formal-activations-rank*.jsonl"))
    if mode == "off":
        if activates or list(receipts.glob("active-rank*.jsonl")):
            raise ValueError("control must not activate G4")
        return {}
    grouped = {}
    if [file.name for file in activates] != [f"formal-activations-rank{rank}.jsonl" for rank in range(8)]:
        raise ValueError("did not record eight exact formal observation ranks")
    for rank, path in enumerate(activates):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            if (item["rank"] != rank or item["rows"] not in SHAPES or item["layer_count"] != 21
                    or type(item["ts_ns"]) is not int or item["ts_ns"] <= 0
                    or type(item["prep_ns"]) is not int or item["prep_ns"] <= 0
                    or re.fullmatch("[0-9a-f]{64}", item["wave"]) is None):
                raise ValueError("invalid active witness")
            ranks = grouped.setdefault(item["wave"], {})
            if rank in ranks:
                raise ValueError("rank appeared twice for the same admitted dispatch")
            ranks[rank] = item
    scored, outside = [], []
    for wave, ranks in grouped.items():
        if set(ranks) != set(range(8)) or len({r["rows"] for r in ranks.values()}) != 1:
            raise ValueError("an admitted wave did not complete on all ranks")
        rows = ranks[0]["rows"]
        earliest, latest = min(x["ts_ns"] for x in ranks.values()), max(x["ts_ns"] for x in ranks.values())
        phases = [name for name, w in windows.items() if w[0] <= latest and earliest <= w[1]]
        if not phases:
            outside.append(wave)
            continue
        if phases != [65536] or earliest < windows[65536][0] or latest > windows[65536][1]:
            raise ValueError("activation interfered with 32K or straddled a score boundary")
        scored.append(dict(wave=wave, rows=rows, first_completion_ns=earliest, last_completion_ns=latest,
                           slowest_prepare_ns=max(x["prep_ns"] for x in ranks.values())))
    counts = Counter(r["rows"] for r in scored)
    if set(counts) != SHAPES:
        raise ValueError(f"both Q8355 and Q8363 must complete inside official 64K: {dict(counts)}")
    return dict(waves=sorted(scored, key=lambda row: row["first_completion_ns"]),
                waves_per_shape=dict(counts), outside_scored_windows=len(outside))


def verify(shadow_kit, root, mode):
    launch = startup(shadow_kit, root, mode)
    rows = [request_contract(root, length) for length in (32768, 65536)]
    if rows[0]["formal_ns"][1] >= rows[1]["formal_ns"][0] or rows[0]["matched_kv"] != rows[1]["matched_kv"]:
        raise ValueError("must score 32K then 64K in one fixed-capacity instance")
    hits = verify_activations(root, mode, {r["length"]: r["formal_ns"] for r in rows})
    from verify_qli import verify_qli

    aliases = verify_qli(root, {r["length"]: r["formal_ns"] for r in rows})
    return dict(mode=mode, pages=PAGES, launch=launch, rows=rows, activations=hits, hot32_qli512_alias=aliases)


def compare(candidate, stock):
    if (candidate["mode"] != "active" or stock["mode"] != "off"
            or candidate["pages"] != stock["pages"] or candidate["launch"]["argv"] != stock["launch"]["argv"]
            or candidate["launch"]["env"] != stock["launch"]["env"]
            or candidate["launch"].get("qli_mode") != 1 or stock["launch"].get("qli_mode") != 1):
        raise ValueError("candidate and native control must use identical effective launch and KV capacity")
    if any([row["length"] for row in arm["rows"]] != [32768, 65536] for arm in (candidate, stock)):
        raise ValueError("both arms must contain the full ordered scoring matrix")
    pairs = []
    for b, a in zip(candidate["rows"], stock["rows"]):
        if any(b[key] != a[key] for key in ("length", "matched_kv", "requests", "output_tokens", "hits_each", "target")):
            raise ValueError("the two formal workloads or capacities differ")
        pairs.append(dict(length=a["length"], stock_tok_s=a["tok_s"], active_tok_s=b["tok_s"],
                          sibyl_tok_s=a["target"], throughput_change_percent=100 * (b["tok_s"] / a["tok_s"] - 1),
                          wall_seconds_saved=a["output_tokens"] * (1 / a["tok_s"] - 1 / b["tok_s"]),
                          stock_drafts=a["drafts"], active_drafts=b["drafts"],
                          stock_accepted=a["accepted"], active_accepted=b["accepted"]))
    return dict(pages=PAGES, qli_mode=1, formal_pair=pairs, hot64_activations=candidate["activations"],
                hot32_alias_active=candidate["hot32_qli512_alias"], hot32_alias_off=stock["hot32_qli512_alias"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="phase", required=True)
    one = sub.add_parser("arm")
    one.add_argument("shadow_kit", type=Path)
    one.add_argument("root", type=Path)
    one.add_argument("mode", choices=("active", "off"))
    pair = sub.add_parser("compare")
    pair.add_argument("candidate", type=Path)
    pair.add_argument("stock", type=Path)
    args = cli.parse_args()
    result = verify(args.shadow_kit, args.root, args.mode) if args.phase == "arm" else compare(
        load(args.candidate), load(args.stock))
    print(json.dumps(result, indent=2))
