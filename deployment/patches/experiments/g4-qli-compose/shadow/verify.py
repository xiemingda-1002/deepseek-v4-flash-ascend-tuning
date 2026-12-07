"""Release only an exact, fixed-capacity shadow that retained native FULL replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from config import LAYERS, PAGES, ROWS

SCRATCH = 4 * 2069 * 8 * 512 * 2


def load(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tagged(text, marker):
    return [json.loads(line.partition(marker)[2]) for line in text.splitlines() if marker in line]


def metrics(path):
    text = path.read_text()
    raw, = re.findall(r"^vllm:cache_config_info\{([^}]+)\} 1(?:\.0)?$", text, re.M)
    labels = dict(re.findall(r'(\w+)="([^"]*)"', raw))
    expected = dict(num_gpu_blocks=str(PAGES), num_gpu_blocks_override=str(PAGES), enable_prefix_caching="True")
    if (any(labels.get(key) != value for key, value in expected.items())
            or int(labels["kv_cache_size_tokens"]) < 68000):
        raise ValueError("actual KV page override, length, or cache policy differs")
    counters = re.findall(r"^vllm:num_preemptions_total(?:\{[^}]+\})? (\S+)$", text, re.M)
    if not counters or any(float(value) < 0 or not float(value).is_integer() for value in counters):
        raise ValueError("missing or invalid preemption counters")
    return labels, sum(map(float, counters))


def startup(root):
    log = (root / "startup.log").read_text(errors="replace")
    launch, = tagged(log, "HOT64_G4_PORT_CONFIG ")
    mode = launch["mode"]
    if launch.get("qli_mode") != 1 or "DSV4_HOT_SHARED_QLI_MODE 1" not in log:
        raise ValueError("activation composition requires the bounded hot32 QLI512 selector")
    layout, preemptions = metrics(root / "before.prom")
    if launch["argv"][launch["argv"].index("--num-gpu-blocks-override") + 1] != str(PAGES):
        raise ValueError("actual shared CLI capacity differs")
    ranks = tagged(log, "HOT64_G4_ALL_LAYER_STARTUP ")
    if mode == "off" and not ranks:
        return mode, layout, preemptions, ranks
    if (mode not in ("shadow", "active") or sorted(row["rank"] for row in ranks) != list(range(8))
            or any(row["mode"] != mode or tuple(row["layers"]) != LAYERS
                   or row["subgroup"] != row["rank"] // 4 * 4 or row["payload_bytes"] != SCRATCH
                   or row["subgroup_buffer_mib"] != 96 or row.get("architecture") != "native_q_g4_two_a2a_v1"
                   or not 2 * SCRATCH + len(LAYERS) * 128 <= row["added_torch_bytes"] <= 2 * SCRATCH + len(LAYERS) * 4096
                   or not row["first"]["exact"] or not row["second"]["exact"]
                   or row["second"]["external_delta"] != 0 for row in ranks)):
        raise ValueError("all ranks must hold the same warmed G4 cohort and accounted resident weight/scratch")
    return mode, layout, preemptions, ranks


def verify_clients(root):
    proof = load(root / "input-proof.json")
    clients = {}
    salts = set()
    for count, shape in zip((10, 11), ROWS):
        client = load(root / f"client-{count}/client.json")
        if (client["status"] != "complete" or len(client["decoding"]) != count or len(client["paired"]) != 1
                or client["prime"]["prompt_tokens"] != 59065 or client["prime"]["completion_tokens"] != 1):
            raise ValueError("failed to complete both controlled native-public prefix cohorts")
        salt = client["cache_salt_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", salt) or salt in salts:
            raise ValueError("both controlled cohorts require distinct cache salts")
        salts.add(salt)
        rows = [*client["decoding"], *client["paired"]]
        for i, row in zip([*range(count), 11], rows):
            output = 32 if i == 11 else 512
            usage = row["usage"]
            if (usage["prompt_tokens_details"]["cached_tokens"] != 57344 or len(row["token_ids"]) != output
                    or usage["completion_tokens"] != output
                    or [usage["prompt_tokens"], row["input_sha256"]] != proof[str(i)]):
                raise ValueError("cached length, input or output differs from the public fixture")
        clients[shape] = rows
    return clients


def verify_shadow(root, clients):
    output = {}
    evidence = {}
    for rank in range(8):
        local = {}
        evidence[rank] = {}
        for row in records(root / f"c4/g4-all-layer-rank{rank}.jsonl"):
            ids, grants, lengths, layers, mode = row["signature_parts"]
            shape = row["rows"]
            signature = sha256(json.dumps(row["signature_parts"], separators=(",", ":")).encode()).hexdigest()
            count = (shape - 8275) // 8
            client = clients[shape]
            if (shape in local or row["rank"] != rank or row["hits"] != 57344
                    or row["mode"] != mode or mode != "shadow" or row["wave"] != signature
                    or len(ids) != count + 1 or grants != [8] * count + [8275]
                    or lengths[-1] != 65619 or len(lengths) != len(ids)
                    or tuple(layers) != LAYERS or tuple(row["order"]) != LAYERS or row["active_output"] is not False
                    or not 0 < row["preparation_ns"] < row["elapsed_shadow_ns"]
                    or any(not 0 < sample["free"] <= sample["total"] or sample["allocated"] > sample["reserved"]
                           for sample in (row["hbm_before"], row["hbm_after"]))
                    or set(row["changes"]) != set(map(str, LAYERS))
                    or not all(len(check) == 9 and all(type(n) is int and n == 0 for n in check)
                               for check in row["changes"].values())
                    or any(len([i for i, item in enumerate(client)
                               if name == item["id"] or name.startswith(item["id"] + "-")]) != 1 for name in ids)
                    or not (ids[-1] == client[-1]["id"] or ids[-1].startswith(client[-1]["id"] + "-"))
                    or sorted(zip(ids, grants)) != sorted(map(tuple, row["batch"]))):
                raise ValueError(f"rank {rank} lacks exact fixed Q{shape} all-layer shadow evidence")
            local[shape] = signature
            evidence[rank][shape] = {name: row[name] for name in (
                "preparation_ns", "elapsed_shadow_ns", "hbm_before", "hbm_after",
            )}
        if set(local) != set(ROWS) or (output and output != local):
            raise ValueError("Q8355 and Q8363 must match on all eight shadow ranks")
        output = local
        graphs = {}
        for row in records(root / f"c4/native-full-rank{rank}.jsonl"):
            ids = graphs.setdefault(row["rows"], [])
            if (row["rank"] != rank or row["rows"] not in (88, 96) or row["mode"] != "FULL"
                    or row["after"] != list(ROWS) or row["counter"] != len(ids) + 1 or row["graph"] <= 0):
                raise ValueError(f"rank {rank} lacks following native FULL graph evidence")
            ids.append(row["graph"])
        if set(graphs) != {88, 96} or any(len(ids) != 2 or len(set(ids)) != 1 for ids in graphs.values()):
            raise ValueError(f"rank {rank} did not reuse both native FULL graph buckets")
    return output, evidence


def verify(root):
    mode, layout, before, ranks = startup(root)
    after_layout, after = metrics(root / "after.prom")
    if after_layout != layout or after != before:
        raise ValueError("controlled fixture changed capacity or added preemptions")
    clients = verify_clients(root)
    if mode == "off":
        return dict(mode=mode, pages=PAGES, stock_output=True, shapes=list(ROWS))
    if mode == "active":
        summaries = []
        for rank in range(8):
            receipts = records(root / f"c4/active-rank{rank}.jsonl")
            local = {r["rows"]: r["wave"] for r in receipts}
            if len(local) != len(receipts) or set(local) != set(ROWS) or any(
                    r["rank"] != rank or tuple(r["order"]) != LAYERS for r in receipts):
                raise ValueError(f"rank {rank} did not activate both shapes on all layers")
            summaries.append(local)
        if any(summary != summaries[0] for summary in summaries):
            raise ValueError("active coverage differs across ranks")
        return dict(mode=mode, pages=PAGES, active_shapes=summaries[0], layers=LAYERS,
                    native_output=False, formal_throughput_eligible=False)
    waves, evidence = verify_shadow(root, clients)
    composition = load(Path(__file__).with_name("composition.json"))
    return dict(composition=composition, status="all_layer_active_authorized", mode=mode, pages=PAGES, subgroup_buffer_mib=96, architecture="native_q_g4_two_a2a_v1",
                shapes={str(q): 8 for q in waves}, layers=LAYERS, waves=waves, native_full_graph_buckets=[88, 96],
                shadow_checks_exact=True, stock_output=True, new_preemptions=0,
                kit_sha256=sha256(Path(__file__).with_name("input.sha256").read_bytes()).hexdigest(),
                startup=ranks, shadow_clock_hbm_by_rank=evidence, formal_throughput_eligible=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("phase", choices=("startup", "complete"))
    args = cli.parse_args()
    verdict = startup(args.root) if args.phase == "startup" else verify(args.root)
    print(json.dumps(verdict, indent=2))
