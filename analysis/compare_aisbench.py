"""Validate AISBench run logs and report seed-paired v0.26rc2 deltas."""
import argparse
import ast
import csv
from itertools import chain
import json
import math
from pathlib import Path
import re
import statistics
import sys

FIELDS = ("output_throughput", "TTFT avg", "TTFT P90", "TPOT avg", "TPOT SLO_P90")


def read_round(path):
    log = path.read_text()
    progress = re.findall(
        r"POST=(\d+)[^\r\n]*RECV=(\d+)[^\r\n]*FAIL=(\d+)[^\r\n]*FIN(?:ISH)?=(\d+)", log
    )
    if not progress or tuple(map(int, progress[-1])) != (48, 48, 0, 48):
        raise ValueError(f"expected 48 sent, 48 received, 0 failed, 48 finished: {path}")
    counters = re.findall(r"^DSPARK_COUNTER_DELTA (\{.*\})", log, re.MULTILINE)
    reports = re.findall(r"^.* - INFO - (\{'current_time': .*\})$", log, re.MULTILINE)
    if len(counters) != 1 or len(reports) != 1:
        raise ValueError(f"expected exactly one DSpark delta and final metrics report: {path}")
    spec, report = json.loads(counters[0]), ast.literal_eval(reports[0])
    if report["total_req"] != 48 or int(report["max_cc"]) != 12 or report["output_len"] != 1024:
        raise ValueError(f"unexpected request count, concurrency or output length: {path}")
    drafts, accepted = spec["drafts"], spec["accepted_tokens"]
    if drafts <= 0 or spec["draft_tokens"] != 7 * drafts:
        raise ValueError(f"invalid DSpark 7 counters: {path}")
    if (sum(spec[f"accepted_pos_{i}"] for i in range(7)) != accepted
            or not math.isclose(spec["acceptance_rate"], accepted / (drafts * 7))
            or not math.isclose(spec["mean_acceptance_length"], 1 + accepted / drafts)):
        raise ValueError(f"inconsistent DSpark counters: {path}")
    metrics = [float(report[field]) for field in FIELDS]
    if not all(math.isfinite(value) and value > 0 for value in metrics):
        raise ValueError(f"invalid latency or throughput: {path}")
    return report["input_len"], metrics + [100 * spec["acceptance_rate"], spec["mean_acceptance_length"]]


def compare(baseline, candidate, seeds, input_len=32768, baseline_prefix="", candidate_prefix=""):
    columns = ("throughput_tok_s", "TTFT_ms", "TTFT_P90_ms", "TPOT_ms", "TPOT_P90_ms",
               "DSpark_acceptance_pct", "DSpark_advance")
    rows = []
    for seed in seeds:
        base_input, base = read_round(baseline / f"{baseline_prefix}{seed}.log")
        candidate_input, changed = read_round(candidate / f"{candidate_prefix}{seed}.log")
        input_min, input_max = input_len - 768, input_len + 1232
        if base_input != candidate_input or not input_min <= base_input <= input_max:
            raise ValueError(f"input length differs or is outside the {input_len}-token workload for seed {seed}")
        groups = [(a, b, (b / a - 1) * 100 if a else None) for a, b in zip(base, changed)]
        rows.append(tuple(chain.from_iterable(groups)))

    def format_value(value):
        return "" if value is None else f"{value:.4f}"

    writer = csv.writer(sys.stdout)
    writer.writerow(("seed", *(f"{name}_{suffix}" for name in columns
                               for suffix in ("base", "candidate", "delta_pct"))))
    for seed, values in zip(seeds, rows):
        writer.writerow((seed, *(format_value(value) for value in values)))
    averages = (statistics.mean(values) if None not in values else None for values in zip(*rows))
    writer.writerow(("mean", *(format_value(value) for value in averages)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--input-len", choices=(32768, 65536), type=int, default=32768)
    parser.add_argument("--baseline-prefix", default="", help="Filename prefix before the seed")
    parser.add_argument("--candidate-prefix", default="", help="Filename prefix before the seed")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate seeds")
    try:
        compare(args.baseline, args.candidate, args.seeds, args.input_len, args.baseline_prefix, args.candidate_prefix)
    except (OSError, KeyError, ValueError, TypeError, SyntaxError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
