"""Recompute throughput and wall-time changes from paired benchmark runs."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    with args.results.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            tokens = Decimal(row["output_tokens"])
            baseline = Decimal(row["off_tok_s"])
            candidate = Decimal(row["active_tok_s"])
            target = Decimal(row["target_tok_s"])
            change = 100 * (candidate / baseline - 1)
            saved = tokens / baseline - tokens / candidate
            gap = tokens / candidate - tokens / target
            print(
                f'{row["experiment"]:>18} {row["input_tokens"]:>5} tokens'
                f" | {change:+.2f}% throughput"
                f" | {saved:+.3f} s saved"
                f" | {gap:+.3f} s vs target"
            )


if __name__ == "__main__":
    main()
