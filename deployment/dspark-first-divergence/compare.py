"""Compare only exact ordered causal cohorts in two unscored R3 receipts."""

import argparse
import json
from pathlib import Path
from string import hexdigits

from observer import MAX_CONTEXT, SCHEMA, VOCAB, WIDTH, cohort_selector


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _token(token):
    return type(token) is int and 0 <= token < VOCAB


def _request(row):
    request = row["id"]
    pos, prefill = row["position"], row["prefill_tokens"]
    digest, anchor = row["history_sha256"], row["anchor"]
    draft, target, rejected = row["draft"], row["target"], row["num_rejected"]
    require(isinstance(request, str) and bool(request), "missing stable request ID")
    require(type(pos) is int and type(prefill) is int and 0 < prefill <= pos < MAX_CONTEXT,
            "invalid causal position")
    require(isinstance(digest, str) and len(digest) == 64 and all(c in hexdigits for c in digest),
            "invalid causal history digest")
    require(_token(anchor) and len(draft) == WIDTH - 1 and all(map(_token, draft)), "invalid proposal")
    n = len(target)
    require(1 <= n <= WIDTH and all(map(_token, target)) and type(rejected) is int and rejected == WIDTH - n,
            "invalid native target counts")
    require(target[:n - 1] == draft[:n - 1] and (n == WIDTH or target[-1] != draft[n - 1]),
            "receipt contradicts native greedy decisions")
    return request, pos, prefill, digest.lower(), anchor


def read_receipt(path):
    receipt = json.loads(path.read_text())
    require(receipt.get("schema") == SCHEMA and receipt.get("rank") == 0
            and receipt.get("complete") is True and receipt.get("error") is None, "incomplete rank0 receipt")
    waves = receipt["waves"]
    require(type(receipt["limit"]) is int and 1 <= receipt["limit"] == len(waves) <= 4,
            "unbounded or incomplete wave count")
    indexed = {}
    for wave in waves:
        q, requests = wave["q"], wave["requests"]
        require(q in (88, 96) and len(requests) == q // WIDTH, "invalid FULL geometry")
        rows = tuple(map(_request, requests))
        require(len({row[0] for row in rows}) == len(rows), "duplicate request in wave")
        require(wave["selector"] == cohort_selector(q, ((row[0], row[1]) for row in rows)),
                "invalid ordered request/position selector")
        key = q, rows
        require(key not in indexed, "ambiguous duplicate causal wave")
        indexed[key] = requests
    return indexed


def first_difference(left, right):
    """Return the first distinct decision reachable through the same proposals."""
    for index, (target_l, target_r) in enumerate(zip(left["target"], right["target"])):
        if index == WIDTH - 1:
            if target_l != target_r:
                return {"kind": "target_bonus", "offset": index, "target": [target_l, target_r]}
            return None
        draft_l, draft_r = left["draft"][index], right["draft"][index]
        if draft_l != draft_r or target_l != target_r:
            if draft_l == draft_r:
                kind = "target"
            elif target_l == target_r:
                kind = "consumed_draft"
            else:
                kind = "both"
            return {"kind": kind, "offset": index, "draft": [draft_l, draft_r], "target": [target_l, target_r]}
    return None


def compare(left, right):
    keys = [key for key in left if key in right]
    result = {"matched_waves": len(keys), "unmatched_left": len(left) - len(keys),
              "unmatched_right": len(right) - len(keys), "matched_rows": 0,
              "full_proposal_equal_waves": 0,
              "status": "matched" if keys else "no_exact_causal_cohort",
              "first_differences": []}
    result["matched_selectors"] = [
        cohort_selector(q, ((row[0], row[1]) for row in rows)) for q, rows in keys
    ]
    for wave in keys:
        same_proposals = all(a["draft"] == b["draft"] for a, b in zip(left[wave], right[wave]))
        result["full_proposal_equal_waves"] += int(same_proposals)
        for row_l, row_r in zip(left[wave], right[wave]):
            result["matched_rows"] += 1
            difference = first_difference(row_l, row_r)
            if difference is not None:
                difference.update(id=row_l["id"], q=wave[0],
                                  position=row_l["position"] + difference["offset"],
                                  full_proposal_batch_equal=same_proposals)
                result["first_differences"].append(difference)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    try:
        result = compare(read_receipt(args.left), read_receipt(args.right))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2))
    if not result["matched_waves"]:
        raise SystemExit(1)
