"""Compare DSpark proposal counts and post-first request time for matched rounds."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from decompose import symmetric_contributions


def measure(comparison, arm):
    rows = [row[arm] for row in comparison["per_id"].values()]
    observations = [row["generating"] for row in rows]
    ttft = mean(row["ttft"] for row in rows)
    wall = max(row["finish"] for row in rows)
    grants = comparison[f"{arm}_speculation"]["grants"]
    accepted = comparison[f"{arm}_speculation"]["accepted_draft_tokens"]
    if (type(grants) is not int or grants <= 0 or type(accepted) is not int or not 0 <= accepted <= 7 * grants
            or any(not isfinite(seconds) or seconds <= 0 for seconds in observations)
            or not isfinite(ttft) or ttft <= 0 or not isclose(wall, comparison[arm]["total"], abs_tol=0.002)):
        raise ValueError(f"{arm} has invalid post-first timing or DSpark7 counts")
    post_first = mean(observations)
    return dict(
        output_tok_s=comparison[arm]["tok_s"],
        wall_s=wall,
        mean_ttft_s=ttft,
        mean_post_first_s=post_first,
        mean_inflight=len(rows) * (ttft + post_first) / wall,
        dspark_proposals=grants,
        mean_advance=1 + accepted / grants,
        post_first_request_time_per_proposal_s=post_first * len(observations) / grants,
    )


def compare(comparison):
    n = comparison["same_input_count"]
    if n != 48 or set(comparison["per_id"]) != {str(i) for i in range(n)}:
        raise ValueError("expected the 48 matched public-prefix requests")
    ref, candidate = [measure(comparison, arm) for arm in ("reference", "candidate")]
    post_first_delta = candidate["mean_post_first_s"] - ref["mean_post_first_s"]
    a, b = ref["dspark_proposals"], candidate["dspark_proposals"]
    x, y = (item["post_first_request_time_per_proposal_s"] for item in (ref, candidate))
    count_part = (b - a) * (x + y) / (2 * n)
    time_part = (y - x) * (a + b) / (2 * n)
    if not isclose(count_part + time_part, post_first_delta, abs_tol=1e-9):
        raise ValueError("proposal-count accounting did not reproduce post-first request time")
    new_inflight, ref_inflight = candidate["mean_inflight"], ref["mean_inflight"]
    weight = n * (1 / new_inflight + 1 / ref_inflight) / 2
    ttft, post, inflight = symmetric_contributions(
        n, candidate["mean_ttft_s"], candidate["mean_post_first_s"], new_inflight,
        ref["mean_ttft_s"], ref["mean_post_first_s"], ref_inflight,
    )
    wall_delta = candidate["wall_s"] - ref["wall_s"]
    wall_parts = dict(ttft=ttft, proposal_count=weight * count_part,
                      request_time_per_proposal=weight * time_part, inflight=inflight)
    if (not isclose(post, weight * (count_part + time_part), abs_tol=1e-9)
            or not isclose(wall_delta, sum(wall_parts.values()), abs_tol=1e-9)):
        raise ValueError("component sum did not reproduce measured wall time")
    target_details = deadline(comparison, n)
    return dict(
        scope="Algebraic split of mean request lifetime after the first token; it does not measure GPU steps or causality.",
        matched_requests=n,
        reference=ref,
        candidate=candidate,
        proposal_count_delta_pct=(b / a - 1) * 100,
        mean_post_first_delta_s=post_first_delta,
        proposal_count_contribution_s=count_part,
        request_time_per_proposal_contribution_s=time_part,
        wall_delta_s=wall_delta,
        wall_contributions_s=wall_parts,
        candidate_deadline=target_details,
    )


def deadline(comparison, n):
    run = comparison["candidate"]
    target = run["target"]
    if not isfinite(target) or target <= 0:
        raise ValueError("invalid target throughput")
    limit = n * 1024 / target
    late = {key: row["candidate"]["finish"] - limit for key, row in comparison["per_id"].items()
            if row["candidate"]["finish"] > limit}
    gap = max(late.values(), default=0)
    phase = run["phase"]["steady_admissions"]
    refill = run["refill"]

    def required_percent(duration):
        return 100 * gap / duration if duration > 0 else None

    return dict(
        target_tok_s=target,
        target_wall_s=limit,
        remaining_wall_s=gap,
        late_by_request_id_s=late,
        first12_first_sse_s=run["time_first_12"],
        rolling_s=phase["wall"],
        rolling_pending_sse_gap_s=phase["sse_gap_ge250_pending_s"],
        rolling_idle_slot_s=refill["sum_slot_s"],
        tail_one_inflight_s=run["tail_one_inflight"],
        tail_two_inflight_s=run["tail_two_inflight"],
        tail_at_most_five_s=run["tail_at_most_five"],
        required_rolling_only_reduction_pct=required_percent(phase["wall"]),
        required_early_fill_only_reduction_pct=required_percent(run["time_first_12"]),
        required_tail_at_most_five_only_reduction_pct=required_percent(run["tail_at_most_five"]),
    )


def read_speculation(path):
    verdict = json.loads(path.read_bytes())
    counters = verdict["counters"]
    grants, drafted, accepted = map(counters.__getitem__, ("drafts", "draft_tokens", "accepted"))
    if (not all(verdict[key] is True for key in ("complete", "per_id_exact", "hit_matches"))
            or not all(isfinite(value) and value == int(value) for value in (grants, drafted, accepted))
            or grants <= 0 or drafted != 7 * grants or not 0 <= accepted <= drafted):
        raise ValueError(f"invalid DSpark7 counters or incomplete requests in {path}")
    return dict(grants=int(grants), accepted_draft_tokens=int(accepted))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matched_stream_comparison", type=Path)
    parser.add_argument("--reference-verdict", type=Path)
    parser.add_argument("--candidate-verdict", type=Path)
    args = parser.parse_args()
    data = json.loads(args.matched_stream_comparison.read_bytes())
    if bool(args.reference_verdict) != bool(args.candidate_verdict):
        parser.error("supply both verdicts to load DSpark7 counters")
    if args.reference_verdict is not None:
        data["reference_speculation"] = read_speculation(args.reference_verdict)
        data["candidate_speculation"] = read_speculation(args.candidate_verdict)
    print(json.dumps(compare(data), indent=2))
