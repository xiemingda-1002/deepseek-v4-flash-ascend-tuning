"""Read-only first-divergence observation for exact R3 greedy DSpark7 FULL."""

import json
import logging
import os
from hashlib import sha256
from pathlib import Path
from string import hexdigits

VOCAB = 129280
MAX_CONTEXT = 35072
WIDTH = 8
SCHEMA = "r3-dspark7-full-consumed-target-v1"
_LOG = logging.getLogger(__name__)


def _settings():
    directory = os.environ.get("XMD_DSPARK_OBSERVE_DIR")
    if not directory:
        return None
    path = Path(directory)
    prefix = os.environ.get("XMD_DSPARK_OBSERVE_ID_PREFIX", "")
    limit = int(os.environ.get("XMD_DSPARK_OBSERVE_WAVES", "4"))
    skip = int(os.environ.get("XMD_DSPARK_OBSERVE_SKIP", "0"))
    shape = int(os.environ.get("XMD_DSPARK_OBSERVE_Q", "0"))
    wanted = os.environ.get("XMD_DSPARK_OBSERVE_COHORT", "").lower()
    scan = int(os.environ.get("XMD_DSPARK_OBSERVE_SCAN", "16"))
    if (not path.is_absolute() or not path.is_dir() or not prefix or not 1 <= limit <= 4
            or not 0 <= skip <= 512 or shape not in (0, 88, 96) or not 1 <= scan <= 32
            or (wanted and (len(wanted) != 64 or any(c not in hexdigits for c in wanted)
                            or limit != 1 or skip != 0))
            or os.environ.get("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION") != "1"):
        raise ValueError("invalid opt-in DSpark observation configuration")
    return path, prefix, limit, skip, shape, wanted, scan


_SETTINGS = _settings()
_capture = None


def enabled():
    return _SETTINGS is not None and (_capture is None or not _capture.done)


def _eligible_batch(batch, prefix, shape):
    rows = int(batch.num_tokens)
    if (rows not in (88, 96) or shape not in (0, rows) or batch.has_prefill
            or batch.has_structured_output_reqs):
        return False
    count = rows // WIDTH
    return (
        batch.num_reqs == batch.num_reqs_after_padding == count
        and batch.num_tokens_after_padding == rows
        and batch.num_draft_tokens == count * (WIDTH - 1)
        and tuple(batch.num_draft_tokens_per_req) == (WIDTH - 1,) * count
        and tuple(batch.num_scheduled_tokens) == (WIDTH,) * count
        and tuple(batch.cu_num_logits_np) == tuple(range(0, rows + 1, WIDTH))
        and len(batch.req_ids) == len(set(batch.req_ids)) == count
        and all(req.startswith(prefix) for req in batch.req_ids)
    )


def arm(runner, batch, scheduler_output):
    global _capture
    directory, prefix, limit, skip, shape, wanted, scan = _SETTINGS
    config = runner.speculative_config
    if (config is None or config.method != "dspark" or config.num_speculative_tokens != WIDTH - 1
            or runner.dp_size != 1 or runner.dcp_size != 1 or runner.pcp_manager is not None
            or not runner.is_last_pp_rank or runner.parallel_config.pipeline_parallel_size != 1
            or runner.batch_sharder is not None or scheduler_output.scheduled_new_reqs
            or not _eligible_batch(batch, prefix, shape)):
        return
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    if group.world_size != 8 or group.rank_in_group != 0:
        return
    if _capture is None:
        _capture = Capture(directory, limit, skip, wanted, scan)
    batch._xmd_dspark_full_replay = True


def observe(verifier, batch, logits_shape, draft_logits, invalid_drafts,
            consumed, positions, sampled, num_sampled, num_rejected):
    if not getattr(batch, "_xmd_dspark_full_replay", False):
        return
    del batch._xmd_dspark_full_replay
    if (tuple(logits_shape) != (batch.num_tokens, VOCAB) or draft_logits is not None
            or invalid_drafts is not None or verifier.watermark_key is not None
            or verifier.synthetic_conditional_rates is not None or verifier.use_block_verification
            or verifier.enable_adaptive_verification or verifier.num_speculative_steps != WIDTH - 1):
        return
    states = verifier.sampler.sampling_states
    slots = list(map(int, batch.idx_mapping_np))
    if any(states.temperature.np[slot] != 0.0 for slot in slots):
        return
    _capture.record(verifier.sampler.req_states, batch, slots, consumed, positions,
                    sampled, num_sampled, num_rejected)


def _cpu(tensor):
    return tensor.detach().cpu()


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def cohort_selector(q, request_positions):
    key = json.dumps([q, list(request_positions)], separators=(",", ":"), ensure_ascii=False)
    return sha256(key.encode()).hexdigest()


class Capture:
    def __init__(self, directory, limit, skip, wanted="", scan=16):
        self.directory = directory
        self.limit = limit
        self.skip = skip
        self.wanted = wanted
        self.scan = scan
        self.waves = []
        self.done = (directory / "rank0.json").exists()

    def _publish(self, error=None):
        receipt = {"schema": SCHEMA, "rank": 0, "limit": self.limit,
                   "complete": error is None and len(self.waves) == self.limit,
                   "error": error, "waves": self.waves}
        self.done = True
        temporary = self.directory / f".rank0-{os.getpid()}.tmp"
        try:
            with temporary.open("x") as stream:
                json.dump(receipt, stream, separators=(",", ":"))
                stream.write("\n")
            # A reused directory must never overwrite the original receipt.
            os.link(temporary, self.directory / "rank0.json")
        except OSError:
            _LOG.exception("failed to publish DSpark observer receipt")
        finally:
            temporary.unlink(missing_ok=True)

    def record(self, req_states, batch, slots, consumed, positions, sampled, num_sampled, num_rejected):
        if self.done:
            return
        if self.skip:
            self.skip -= 1
            return
        try:
            pos = None
            if self.wanted:
                self.scan -= 1
                pos = _cpu(positions).tolist()
                selected = cohort_selector(batch.num_tokens, zip(batch.req_ids, pos[::WIDTH]))
                if selected != self.wanted:
                    if self.scan == 0:
                        self._publish("exact ordered request/position selector not seen within scan bound")
                    return
            wave = read_wave(req_states, batch, slots, consumed, positions, sampled, num_sampled,
                             num_rejected, prefetched_positions=pos)
        except Exception as error:
            _LOG.exception("DSpark observation failed; closing this diagnostic window")
            self._publish(f"{type(error).__name__}: {error}")
            return
        self.waves.append(wave)
        if len(self.waves) == self.limit:
            self._publish()


def read_wave(req_states, batch, slots, consumed, positions, sampled, num_sampled, num_rejected,
              *, prefetched_positions=None):
    rows, count = batch.num_tokens, batch.num_reqs
    _check(tuple(consumed.shape) == tuple(positions.shape) == (rows,), "gather shape")
    _check(tuple(sampled.shape) == (count, WIDTH), "target output shape")
    _check(tuple(num_sampled.shape) == tuple(num_rejected.shape) == (count,), "count shape")
    _check(len(slots) == len(set(slots)) == count and min(slots) >= 0, "request slot map")
    _check(req_states.total_len.gpu.shape[0] <= 1024, "state length slab too large")
    ids = _cpu(consumed).tolist()
    pos = _cpu(positions).tolist() if prefetched_positions is None else prefetched_positions
    accepted_counts, rejected = _cpu(num_sampled).tolist(), _cpu(num_rejected).tolist()
    lengths = _cpu(req_states.total_len.gpu).tolist()
    query_ends = _cpu(batch.seq_lens).tolist()
    history = req_states.all_token_ids.gpu
    target = _cpu(sampled)
    requests = []
    for index, (request, slot) in enumerate(zip(batch.req_ids, slots)):
        start = index * WIDTH
        anchor, *draft = ids[start:start + WIDTH]
        first_pos = pos[start]
        n = accepted_counts[index]
        _check(1 <= n <= WIDTH and rejected[index] == WIDTH - n, "stock greedy count")
        _check(0 <= anchor < VOCAB and all(0 <= token < VOCAB for token in draft), "proposal ids")
        _check(pos[start:start + WIDTH] == list(range(first_pos, first_pos + WIDTH)), "positions")
        _check(0 < batch.prefill_len_np[index] <= first_pos < MAX_CONTEXT, "decode history bounds")
        _check(first_pos + 1 == lengths[slot] and first_pos + WIDTH == query_ends[index], "anchor/history length")
        tokens = _cpu(history[slot, :first_pos + 1]).numpy().astype("<i4", copy=False)
        _check(tokens.shape == (first_pos + 1,) and int(tokens[-1]) == anchor, "stock committed history anchor")
        _check(bool(((0 <= tokens) & (tokens < VOCAB)).all()), "committed history tokens")
        winners = target[index, :n].tolist()
        _check(all(0 <= token < VOCAB for token in winners), "target token ids")
        _check(winners[:n - 1] == draft[:n - 1], "stock accepted prefix")
        _check(n == WIDTH or winners[-1] != draft[n - 1], "stock first rejection")
        requests.append({"id": request, "position": first_pos, "prefill_tokens": int(batch.prefill_len_np[index]),
                         "history_sha256": sha256(tokens.tobytes()).hexdigest(), "anchor": anchor,
                         "draft": draft, "target": winners, "num_rejected": rejected[index]})
    selector = cohort_selector(rows, ((row["id"], row["position"]) for row in requests))
    return {"q": rows, "selector": selector, "requests": requests}
