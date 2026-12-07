"""Check fixed R3 artifacts and install the opt-in observer into disposable roots."""

import argparse
from hashlib import sha256
from pathlib import Path

RUNNER = "vllm/v1/worker/gpu/model_runner.py"
VERIFIER = "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py"
HELPER = "vllm/v1/worker/gpu/spec_decode/xmd_dspark_observer.py"
PINNED_UPSTREAM = {
    RUNNER: "5240fe8d62d403e466a4aa07a28fb7af5c0f1e9b9c3bb08c4003185bde461f87",
    VERIFIER: "25759f98e8aace9a556bc4252c206f246535f0536ebc919f97e097f92a72066a",
}
PINNED_ASCEND = {
    "vllm_ascend/worker/v2/model_runner.py": "7a21568818605967b588769065aa5d75ddbbdda107d05b0e24de562d359e5787",
    "vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py": "07120338bb05a8116ff6ba164b02bc69aae742db5fe256a189a4c5553505d33d",
    "vllm_ascend/patch/worker/patch_triton.py": "e46acf8d83e5895c38b0c3476fc608e4a64d228c09aa503f317cd1edbdf72681",
    "vllm_ascend/ops/triton/v2/spec_decode/resample.py": "7212ad50ae7a622be36c501ac82b3fda9e44a62736553607ea3e26dd32ee7d7b",
}
IMPORT = "from vllm.v1.worker.gpu.spec_decode import xmd_dspark_observer\n"
REPLAY = "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n"
MARK = """            if xmd_dspark_observer.enabled() and not dummy_run and not is_profile:
                xmd_dspark_observer.arm(self, input_batch, scheduler_output)
"""
RETURN = "        return SamplerOutput(\n            sampled_token_ids=sampled,\n"
CAPTURE = """        if xmd_dspark_observer.enabled():
            xmd_dspark_observer.observe(
                self, input_batch, logits.shape, draft_logits, invalid_drafts,
                draft_sampled, pos, sampled, num_sampled, num_rejected,
            )

"""


def once(code, anchor, new):
    if code.count(anchor) != 1:
        raise ValueError(f"expected single fixed source anchor {anchor!r}")
    return code.replace(anchor, new)


def checked(root, pinned):
    sources = {}
    for name, expected in pinned.items():
        raw = (root / name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"fixed R3 source SHA mismatch for {name}")
        sources[name] = raw.decode()
    return sources


def stage(upstream, ascend, check_only):
    src = checked(upstream, PINNED_UPSTREAM)
    checked(ascend, PINNED_ASCEND)
    if (upstream / HELPER).exists():
        raise ValueError("observer helper already exists")
    outputs = {
        RUNNER: once(
            once(src[RUNNER], "from vllm.config import VllmConfig\n", IMPORT + "from vllm.config import VllmConfig\n"),
            REPLAY, REPLAY + MARK,
        ),
        VERIFIER: once(
            once(src[VERIFIER], "from vllm.config import SpeculativeConfig\n", IMPORT + "from vllm.config import SpeculativeConfig\n"),
            RETURN, CAPTURE + RETURN,
        ),
        HELPER: Path(__file__).with_name("observer.py").read_text(),
    }
    for name, code in outputs.items():
        compile(code, name, "exec")
    if not check_only:
        for name, code in outputs.items():
            (upstream / name).write_text(code)
    for name, code in outputs.items():
        print(sha256(code.encode()).hexdigest(), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("ascend", type=Path)
    parser.add_argument("--check", action="store_true", help="validate without writing source")
    args = parser.parse_args()
    stage(args.upstream, args.ascend, args.check)
