"""Check registration of the installed C75 runtime on the fixed image."""

import importlib
from pathlib import Path
import sys

import torch
import vllm_ascend.ops  # noqa: F401

checkout = Path(sys.argv[1]).resolve()
arm = sys.argv[2]
moe = importlib.import_module("vllm_ascend.ops.fused_moe.fused_moe")
if (Path(moe.__file__).resolve() != checkout / "vllm_ascend/ops/fused_moe/fused_moe.py"
        or not torch._C._dispatch_has_kernel_for_dispatch_key("vllm::xmd_c75_full_add", "PrivateUse1")):
    raise RuntimeError("fixed C75 NPU dispatch did not register")
if arm == "shadow":
    name = "hot32_c75_shadow"
    module = importlib.import_module(f"vllm_ascend.worker.v2.{name}")
    expected = checkout / "vllm_ascend/worker/v2" / f"{name}.py"
    if Path(module.__file__).resolve() != expected or not callable(module.C75Shadow.from_environment):
        raise RuntimeError("direct import resolved outside the fixed C75 shadow checkout")
    print("HOT32_C75_SHADOW_IMPORT_PASS")
print(f"HOT32_C75_RUNTIME_REGISTERED {arm}")
