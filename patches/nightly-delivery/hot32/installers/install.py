"""Apply only the opt-in registry extension to a disposable fixed R3 tree."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path


HOST = "vllm_ascend/model_executor/warmup/kernel_warmup.py"
PAYLOAD = "vllm_ascend/model_executor/warmup/xmd_dflash_prefill_keys.py"
STOCK = {
    HOST: "f008fbe8658d3db51ee1029192154c7af8f5eb195439c510659ed8b9bc704484",
    "vllm_ascend/ops/triton/ascend_jit_warmup.py":
        "ed7e13aa886fc14932e2fb9dfe535b90a00f813a471812cb687fa283a7b9a838",
    "vllm_ascend/ops/triton/v2/spec_decode/prepare_dflash_inputs.py":
        "5a3e4db9852a33d6141b430d46aeb522c3cef5964e1910db53c73d1416fabae4",
}
HELPER = "vllm/model_executor/warmup/jit_warmup_triton_helper.py"
HELPER_SHA = "18114c5be1df384303377f6177ab413d0e7e8ceb53ae33373774bc45111e9a2e"
JIT_SHA = "ae77892fa64fedb5209101beba757adaa3f3c46329a1131346f1fb454799e0b8"
INJECT = """    import os

    if os.getenv("XMD_DFLASH_PREFILL_WARMUP") == "1":
        from vllm_ascend.model_executor.warmup.xmd_dflash_prefill_keys import register

        register(worker, registry)
"""


def pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected fixed R3 source SHA for {path.name}")
    return raw.decode()


def verify_compiler(jit, helper):
    nodes = {node.name: node for node in ast.parse(jit).body if isinstance(node, ast.ClassDef)}
    warmup, = [method for method in nodes["KernelInterface"].body
               if isinstance(method, ast.FunctionDef) and method.name == "warmup"]
    run, = [method for method in nodes["JITFunction"].body
            if isinstance(method, ast.FunctionDef) and method.name == "run"]
    calls = [node for node in ast.walk(warmup) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "run"]
    if len(calls) != 1 or not any(kw.arg == "warmup" and isinstance(kw.value, ast.Constant)
                                   and kw.value.value is True for kw in calls[0].keywords):
        raise ValueError("Triton warmup lacks native compile-only flag")
    launch_groups = [body for body in run.body if isinstance(body, ast.If)
                     and isinstance(body.test, ast.UnaryOp) and isinstance(body.test.op, ast.Not)
                     and isinstance(body.test.operand, ast.Name) and body.test.operand.id == "warmup"]
    kernel_calls = [n for n in ast.walk(run) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "run"]
    if len(launch_groups) != 1 or len(kernel_calls) != 1 or kernel_calls[0] not in set(ast.walk(launch_groups[0])):
        raise ValueError("native Triton launch did not stay behind the warmup guard")
    if "class TritonWarmupTensor:" not in helper:
        raise ValueError("fixed compile-only pointer metadata class is missing")


def install(ascend, vllm, jit, *, check_only=False):
    sources = {name: pinned(ascend / name, sha) for name, sha in STOCK.items()}
    verify_compiler(pinned(jit, JIT_SHA), pinned(vllm / HELPER, HELPER_SHA))
    module = (ascend / PAYLOAD)
    if module.exists():
        raise FileExistsError(module)
    anchor = "    dspark_registered = _register_dspark_swa_indices_warmup(worker)\n"
    source = sources[HOST]
    if source.count(anchor) != 1:
        raise ValueError("fixed registry anchor changed")
    outputs = {ascend / HOST: source.replace(anchor, INJECT + "\n" + anchor),
               module: Path(__file__).with_name("warmup.py").read_text()}
    for path, content in outputs.items():
        compile(content, str(path), "exec")
    if not check_only:
        for path, content in outputs.items():
            path.write_text(content)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ascend", type=Path)
    cli.add_argument("vllm", type=Path)
    cli.add_argument("triton_jit", type=Path)
    cli.add_argument("--check-only", action="store_true")
    options = cli.parse_args()
    install(options.ascend, options.vllm, options.triton_jit, check_only=options.check_only)
    print("fixed R3 DFlash compile-only source and API verified")
