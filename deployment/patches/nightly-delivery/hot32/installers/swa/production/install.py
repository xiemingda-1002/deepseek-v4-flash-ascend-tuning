"""Install a bounded SWA writer into a disposable, pinned R3 source tree."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SWA = HERE.parent
ATTN = "vllm_ascend/worker/v2/attn_utils.py"
DSA = "vllm_ascend/attention/dsa_v1.py"
KERNEL_WARMUP = "vllm_ascend/model_executor/warmup/kernel_warmup.py"
PRECOMPILE = "vllm_ascend/model_executor/warmup/xmd_hot32_swa_slot_keys.py"
PINNED = {
    KERNEL_WARMUP: "d554c7a41804821e042807d2113ae4006d019c0ec4d54d9767f8826a60ac68e5",
    ATTN: "0aeee500d1ea4b6301605fcc06fc5ce9720bf1b59952ba81b4cbfeecc3ea0130",
    DSA: "ec7fc82f7ea36e4c1b5cad8ddc4d0d47d52646bf755f50126c4055558fb351d0",
}
SCOPE = "vllm_ascend/worker/v2/xmd_hot32_swa_production.py"
WRITER = "vllm_ascend/attention/xmd_swa_slot_direct.py"
CORE = "vllm_ascend/attention/xmd_swa_slot_core.py"


def one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"fixed R3 patch anchor differs: {old!r}")
    return text.replace(old, new)


def patch_attn(text):
    text = one(text, "from vllm_ascend.ascend_config import",
               "from vllm_ascend.worker.v2.xmd_hot32_swa_production import target_builder\n"
               "from vllm_ascend.ascend_config import")
    # Target dispatch is distinct from the capture branch above it.
    call = """                    metadata = attn_metadata_builder.build(
                        common_prefix_len=0,
                        common_attn_metadata=variant_common,
                        **attn_metadata_extra_kwargs,
                    )
"""
    guard = """                    if (i == 3 and full_graph_mode and num_tokens in (88, 96)
                            and type(attn_metadata_builder).__name__ == "AscendDSASWAMetadataBuilder"
                            and attn_metadata_builder.compressor_ratio == 1 and len(variant_names) == 23):
                        with target_builder(attn_metadata_builder):
"""
    active_call = "".join("        " + line for line in call.splitlines(keepends=True))
    stock_call = "".join("    " + line for line in call.splitlines(keepends=True))
    return one(text, call, guard + active_call + "                    else:\n" + stock_call)


def patch_dsa(text, blocks):
    text = one(text, "import torch\n",
               "import torch\n"
               "from vllm_ascend.worker.v2.xmd_hot32_swa_production import "
               "is_target_builder, note_live_writer\n")
    start = text.index("class AscendDSASWAMetadataBuilder(")
    stop = text.index("class AscendDSAIndexerMetadataBuilder(", start)
    sw = text[start:stop]
    stock = """        if formatted_slot_mapping is None:
            formatted_slot_mapping = get_dsa_attn_kv_plan(self.vllm_config).format_dsa_slot_mapping(
                common.slot_mapping[:num_input_tokens], self.storage_block_size
            )
        self.slot_mapping[:num_input_tokens].copy_(formatted_slot_mapping[:num_input_tokens])
"""
    active = """        direct = False
        if formatted_slot_mapping is None:
            plan = get_dsa_attn_kv_plan(self.vllm_config)
            source = common.slot_mapping[:num_input_tokens]
            if (is_target_builder(self) and self.num_prefills == 0
                    and self.num_actual_tokens == num_input_tokens
                    and self.storage_block_size == {blocks}.get(num_input_tokens)
                    and plan.requires_block_offset_slots
                    and source.storage_offset() == 3 * 16384
                    and self.slot_mapping.shape == (16384, 2)):
                from .xmd_swa_slot_direct import encode_swa_direct
                direct = encode_swa_direct(
                    source, self.storage_block_size, self.slot_mapping[:num_input_tokens]
                )
                if direct:
                    note_live_writer(num_input_tokens, self.storage_block_size)
            if not direct:
                formatted_slot_mapping = plan.format_dsa_slot_mapping(source, self.storage_block_size)
        if not direct:
            self.slot_mapping[:num_input_tokens].copy_(formatted_slot_mapping[:num_input_tokens])
""".format(blocks=dict(sorted(blocks.items())))
    return text[:start] + one(sw, stock, active) + text[stop:]


def admitted_blocks(shadow):
    """Rebuild the sealed eight-rank shadow using the original acceptance entry."""
    result = json.loads((shadow / "result.json").read_bytes())
    if result != {"phase": "complete", "status": 0}:
        raise ValueError("SWA shadow lacks a successful terminal receipt")
    manifest = (shadow / "input.sha256").read_bytes()
    if manifest != (SWA / "shadow" / "preflight" / "input.sha256").read_bytes():
        raise ValueError("live SWA receipt uses a different preflighted kit")
    for line in manifest.decode().splitlines():
        digest, relative = line.split("  ", 1)
        path = (shadow / relative).resolve()
        if not path.is_relative_to(shadow.resolve()) or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"sealed SWA shadow input differs: {relative}")
    verifier = shadow / "verify-swa.py"
    if verifier.read_bytes() != (SWA / "shadow" / "verify_swa.py").read_bytes():
        raise ValueError("sealed SWA verifier differs from the original acceptance entry")
    check = runpy.run_path(str(verifier))["verify"]
    live = check(shadow / "markers", shadow / "time-namespaces.log",
                 shadow / "case", shadow / "results" / "paired" / "prewarm")
    if json.loads((shadow / "nested-metadata.json").read_bytes()) != json.loads(json.dumps(live)):
        raise ValueError("live SWA shadow differs from the eight-rank recheck")
    hashes = live["standalone"]["source_hashes"]
    for key, path in (("swa-direct/swa_slot.py", SWA / "swa_slot.py"),
                      ("dsa_slot_format.py", SWA.parent / "dsa_slot_format.py")):
        if sha256(path.read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(f"production kernel differs from the measured source: {key}")
    return {int(rows): wave["storage_block"] for rows, wave in live["shadow"]["waves"].items()}


def stage(root, blocks, check_only):
    if set(blocks) != {88, 96} or any(block not in {8, 32, 128} for block in blocks.values()):
        raise ValueError("SWA production requires both independently admitted shape/block pairs")
    sources = {}
    for file, digest in PINNED.items():
        source = (root / file).read_bytes()
        if sha256(source).hexdigest() != digest:
            raise ValueError(f"fixed R3 source differs: {file}")
        sources[file] = source.decode()

    hook = "    dspark_registered = _register_dspark_swa_indices_warmup(worker)\n"
    compile_keys = (
        "    from vllm_ascend.model_executor.warmup.xmd_hot32_swa_slot_keys import compile_slots\n"
        f"    compile_slots(worker, {dict(sorted(blocks.items()))!r})\n\n"
    )
    outputs = {
        KERNEL_WARMUP: one(sources[KERNEL_WARMUP], hook, compile_keys + hook),
        PRECOMPILE: (HERE / "warmup.py").read_text(),
        ATTN: patch_attn(sources[ATTN]),
        DSA: patch_dsa(sources[DSA], blocks),
        SCOPE: (HERE / "scope.py").read_text(),
        WRITER: (SWA / "swa_slot.py").read_text(),
        CORE: (SWA.parent / "dsa_slot_format.py").read_text(),
    }
    for file in (SCOPE, WRITER, CORE, PRECOMPILE):
        if (root / file).exists():
            raise FileExistsError(root / file)
    for file, source in outputs.items():
        compile(source, file, "exec")
    if not check_only:
        for file, source in outputs.items():
            (root / file).write_text(source)
    return outputs


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for argument in ("root", "shadow_root"):
        cli.add_argument(argument, type=Path)
    cli.add_argument("--check-only", action="store_true")
    opt = cli.parse_args()
    blocks = admitted_blocks(opt.shadow_root)
    stage(opt.root, blocks, opt.check_only)
    print("HOT32_SWA_GROUP3_PRODUCTION_PASS", json.dumps(blocks, sort_keys=True))
