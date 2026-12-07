"""Observe completed formal activations after the original shadow-bound installation."""
from hashlib import sha256
import os
from pathlib import Path


def install(kit, model, observer, mode):
    runtime = model / "hot64_g4_all_layers.py"
    frozen = (kit / "runtime.py").read_bytes()
    if mode == "off":
        if runtime.exists():
            raise ValueError("stock formal arm unexpectedly contains the activated runtime")
        print("HOT64_G4_FORMAL_OBSERVER stock-no-runtime", flush=True)
        return
    if mode != "active" or runtime.read_bytes() != frozen:
        raise ValueError("formal observer requires byte-identical shadow-bound runtime before instrumentation")

    # Insert after the original committed-layer count guard. The original
    # control flow, marker, metadata, kernels and dispatch remain authoritative.
    anchor = '    if MODE == "active":\n        only_once = getattr(finish_wave, "_recorded", set())\n'
    edit = '''    if MODE == "active":
        from .hot64_g4_formal_observer import record

        record(witness)
        only_once = getattr(finish_wave, "_recorded", set())
'''
    stock = frozen.decode()
    if stock.count(anchor) != 1:
        raise ValueError("fixed post-activation observation anchor changed")
    amended = stock.replace(anchor, edit)
    if amended.replace(edit, anchor) != stock:
        raise ValueError("observer changed content outside its post-activation hook")
    helper = model / "hot64_g4_formal_observer.py"
    if helper.exists():
        raise FileExistsError(helper)
    helper_body = observer.read_bytes()
    compile(amended, str(runtime), "exec")
    compile(helper_body, str(helper), "exec")
    helper.write_bytes(helper_body)
    runtime.write_text(amended)
    print(f"HOT64_G4_FORMAL_OBSERVER active source={sha256(frozen).hexdigest()}"
          f" observed={sha256(amended.encode()).hexdigest()} helper={sha256(helper_body).hexdigest()}", flush=True)


if __name__ == "__main__":
    install(Path("/xmd-c4-kit"), Path("/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4"),
            Path("/xmd-g4-formal/observe.py"), os.environ["XMD_HOT64_G4_ALL_LAYER_MODE"])
