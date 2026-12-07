"""Install the existing C75 add only for fixed R3 target FULL Q88/Q96."""

import argparse
import hashlib
from pathlib import Path


MOE = "ops/fused_moe/fused_moe.py"
GRAPH = "worker/v2/aclgraph_utils.py"
MODULE = "worker/v2/hot32_c75_shadow.py"
STOCK = {
    MOE: "d4dfab36e66bd0a2ab9d78b9a867335adfc8cf0c418c93b34f5ccef63df00e27",
    GRAPH: "72fde689eb293b9027dbbfecff74b70a1b244f5d6666d5daa5a0ae50473c2383",
}


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"frozen source anchor missing: {old!r}")
    return source.replace(old, new)


def frozen(root, name):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != STOCK[name]:
        raise ValueError(f"fixed R3 fingerprint differs: {name}")
    return data.decode()


def patch_moe(source, prior):
    begin = prior.index("def _hot32_c75_shape(a, b):")
    end = prior.index("\n\n\n'''", begin)
    guard = once(prior[begin:end], "(84, 88, 96)", "(88, 96)")
    source = once(source, "import torch\n", "import os\nimport re\n\nimport torch\n")
    dispatch = '''
_XMD_C75_FULL_ARM = os.getenv("XMD_HOT32_C75_FULL_ARM", "off")
_XMD_C75_CAPTURE_LOGGED = set()


def _xmd_c75_full_add(shared: torch.Tensor, routed: torch.Tensor, layer: int) -> torch.Tensor:
    # The backbone shares one symbolic graph across eager and capture shapes.
    from vllm.forward_context import get_forward_context
    from vllm.config import CUDAGraphMode

    if (not _hot32_c75_shape(shared, routed)
            or not torch.npu.is_current_stream_capturing()
            or get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
            or _EXTRA_CTX.is_draft_model):
        return torch._foreach_add([shared], [routed])[0]
    candidate = torch.add(shared, routed)
    rows = shared.size(0)
    if layer == 0 and rows not in _XMD_C75_CAPTURE_LOGGED:
        from vllm.logger import logger

        logger.info("XMD_C75_TARGET_ADD_CAPTURE arm=%s rows=%d", _XMD_C75_FULL_ARM, rows)
        _XMD_C75_CAPTURE_LOGGED.add(rows)
    if _XMD_C75_FULL_ARM == "candidate":
        return candidate
    from vllm_ascend.worker.v2.hot32_c75_shadow import active

    stock = torch._foreach_add([shared], [routed])[0]
    shadow = active()
    if shadow is not None:
        shadow.record(layer, stock, candidate)
    return stock


def _xmd_c75_full_add_fake(shared: torch.Tensor, routed: torch.Tensor, layer: int) -> torch.Tensor:
    return torch.empty_like(shared)


if _XMD_C75_FULL_ARM in ("candidate", "shadow"):
    direct_register_custom_op(
        op_name="xmd_c75_full_add", op_func=_xmd_c75_full_add,
        fake_impl=_xmd_c75_full_add_fake, mutates_args=[], dispatch_key="PrivateUse1",
    )


'''
    source = once(source, "class AscendMoERunner(", guard + "\n\n\n" + dispatch + "class AscendMoERunner(")
    source = once(source, "        self._gate = gate\n",
                  '''        self._gate = gate
        name = layer_name if isinstance(layer_name, str) else ""
        match = re.fullmatch(r"(?:.*\.)?layers\.(\d+)\.mlp\.experts", name)
        self._xmd_c75_layer = int(match[1]) if match else -1
''')
    old = '''        if shared_output is not None:
            result = torch._foreach_add([shared_output], [fused_output])[0]
'''
    return once(source, old, '''        if shared_output is not None:
            if _XMD_C75_FULL_ARM != "off" and 0 <= self._xmd_c75_layer < 43:
                result = torch.ops.vllm.xmd_c75_full_add(shared_output, fused_output, self._xmd_c75_layer)
            else:
                result = torch._foreach_add([shared_output], [fused_output])[0]
''')


def patch_graph(source):
    source = once(source, 'from contextlib import contextmanager\n',
                  'from contextlib import contextmanager, nullcontext\n')
    source = once(source, '        self.model_runner = model_runner\n',
                  '''        self.model_runner = model_runner
        from .hot32_c75_shadow import C75Shadow

        self._c75_shadow = C75Shadow.from_environment()
''')
    source = once(source, '''                return self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                return self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()
''', '''                result = self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                result = self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()
        if self._c75_shadow is not None:
            self._c75_shadow.check(num_tokens, attn_metadata)
        return result
''')
    return once(source, "            with communicator_switch():\n",
                "            scope = self._c75_shadow.capture() if self._c75_shadow is not None else nullcontext()\n"
                "            with communicator_switch(), scope:\n")


def install(root, arm):
    root = root / "vllm_ascend"
    data = frozen(root, MOE)
    graph = frozen(root, GRAPH)
    prior = Path(__file__).with_name("prior-install.py").read_text()
    outputs = {MOE: patch_moe(data, prior)}
    if arm == "shadow":
        outputs[GRAPH] = patch_graph(graph)
        outputs[MODULE] = Path(__file__).with_name("c75-shadow.py").read_text()
        if (root / MODULE).exists():
            raise ValueError("C75 shadow already exists")
    for name, source in outputs.items():
        compile(source, name, "exec")
    for name, source in outputs.items():
        (root / name).write_text(source)
    print(f"HOT32_C75_FULL_INSTALL_PASS {arm}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("arm", choices=("off", "candidate", "shadow"))
    args = parser.parse_args()
    install(args.checkout, args.arm)
