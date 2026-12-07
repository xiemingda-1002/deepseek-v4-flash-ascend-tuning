"""Install the isolated fixed-R3 all-layer G4 source into a disposable checkout."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODULE = "vllm_ascend.models.deepseek_v4"
STOCK = {
    "attention/dsa_v1.py": "0c4d7f262bd9ce8e94c26cc5fe5a770b3658aa9532f3c4dc4ca3922a39b6978f",
    "models/deepseek_v4/indexer.py": "8f8c734a4bb1214c21146b5d1886d64a3330225a008c65ab4eb36d47362a4331",
    "worker/v2/model_runner.py": "7a21568818605967b588769065aa5d75ddbbdda107d05b0e24de562d359e5787",
    "worker/v2/model_states/default.py": "a6e85248dc3cee050630201374d3b7270831152e9b34241e563183960b944df8",
}
MODULE_FILES = {
    "runtime.py": "hot64_g4_all_layers.py",
    "startup.py": "hot64_g4_all_layer_startup.py",
    "release.py": "hot64_g4_all_layer_release.py",
    "weights-frozen.py": "hot64_g4_all_layer_weights.py",
    "scope-frozen.py": "hot64_c4_grouped_scope.py",
    "math-frozen.py": "hot64_c4_grouped_math.py",
    "warm.py": "hot64_c4_grouped_recovery.py",
    "config.py": "hot64_g4_config.py",
    "attention.py": "hot64_g4_activation_attention.py",
    "transport.py": "hot64_g4_activation_transport.py",
}


def edit(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected fixed R3 anchor: {old!r}")
    return source.replace(old, new)


def patch_dsa(source):
    source = edit(source, "import math\n",
                  f"import math\nfrom contextlib import nullcontext\nfrom {MODULE} import hot64_g4_all_layers as g4\n")
    old = '''        o_proj_input[:actual_tokens] = self._forward_attention(
            layer_name,
            hidden_states[:actual_tokens],
            kv_cache,
            layer_metadata,
            cache_is_prepared,
        )
'''
    source = edit(source, old, '''        g4_scope = nullcontext() if g4.MODE == "off" or torch.compiler.is_compiling() else g4.enter_layer(
            self, layer_name, actual_tokens, o_proj_input_shape[0], cache_is_prepared
        )
        with g4_scope as g4_layer:
            attn_result = self._forward_attention(
                layer_name,
                hidden_states[:actual_tokens],
                kv_cache,
                layer_metadata,
                cache_is_prepared,
            )
        o_proj_input[:actual_tokens] = attn_result
''')
    source = edit(source, '''        # o
        self._forward_o_proj(o_proj_input, output)
''', '''        # o
        if g4.MODE == "shadow" and g4_layer is not None:
            with g4.capture_projection(g4_layer):
                self._forward_o_proj(o_proj_input, output)
        else:
            self._forward_o_proj(o_proj_input, output)
''')
    native_projection = '''        else:
            o_proj_input = self._wo_a_bmm(o_proj_input)
            o_proj_input = o_proj_input.reshape(num_tokens, -1)
            output[...] = self.wo_b(o_proj_input)
'''
    source = edit(source, native_projection, '''        else:
            g4_shadow = (
                g4.current_layer() if g4.MODE == "shadow" and not torch.compiler.is_compiling() else None
            )
            native_inverse = o_proj_input if g4_shadow is not None else None
            o_proj_input = self._wo_a_bmm(o_proj_input)
            o_proj_input = o_proj_input.reshape(num_tokens, -1)
            if g4_shadow is not None:
                g4.finish_shadow(g4_shadow, native_inverse, o_proj_input)
            output[...] = self.wo_b(o_proj_input)
''')
    return edit(source, '''        with attention_transfer_window():
            result = attn_op(q, **attn_kwargs)[0]
''', '''        with attention_transfer_window():
            g4_layer = None if g4.MODE == "off" or torch.compiler.is_compiling() else g4.current_layer()
            if g4_layer is not None:
                return g4.attend(g4_layer, attn_op, attn_kwargs, q, qr, qr_pertoken_scale, cos, sin)
            result = attn_op(q, **attn_kwargs)[0]
''')


def patch_indexer(source):
    selector, = (node for node in ast.walk(ast.parse(source))
                 if isinstance(node, ast.FunctionDef) and node.name == "select_topk")
    operator = "qli"
    call, = (line for line in selector.body if isinstance(line, ast.Assign)
             and isinstance(line.value, ast.Call) and ast.unparse(line.value.func) == operator)
    if call.value.args or any(kw.arg is None for kw in call.value.keywords):
        raise ValueError("fixed Indexer selector ABI changed")
    args = "".join(f"                {kw.arg}={ast.unparse(kw.value)},\n" for kw in call.value.keywords)
    lines = source.splitlines(keepends=True)
    lines[call.lineno - 1:call.lineno - 1] = [f'''        from {MODULE} import hot64_g4_all_layers as g4

        frame = None if g4.MODE == "off" or torch.compiler.is_compiling() else g4.current_layer()
        if frame is not None:
            if qli is not torch.ops._C_ascend.npu_quant_lightning_indexer_v2:
                raise RuntimeError("committed G4 left the fixed native QLI dispatcher")
            return g4.select_topk(frame, {operator}, dict(
{args}            ), metadata)
''']
    return "".join(lines)


def patch_runner(source):
    old = "from vllm_ascend.worker.device_metadata import TargetDeviceMetadata\n"
    source = edit(source, old, old + f"from {MODULE}.hot64_c4_grouped_scope import mark_batch as g4_mark_batch, wave_scope as g4_wave_scope\n")
    source = edit(source, "        with dp_coordination_context:\n",
                  "        with dp_coordination_context, g4_wave_scope(\n"
                  "            self, scheduler_output, dummy_run=dummy_run, is_profile=is_profile,\n"
                  "        ):\n")
    old = "        return self._prepare_inputs_impl(scheduler_output, batch_req_state, batch_desc)\n"
    source = edit(source, old, "        g4_mark_batch(batch_desc, batch_req_state)\n" + old)
    old = "            join_nz_warm_thread()\n"
    return edit(source, old, old + f'''
        from {MODULE}.hot64_g4_all_layer_startup import install_weights as install_g4_weights

        install_g4_weights(self, load_dummy_weights)
''')


def patch_state(source):
    mark = "        self._prepare_decoder_replay(input_batch, cudagraph_mode, attn_groups, kv_cache_config)\n"
    return edit(source, mark, mark + f'''        from {MODULE} import hot64_g4_all_layers as g4

        if g4.MODE != "off":
            g4.prepare_wave(self, input_batch, cudagraph_mode, for_capture, attn_groups)
''')


def install(checkout, *, check_only, payload=HERE):
    root = checkout / "vllm_ascend"
    patches = dict(zip(STOCK, (patch_dsa, patch_indexer, patch_runner, patch_state)))
    changes = {}
    for relative, expected in STOCK.items():
        path = root / relative
        original = path.read_bytes()
        if sha256(original).hexdigest() != expected:
            raise ValueError(f"G4 requires fixed R3 source: {relative}")
        changes[path] = patches[relative](original.decode())
    modules = root / "models/deepseek_v4"
    for name, dest in MODULE_FILES.items():
        path = modules / dest
        if path.exists():
            raise ValueError(f"G4 target already exists: {dest}")
        changes[path] = (payload / name).read_text()
    for path, text in changes.items():
        compile(text, str(path), "exec")
    if not check_only:
        from graph_install import changes_for

        if (__import__("os").environ.get("XMD_HOT64_G4_ALL_LAYER_MODE") == "shadow"):
            changes.update(changes_for(root, payload / "graph.py"))
        for path, text in changes.items():
            path.write_text(text)
    print("HOT64_G4_ACTIVATION_ALL_LAYER_INSTALL_PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("disposable_fixed_r3_checkout", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    install(args.disposable_fixed_r3_checkout, check_only=args.check_only)
