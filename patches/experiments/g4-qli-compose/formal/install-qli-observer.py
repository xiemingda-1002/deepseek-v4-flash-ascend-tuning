"""Observe only actual completed aliases at indexer L2, after stock dispatch."""
import ast
from hashlib import sha256
import os
from pathlib import Path


def patch(source):
    tree = ast.parse(source)
    select, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "select_topk")
    end, = (node for node in select.body if isinstance(node, ast.Return)
            and isinstance(node.value, ast.Name) and node.value.id == "topk_idxs")
    source_lines = source.splitlines(keepends=True)
    source_lines[end.lineno - 1:end.lineno - 1] = ['''        if not torch.compiler.is_compiling() and qli is torch.ops.xmd_qli512.prefill:
            from .xmd_hot64_formal_qli_observer import record

            record(self.xmd_hot64_formal_qli_layer, query.shape[0])
''']
    joined = "".join(source_lines)
    anchor = "        self.ops = AscendIndexerOps(index_topk=self.index_topk)\n"
    if joined.count(anchor) != 1:
        raise ValueError("native Indexer owner does not expose its construction prefix")
    return joined.replace(anchor, anchor + "        self.ops.xmd_hot64_formal_qli_layer = prefix\n")


def install(model, helper, mode):
    if mode != "1":
        raise ValueError("composition observer requires QLI512 mode 1")
    indexer = model / "indexer.py"
    raw = indexer.read_text()
    changed = patch(raw)
    dest = model / "xmd_hot64_formal_qli_observer.py"
    if dest.exists():
        raise FileExistsError(dest)
    body = helper.read_bytes()
    compile(body, str(dest), "exec")
    compile(changed, str(indexer), "exec")
    dest.write_bytes(body)
    indexer.write_text(changed)
    print(f"HOT64_QLI_FORMAL_L2_OBSERVER_PASS indexer={sha256(raw.encode()).hexdigest()}", flush=True)


if __name__ == "__main__":
    install(Path("/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4"),
            Path("/xmd-g4-formal/observe-qli.py"), os.environ["DSV4_EXPERIMENT_HOT_SHARED_QLI"])
