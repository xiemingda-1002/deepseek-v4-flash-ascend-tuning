"""Add shadow-only graph evidence after native replay and metadata cleanup."""
from hashlib import sha256

SOURCE = "worker/v2/aclgraph_utils.py"
SHA = "72fde689eb293b9027dbbfecff74b70a1b244f5d6666d5daa5a0ae50473c2383"
NATIVE = """            if use_updatable_graph(attn_backend):
                return self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                return self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()
"""
CAPTURE = """            if use_updatable_graph(attn_backend):
                result = self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                result = self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()
        from vllm_ascend.worker.v2.xmd_hot64_g4_capacity_graph import record

        record(self, desc)
        return result
"""


def changes_for(root, module):
    path = root / SOURCE
    data = path.read_bytes()
    if sha256(data).hexdigest() != SHA or data.decode().count(NATIVE) != 1:
        raise ValueError("expected the fixed shared native graph dispatch source")
    source = data.decode().replace(NATIVE, CAPTURE)
    helper = path.with_name("xmd_hot64_g4_capacity_graph.py")
    if helper.exists():
        raise FileExistsError(helper)
    body = module.read_text()
    compile(source, str(path), "exec")
    compile(body, str(helper), "exec")
    return {path: source, helper: body}
