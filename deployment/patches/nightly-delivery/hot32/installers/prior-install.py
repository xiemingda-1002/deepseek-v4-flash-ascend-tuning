"""Narrow shape reuse of the existing one-element BF16 add result."""
from pathlib import Path

p=Path("vllm_ascend/ops/fused_moe/fused_moe.py")
s=p.read_text()
anchor="import torch\n"
assert s.count(anchor)==1
s=s.replace(anchor,'import os\n\n'+anchor)
boundary='class AscendMoERunner('
assert s.count(boundary)==1
s=s.replace(boundary,'''_XMD_HOT32_C75 = os.getenv("XMD_HOT32_C75_ADD") == "1"


def _hot32_c75_shape(a, b):
    return (a.shape == b.shape and len(a.shape) == 2
            and a.shape[0] in (84, 88, 96) and a.shape[1] == 4096
            and a.dtype == b.dtype == torch.bfloat16
            and a.device == b.device and a.device.type == "npu"
            and a.is_contiguous() and b.is_contiguous())


'''+boundary)
old='''        if shared_output is not None:
            result = torch._foreach_add([shared_output], [fused_output])[0]'''
assert s.count(old)==1
s=s.replace(old,'''        if shared_output is not None:
            if _XMD_HOT32_C75 and _hot32_c75_shape(shared_output, fused_output):
                result = torch.add(shared_output, fused_output)
            else:
                result = torch._foreach_add([shared_output], [fused_output])[0]''')
compile(s,str(p),"exec")
p.write_text(s)
