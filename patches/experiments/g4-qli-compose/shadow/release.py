"""Require exact, fixed-capacity evidence before the active path can load."""
from hashlib import sha256
import json
import os
from pathlib import Path


def check_release(receipt, pages):
    shapes = (8355, 8363)
    if (receipt.get("status") != "all_layer_active_authorized"
            or receipt.get("pages") != pages or receipt.get("subgroup_buffer_mib") != 96
            or receipt.get("architecture") != "native_q_g4_two_a2a_v1"
            or receipt.get("shapes") != {str(rows): 8 for rows in shapes}
            or receipt.get("layers") != list(range(2, 43, 2))
            or receipt.get("native_full_graph_buckets") != [88, 96]
            or receipt.get("shadow_checks_exact") is not True or receipt.get("stock_output") is not True
            or receipt.get("new_preemptions") != 0
            or receipt.get("composition", {}).get("qli_mode") != 1
            or receipt.get("composition", {}).get("alias_prefill_rows") != [4259, 4267]
            or receipt.get("composition", {}).get("native_g4_rows") != [8355, 8363]):
        raise ValueError("active requires exact all-layer Q8355/Q8363 at the same actual capacity")
    return pages


def install_authorization(kit):
    from config import PAGES

    path = Path("/xmd-g4-approved.json")
    data = path.read_bytes()
    receipt = json.loads(data)
    check_release(receipt, PAGES)
    if (os.getenv("DSV4_EXPERIMENT_HOT_SHARED_QLI") != "1"
            or receipt["composition"] != json.loads((kit / "composition.json").read_bytes())):
        raise ValueError("release was not bound to the admitted native64/alias32 composition")
    if receipt["kit_sha256"] != sha256((kit / "input.sha256").read_bytes()).hexdigest():
        raise ValueError("shadow evidence came from a different frozen kit")
    os.environ["XMD_HOT64_G4_RELEASE_SHA256"] = sha256(data).hexdigest()


def validate_release():
    from .hot64_g4_config import PAGES

    if os.getenv("DSV4_EXPERIMENT_HOT_SHARED_QLI") != "1":
        raise ValueError("active composition does not allow changing the admitted QLI mode")
    data = Path("/xmd-g4-approved.json").read_bytes()
    if sha256(data).hexdigest() != os.getenv("XMD_HOT64_G4_RELEASE_SHA256"):
        raise ValueError("active native dispatch could not verify its shadow receipt")
    return check_release(json.loads(data), PAGES)
