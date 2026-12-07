#!/usr/bin/env bash
set -euo pipefail
export XMD_C4_REAL_CLI
XMD_C4_REAL_CLI=$(command -v vllm)
export PATH="/xmd-c4-kit/shim:$PATH"
export XMD_HOT64_G4_ALL_LAYER_MODE="${XMD_HOT64_G4_ALL_LAYER_MODE:-shadow}"
export DSV4_EXPERIMENT_HOT_SHARED_QLI=1
export XMD_HOT64_G4_SUBGROUP_BUFFER=96
export XMD_HOT64_G4_ALL_LAYER_RECEIPTS=/xmd-c4-receipts
exec bash /opt/dsv4-final/serve.sh hot32
