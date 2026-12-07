#!/usr/bin/env bash
set -euo pipefail
export XMD_G4_FORMAL_ORIGINAL_VLLM
XMD_G4_FORMAL_ORIGINAL_VLLM=$(command -v vllm)
export PATH="/xmd-g4-formal/bin:$PATH"
exec bash /xmd-c4-kit/entrypoint.sh
