#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann-9.2.1/set_env.sh
set -u
swa_arm=${XMD_HOT32_SWA_ARM:?}
case "$swa_arm" in candidate|baseline) ;; *) exit 2 ;; esac
unset XMD_DSV4_HOT32_DIRECT_OPROJ XMD_DSV4_HOT32_OPROJ_SHADOW_TRIGGER XMD_HOT32_C75_ADD
unset XMD_C4_LAYER2_REPLACE XMD_HOT32_QLI_PREFILL_MODE XMD_HOT32_QLI_INPUT_PROBE
unset XMD_DSV4_HOT32_FFN_SHADOW_DIR XMD_DSV4_HOT32_FFN_FULL_MODE XMD_DSV4_HOT32_SHARED_DOWN_SUBMIT
export XMD_SWA_CHECK_CONFIG=0
if [[ ${1:-} == --check-config ]]; then export XMD_SWA_CHECK_CONFIG=1; fi
export VLLM_SERVER_DEV_MODE=1
profile=${DSV4_PROFILE:?}
mode=${XMD_PREFIX_PROFILE_MODE:?}
release=${XMD_PREFIX_RELEASE:?}
cd /vllm-workspace/vllm-ascend
test "$profile:$mode:$release:$XMD_DFLASH_COMPILE_ARM:$XMD_HOT32_HASH_ARM" = hot32:combined:r3:prefill:baseline
case "$profile:$mode:$release" in
    hot32:combined:r3)
        export DSV4_HOT32_STASH_ALIAS=1 ;;
    hot64:deployed:r3|hot32:deployed:r2) ;;
    hot64:elision:r2)
        printf "%s  %s\n" "353f712011a731ad0ea2fc8589247eb54fa12f0cbeea8d9ca5572e4df7a70d37" /diagnostic/nightly-dspark-target-stash-elision.patch | sha256sum --check --status
        git apply --check /diagnostic/nightly-dspark-target-stash-elision.patch
        git apply /diagnostic/nightly-dspark-target-stash-elision.patch
        export XMD_DSV4_DSPARK_ELIDE_TARGET_STASH=1
        export XMD_PREFIX_STASH_PATCH_SHA256=353f712011a731ad0ea2fc8589247eb54fa12f0cbeea8d9ca5572e4df7a70d37 ;;
    *) exit 2 ;;
esac
case "${XMD_DFLASH_COMPILE_ARM:?}" in
    stock) unset XMD_DFLASH_PREFILL_WARMUP ;;
    prefill)
        jit=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("triton").origin).parent / "runtime/jit.py")')
        python3 -B /diagnostic/install.py /vllm-workspace/vllm-ascend /vllm-workspace/vllm "$jit"
        export XMD_DFLASH_PREFILL_WARMUP=1
        ;;
    *) exit 2 ;;
esac
if [[ $swa_arm == candidate ]]; then
    python3 -B /diagnostic/apply-swa.py "$PWD"
fi
echo "HOT32_SWA_FORMAL_ARM $swa_arm"
export XMD_HOT32_C75_FULL_ARM=candidate
python3 -B /diagnostic/install-c75.py "$PWD" candidate
if [[ $XMD_SWA_CHECK_CONFIG == 1 ]]; then
    python3 -B /diagnostic/import-check.py "$PWD" candidate
fi
case "${XMD_HOT32_HASH_ARM:?}" in
    baseline) unset XMD_HOT32_RECENT_PREFIX_HASH_REUSE ;;
    shadow|candidate)
        python3 -B /diagnostic/install-prefix-hash-reuse.py /vllm-workspace/vllm/vllm/v1/engine
        export XMD_HOT32_RECENT_PREFIX_HASH_REUSE=1
        if [[ $XMD_HOT32_HASH_ARM == shadow ]]; then export XMD_HOT32_RECENT_PREFIX_HASH_REUSE=shadow; fi
        ;;
    *) exit 2 ;;
esac
original=$(command -v vllm)
export XMD_PREFIX_ORIGINAL_CLI="$original"
mkdir /tmp/xmd-prefix-bin
cat >/tmp/xmd-prefix-bin/vllm <<'INNER'
#!/usr/bin/env python3
import json
import os
import sys

argv = [*sys.argv[1:], "--host", "127.0.0.1", "--num-gpu-blocks-override", "37428", "--enable-prompt-tokens-details"]
keys = (
    "VLLM_SERVER_DEV_MODE", "VLLM_USE_V2_MODEL_RUNNER",
    "VLLM_ASCEND_ENABLE_FLASHCOMM1", "VLLM_PREFIX_CACHE_RETENTION_INTERVAL",
    "XMD_DSV4_MTP_STASH_ALIAS", "XMD_DSV4_COLD64_TAIL_MERGE",
    "XMD_DSV4_DSPARK_ELIDE_TARGET_STASH", "XMD_PREFIX_STASH_PATCH_SHA256", "VLLM_CACHE_ROOT",
)
print("PREFIX_SERVICE_EXEC_JSON " + json.dumps(dict(argv=argv, env={k: os.getenv(k) for k in keys})), flush=True)
if os.environ["XMD_SWA_CHECK_CONFIG"] == "1":
    os.execv(sys.executable, [sys.executable, "-B", "/diagnostic/engine-config.py", *argv])
path = os.environ["XMD_PREFIX_ORIGINAL_CLI"]
os.execv(path, [path, *argv])
INNER
chmod +x /tmp/xmd-prefix-bin/vllm
export PATH="/tmp/xmd-prefix-bin:$PATH"
exec /opt/dsv4/serve.sh
