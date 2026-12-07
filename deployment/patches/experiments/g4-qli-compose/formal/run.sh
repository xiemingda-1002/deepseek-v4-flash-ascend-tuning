#!/usr/bin/env bash
# Authorize once from the untouched shadow kit, then run the original official drivers.
set -euo pipefail
formal=$(dirname "$(realpath "$0")")
kit=$(realpath -e "${1:?verified frozen shadow kit}")
shadow=$(realpath -e "${2:?completed fixed-capacity shadow output}")
benchroot=$(realpath -e "${3:?original census benchmark kit}")
out=$(realpath -m "${4:?new formal output path}")
mode=${5:-pair}
case "$mode" in pair|active|off|preflight) ;; *) exit 2 ;; esac
model=/data/DeepSeek-V4-Flash-0731-w4a8
image=sha256:58a28c8655699b280a3bb9b94ceff417bdc1ae8b521474eb5d97380c32f6422c
ais=sha256:cdbf5221c99eb152e02c70c5f27d4a70a4449c8250ff92259629ba212b5453df
api=http://127.0.0.1:18731
ref="$shadow/startup.log"
release="$shadow/verification.json"
export PORT=18731
mkdir "$out"
phase=authorize
finish() {
    local status=$?
    printf '{"phase":"%s","status":%d}\n' "$phase" "$status" >"$out/result.tmp"
    mv "$out/result.tmp" "$out/result.json"
}
trap finish EXIT
trap 'exit 143' TERM
(cd "$formal" && sha256sum --quiet -c adapter.sha256)
(cd "$kit" && sha256sum --quiet -c input.sha256)
(cd "$benchroot" && sha256sum --quiet -c "$formal/benchmark.sha256")
sha256sum "$kit/input.sha256" "$release" "$formal/benchmark.sha256" "$formal/adapter.sha256" >"$out/input-provenance.sha256"
python3 -B - "$shadow/result.json" "$kit/config.py" <<'PY'
import json
from pathlib import Path
import runpy
import sys

if json.loads(Path(sys.argv[1]).read_bytes()) != {"phase": "complete", "status": 0}:
    raise ValueError("active formal is gated on successful all-layer shadow terminal")
if json.loads((Path(sys.argv[1]).parent / "verification.json").read_bytes()).get("architecture") != "native_q_g4_two_a2a_v1":
    raise ValueError("formal requires activation-exchange architecture approval")
if json.loads((Path(sys.argv[1]).parent / "verification.json").read_bytes()).get("composition", {}).get("qli_mode") != 1:
    raise ValueError("formal requires a fresh mode-1 activation shadow receipt")
if runpy.run_path(sys.argv[2])["PAGES"] != 37428:
    raise ValueError("this match is only for the fixed 37,428-page weight-free shadow")
PY
python3 -B "$kit/verify.py" "$shadow" complete >"$out/revalidated-shadow.json"
cmp "$release" "$out/revalidated-shadow.json"
base_mounts=(-v "$kit:/xmd-c4-kit:ro" -v "$formal:/xmd-g4-formal:ro" -v "$ref:/xmd-c4-census-startup.log:ro"
             -v "$release:/xmd-g4-approved.json:ro" -v "$model:$model:ro")
if [[ $mode == preflight ]]; then
    phase=preflight
    for arm in active off; do
        docker run --rm --network none -e PORT=18731 -e XMD_G4_FORMAL_APPLY_ONLY=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
            -e XMD_HOT64_G4_ALL_LAYER_MODE="$arm" "${base_mounts[@]}" --entrypoint bash "$image" \
            /xmd-g4-formal/entrypoint.sh >"$out/$arm-preflight.log" 2>&1
        grep -qx HOT64_G4_FORMAL_PREFLIGHT_PASS "$out/$arm-preflight.log"
    done
    phase=complete
    exit
fi

# Keep the same board-exclusive lock across both fresh services.
exec 9>/tmp/dsv4-ascend-8card-experiment.lock
flock -x 9
devices=()
for node in /dev/davinci{0..7} /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [[ -c "$node" ]]
    devices+=(--device "$node")
done
iface=${DSV4_IFACE:-enp67s0f0}
address=${DSV4_HCCL_IP:-$(ip -4 -o addr show dev "$iface" scope global | awk 'NR==1{split($4,a,"/");print a[1]}')}
test -n "$address"

run_arm() (
    local_arm=$1
    arm_out="$out/$local_arm"
    service=
    client=
    phase=startup
    mkdir "$arm_out" "$arm_out"/{c4,triton,vllm,fresh}
    cleanup() {
        local status=$?
        if [[ -n "$client" ]]; then docker rm -f "$client" >/dev/null 2>&1 || true; fi
        if [[ -n "$service" ]]; then
            docker logs "$service" >"$arm_out/server.log" 2>&1 || true
            docker stop -t 12 "$service" >/dev/null 2>&1 || true
        fi
        printf '{"phase":"%s","status":%d}\n' "$phase" "$status" >"$arm_out/result.tmp"
        mv "$arm_out/result.tmp" "$arm_out/result.json"
    }
    trap cleanup EXIT
    [[ "$(npu-smi info | grep -c 'No running processes found')" == 8 ]]
    [[ -z "$(ss -H -ltn 'sport = :18731')" ]]
    service=$(docker run -d --rm --name "xmd-shared64-activation-qli-formal-$local_arm-$BASHPID" \
        --ipc=host --net=host --privileged "${devices[@]}" "${base_mounts[@]}" \
        -e PORT=18731 -e MODEL_DIR="$model" -e DSV4_IFACE="$iface" -e DSV4_HCCL_IP="$address" \
        -e XMD_HOT64_G4_ALL_LAYER_MODE="$local_arm" \
        -v "$arm_out/c4:/xmd-c4-receipts" -v "$arm_out/fresh:/xmd-fresh-cache" \
        -v "$arm_out/vllm:/var/cache/dsv4" -v "$arm_out/triton:/root/.triton/cache" \
        -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/Ascend/version.info:/usr/local/Ascend/version.info:ro \
        -v /etc/hccn.conf:/etc/hccn.conf:ro --entrypoint bash "$image" /xmd-g4-formal/entrypoint.sh)
    printf '%s\n' "$service" >"$arm_out/container-id"
    docker inspect --format '{{.Image}}' "$service" >"$arm_out/image-id"
    for _ in $(seq 1 300); do
        curl -fsS --max-time 2 "$api/health" >"$arm_out/health.body" 2>/dev/null && break
        [[ "$(docker inspect -f '{{.State.Running}}' "$service")" == true ]]
        sleep 8
    done
    curl -fsS --max-time 5 "$api/v1/models" >"$arm_out/models.json"
    curl -fsS --max-time 5 "$api/metrics" >"$arm_out/before.prom"
    docker logs "$service" >"$arm_out/startup.log" 2>&1
    python3 -B "$kit/verify.py" "$arm_out" startup >"$arm_out/startup-gate.json"

    phase=hot-32768
    assets="$benchroot/assets/hot32-kit"
    tar xzf "$assets/cases.tar.gz" -C "$arm_out" cases/hot32 cases/hot64
    mkdir "$arm_out/hot32"
    client=$(docker create --network host --cpus 4 --entrypoint python3 \
        -v "$arm_out/cases/hot32:/case:ro" -v "$assets/drive.py:/drive.py:ro" \
        -v "$model:$model:ro" -v "$arm_out/hot32:/result" "$ais" /drive.py /case /result/paired)
    docker start -a "$client" >"$arm_out/hot32/driver.log" 2>&1 &
    client_pid=$!
    for _ in $(seq 1 1800); do
        [[ ! -f "$arm_out/hot32/swa-unprimed.ready" ]] || break
        [[ "$(docker inspect -f '{{.State.Status}}' "$client")" =~ ^(created|running)$ ]]
        sleep 1
    done
    test -f "$arm_out/hot32/swa-unprimed.ready"
    docker logs "$service" >"$arm_out/hot32/first-use.log" 2>&1
    python3 -B "$assets/verify-use.py" "$arm_out/hot32/first-use.log" candidate "$assets/blocks.json" >"$arm_out/hot32/swa-use.json"
    touch "$arm_out/hot32/swa-formal.ready"
    wait "$client_pid"
    docker rm "$client" >/dev/null
    client=
    python3 -B "$benchroot/verify-dual-run.py" hot "$arm_out" 32768

    if [[ "$local_arm" == active && -n ${G4_MIN32_TOK_S:-} ]]; then
        if ! python3 -B "$formal/screen.py" "$arm_out/hot-32768.json" "$G4_MIN32_TOK_S" >"$arm_out/screen-32.json"; then
            [[ -s "$arm_out/screen-32.json" ]]
            phase=screened-32
            exit 0
        fi
    fi
    phase=hot-65536
    bash "$benchroot/run-public-only.sh" "$arm_out/cases/hot64" "$arm_out/hot64" >"$arm_out/hot64-driver.log" 2>&1
    python3 -B "$benchroot/verify-dual-run.py" hot "$arm_out" 65536
    python3 -B "$formal/verify-formal.py" arm "$kit" "$arm_out" "$local_arm" >"$arm_out/scored.json"
    phase=complete
)

if [[ $mode != off ]]; then
    phase=active
    run_arm active
    if [[ ! -s "$out/active/scored.json" ]]; then phase=screened-32; exit; fi
    if [[ $mode == active ]]; then phase=complete; exit; fi
    if ! python3 -B "$formal/screen.py" "$out/active/hot-65536.json" "${G4_MIN64_TOK_S:-417.48}" >"$out/screen-64.json"; then
        [[ -s "$out/screen-64.json" ]]
        phase=screened-64
        exit
    fi
fi
phase=off
run_arm off
if [[ $mode == pair ]]; then
    cmp "$out/active/image-id" "$out/off/image-id"
    python3 -B "$formal/verify-formal.py" compare "$out/active/scored.json" "$out/off/scored.json" >"$out/paired.json"
fi
phase=complete
