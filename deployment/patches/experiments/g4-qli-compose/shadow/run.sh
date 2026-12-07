#!/usr/bin/env bash
# Run a single live numerical and timing gate in the established machine lock.
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
predecessor=$(realpath -m "${1:?census output directory}")
out=$(realpath -m "${2:?new output directory}")
model=/data/DeepSeek-V4-Flash-0731-w4a8
image=sha256:58a28c8655699b280a3bb9b94ceff417bdc1ae8b521474eb5d97380c32f6422c
api=http://127.0.0.1:18731
srv="xmd-shared64-g4-port-${BASHPID}"
phase=wait-census
service=
mode=${G4_MODE:-shadow}
service_mode=(-e "XMD_HOT64_G4_ALL_LAYER_MODE=$mode")
case "$mode" in
    shadow|off) ;;
    active)
        approved=$(realpath "${G4_ACTIVE_RECEIPT:?active requires the completed same-capacity shadow receipt}")
        test -s "$approved"
        service_mode+=(-v "$approved:/xmd-g4-approved.json:ro")
        ;;
    *) exit 2 ;;
esac
(cd "$kit" && sha256sum --quiet -c input.sha256)
mkdir "$out"
finish() {
    local status=$?
    if [[ -n "$service" ]]; then
        docker logs "$service" >"$out/server.log" 2>&1 || true
        docker stop -t 12 "$service" >/dev/null 2>&1 || true
    fi
    printf '{"phase":"%s","status":%d}\n' "$phase" "$status" >"$out/result.tmp"
    mv "$out/result.tmp" "$out/result.json"
}
trap finish EXIT
trap 'exit 143' TERM
for _ in $(seq 1 360); do
    [[ ! -s "$predecessor/result.json" ]] || break
    sleep 5
done
python3 -B - "$predecessor/result.json" <<'PY'
import json
from pathlib import Path
import sys
if json.loads(Path(sys.argv[1]).read_bytes()) != {"phase": "complete", "status": 0}:
    raise ValueError("the native census run must complete successfully")
PY
case_dir="$predecessor/cases/hot64"
formal="$predecessor/hot64/paired/prewarm"
reference="$predecessor/startup.log"
phase=preflight
python3 -B "$kit/drive-shadow.py" --check-inputs "$case_dir" "$formal" >"$out/input-proof.json"
test -s "$case_dir/warm.json"
docker run --rm --network none "${service_mode[@]}" -e PORT=18731 -e XMD_C4_INSTALL_ONLY=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -v "$kit:/xmd-c4-kit:ro" -v "$reference:/xmd-c4-census-startup.log:ro" \
    -v "$model:$model:ro" --entrypoint bash "$image" /xmd-c4-kit/entrypoint.sh >"$out/preflight.log" 2>&1
grep -qx HOT64_G4_PORT_PREFLIGHT_PASS "$out/preflight.log"
if [[ ${3:-} == preflight ]]; then phase=preflight-complete; exit; fi
exec 9>/tmp/dsv4-ascend-8card-experiment.lock
flock -x 9
phase=startup
[[ "$(npu-smi info | grep -c 'No running processes found')" == 8 ]]
[[ -z "$(ss -H -ltn 'sport = :18731')" ]]
mkdir "$out"/{c4,triton,vllm,fresh}
devices=()
for node in /dev/davinci{0..7} /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [[ -c "$node" ]]
    devices+=(--device "$node")
done
iface=${DSV4_IFACE:-enp67s0f0}
address=${DSV4_HCCL_IP:-$(ip -4 -o addr show dev "$iface" scope global | awk 'NR==1{split($4,a,"/");print a[1]}')}
test -n "$address"
service=$(docker run -d --rm --name "$srv" --ipc=host --net=host --privileged "${devices[@]}" "${service_mode[@]}" \
    -e PORT=18731 -e MODEL_DIR="$model" -e DSV4_IFACE="$iface" -e DSV4_HCCL_IP="$address" \
    -v "$model:$model:ro" -v "$kit:/xmd-c4-kit:ro" -v "$reference:/xmd-c4-census-startup.log:ro" \
    -v "$out/c4:/xmd-c4-receipts" -v "$out/fresh:/xmd-fresh-cache" \
    -v "$out/vllm:/var/cache/dsv4" -v "$out/triton:/root/.triton/cache" \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/Ascend/version.info:/usr/local/Ascend/version.info:ro \
    -v /etc/hccn.conf:/etc/hccn.conf:ro --entrypoint bash "$image" /xmd-c4-kit/entrypoint.sh)
printf '%s\n' "$service" >"$out/container-id"
for _ in $(seq 1 300); do
    curl -fsS --max-time 2 "$api/health" >"$out/health.body" 2>/dev/null && break
    [[ "$(docker inspect -f '{{.State.Running}}' "$service")" == true ]]
    sleep 8
done
curl -fsS --max-time 5 "$api/v1/models" >"$out/models.json"
curl -fsS --max-time 5 "$api/metrics" >"$out/before.prom"
docker logs "$service" >"$out/startup.log" 2>&1
python3 -B "$kit/verify.py" "$out" startup >"$out/startup-gate.json"
phase=controlled-shape-checks
for decode_count in 10 11; do
    timeout --signal=TERM --kill-after=5 240 python3 -B "$kit/drive-shadow.py" "$case_dir" "$formal"         "$out/client-$decode_count" "$decode_count" >"$out/client-$decode_count.log" 2>&1
done
curl -fsS --max-time 5 "$api/metrics" >"$out/after.prom"
python3 -B "$kit/verify.py" "$out" complete >"$out/verification.json"
phase=complete
