#!/usr/bin/env bash
set -euo pipefail
profile=${1:-hot32}
case "$profile" in hot32|hot64|cold32|cold64) ;; *) exit 2 ;; esac
[[ $# -le 1 ]]
image=${IMAGE:?Set IMAGE to your compatible delivery image}
model=${MODEL_DIR:?Set MODEL_DIR to the model weights directory}
iface=${DSV4_IFACE:?Set DSV4_IFACE to the HCCL network interface}
address=${DSV4_HCCL_IP:-$(ip -4 -o addr show dev "$iface" scope global | awk 'NR==1{split($4,a,"/");print a[1]}')}
port=${PORT:-18731}
name=${CONTAINER_NAME:-dsv4-final-$profile}
[[ -r "$model/config.json" && -n "$address" && "$port" =~ ^[0-9]+$ ]]
[[ -z "$(ss -H -ltn "sport = :$port")" ]]
[[ "$(npu-smi info | grep -c 'No running processes found')" == 8 ]] ||
    { printf '启动此场景需要八张空闲卡。\n' >&2; exit 2; }
devices=()
for node in /dev/davinci{0..7} /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [[ -c "$node" ]]
    devices+=(--device "$node")
done
if [[ -n ${RUN_DIR:-} ]]; then
    state=$(realpath -m "$RUN_DIR")
    mkdir -- "$state"
else
    state=$(mktemp -d -t "dsv4-final-$profile.XXXXXXXX")
fi
mkdir "$state/triton" "$state/vllm" "$state/fresh"
printf '运行目录 %s\n' "$state" >&2
exec docker run -d --rm --name "$name" --ipc=host --net=host --privileged "${devices[@]}" \
    -e PORT="$port" -e MODEL_DIR=/data/DeepSeek-V4-Flash-0731-w4a8 \
    -e DSV4_IFACE="$iface" -e DSV4_HCCL_IP="$address" \
    -v "$model:/data/DeepSeek-V4-Flash-0731-w4a8:ro" \
    -v "$state/vllm:/var/cache/dsv4" -v "$state/triton:/root/.triton/cache" \
    -v "$state/fresh:/xmd-fresh-cache" \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/Ascend/version.info:/usr/local/Ascend/version.info:ro \
    -v /etc/hccn.conf:/etc/hccn.conf:ro "$image" "$profile"
