#!/usr/bin/env bash
# Run from the checkout. Each worker sees exactly one CUDA device.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
first="${GPU0:-0}"
second="${GPU1:-1}"
devices="${GPUS:-1}"
if [[ "$devices" != 1 && "$devices" != 2 ]]; then
    echo "Set GPUS to 1 or 2." >&2
    exit 2
fi
if [[ "$devices" == 2 && "$first" == "$second" ]]; then
    echo "Choose two distinct device IDs." >&2
    exit 2
fi
if [[ -d work/cache && "${RESUME:-0}" != 1 ]]; then
    echo "Choose a fresh checkout, or set RESUME=1 for the same inputs, code and environment." >&2
    exit 2
fi
for ((n=0; n<devices; n++)); do
    device="$first"
    if [[ "$n" == 1 ]]; then device="$second"; fi
    CUDA_VISIBLE_DEVICES="$device" python -c '
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("A CUDA device with bfloat16 support is required")
print(torch.cuda.get_device_name(0))
'
done
python -m pairedcolour.prepare
if [[ "$devices" == 2 ]]; then
    CUDA_VISIBLE_DEVICES="$first" python -m pairedcolour.encode dino & left=$!
    CUDA_VISIBLE_DEVICES="$second" python -m pairedcolour.encode conv & right=$!
    rc=0
    wait "$left" || rc=$?
    wait "$right" || rc=$?
    if [[ "$rc" != 0 ]]; then exit "$rc"; fi
    CUDA_VISIBLE_DEVICES="$first" python -m pairedcolour.train --worker 0 --workers 2 "$@" & left=$!
    CUDA_VISIBLE_DEVICES="$second" python -m pairedcolour.train --worker 1 --workers 2 "$@" & right=$!
    wait "$left" || rc=$?
    wait "$right" || rc=$?
    if [[ "$rc" != 0 ]]; then exit "$rc"; fi
else
    export CUDA_VISIBLE_DEVICES="$first"
    python -m pairedcolour.encode dino
    python -m pairedcolour.encode conv
    python -m pairedcolour.train "$@"
fi
python -m pairedcolour.evaluate --workers "${CPU_WORKERS:-4}"
python -m pairedcolour.verify --compare
