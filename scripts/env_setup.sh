#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-0}"
SM_CLOCK="${2:-2520}"
MEM_CLOCK="${3:-10501}"

echo "Configuring Ada Lovelace GPU ${GPU_ID} for deterministic benchmarking..."
nvidia-smi -i "${GPU_ID}" -pm 1
nvidia-smi -i "${GPU_ID}" -lgc "${SM_CLOCK},${SM_CLOCK}"
nvidia-smi -i "${GPU_ID}" -lmc "${MEM_CLOCK},${MEM_CLOCK}"

echo "Verifying thermal and clock state:"
nvidia-smi -i "${GPU_ID}" --query-gpu=name,compute_cap,clocks.sm,clocks.mem,temperature.gpu,persistence_mode --format=csv