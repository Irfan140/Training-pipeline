#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${NPROC_PER_NODE:-}" ]]; then
  process_count="$NPROC_PER_NODE"
else
  process_count="$(python -c 'import torch; print(torch.cuda.device_count())')"
fi

if [[ "$process_count" -gt 1 ]]; then
  torchrun --standalone --nproc_per_node="$process_count" train.py "$@"
else
  python train.py "$@"
fi
