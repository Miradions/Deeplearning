#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python project-files/scripts/make_eval_set.py --name stack_test_both_retention_v1 \
  --seed 20261207 --n 200 --jitter-x 0.05 --jitter-y 0.10 --yaw 0 \
  --target-jitter-x 0.04 --target-jitter-y 0.10 --min-separation 0.10
