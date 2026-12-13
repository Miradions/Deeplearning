#!/bin/bash
# Generate the predeclared, independent expert/dev/test sets on VSC. Commit and push
# the three JSONs on improving before calling run-both-yaw-comparison.sh.
set -euo pipefail
cd "$(dirname "$0")"
python project-files/scripts/make_eval_set.py --name stack_expert_both_yaw_v1 \
    --seed 20261201 --n 100 --jitter-x 0.05 --jitter-y 0.10 --yaw 0.7853981633974483 \
    --target-jitter-x 0.04 --target-jitter-y 0.10 --min-separation 0.10
python project-files/scripts/make_eval_set.py --name stack_dev_both_yaw_v1 \
    --seed 20261203 --n 50 --jitter-x 0.05 --jitter-y 0.10 --yaw 0.7853981633974483 \
    --target-jitter-x 0.04 --target-jitter-y 0.10 --min-separation 0.10
python project-files/scripts/make_eval_set.py --name stack_test_both_yaw_v1 \
    --seed 20261204 --n 200 --jitter-x 0.05 --jitter-y 0.10 --yaw 0.7853981633974483 \
    --target-jitter-x 0.04 --target-jitter-y 0.10 --min-separation 0.10
python project-files/scripts/make_eval_set.py --name stack_expert_both_zero_yaw_v1 \
    --seed 20261206 --n 100 --jitter-x 0.05 --jitter-y 0.10 --yaw 0 \
    --target-jitter-x 0.04 --target-jitter-y 0.10 --min-separation 0.10
python project-files/scripts/validate_yaw_eval_sets.py \
    --expert project-files/evaluation/stack_expert_both_yaw_v1.json \
    --development project-files/evaluation/stack_dev_both_yaw_v1.json \
    --test project-files/evaluation/stack_test_both_yaw_v1.json \
    --control-expert project-files/evaluation/stack_expert_both_zero_yaw_v1.json
echo "Evaluation sets generated and validated. Commit/push the four JSON files on improving before training."
