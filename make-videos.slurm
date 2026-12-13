#!/bin/bash -l
#SBATCH --job-name=videos
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:40:00
#SBATCH --output=videos-%j.out
#SBATCH --error=videos-%j.err

# Presentation videos (visualisation only, not evaluation): the same 3 far-offset
# start poses (project-files/evaluation/demo_video_poses_v1.json) for
#   - PPO from imitation, seed 2 (job 62741759), final checkpoint
#   - pure PPO, seed 2 (job 62738758), final checkpoint
#   - the imitation student it started from (job 62740395, seed 2)
# Usage: sbatch make-videos.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

poses=project-files/evaluation/demo_video_poses_v1.json
out="results/videos-${SLURM_JOB_ID}"
test ! -e "$out"
mkdir -p "$out"
ppo_bc=$(sed -n 's/^RUN_DIR=//p' ppo-from-bc-62741759_2.out | head -n 1)
student=$(sed -n 's/^RUN_DIR=//p' stack-bc-62740395_2.out | head -n 1)
pure=runs/stack4cm_original_reward_continuation_seed2_20261117T182922465588Z
for pair in "ppo_from_imitation_s2:$ppo_bc" "pure_ppo_s2:$pure" "imitation_only_s2:$student"; do
    label=${pair%%:*}
    run=${pair#*:}
    echo "=== $label $run"
    python project-files/agents/watch_policy.py "$run" --episodes 3 --eval-set "$poses" \
        --video "$out/${label}.mp4" --no-hold
done
echo "VIDEO_DIR=$out"
