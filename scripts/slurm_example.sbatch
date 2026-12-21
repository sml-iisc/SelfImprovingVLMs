#!/bin/bash
#SBATCH --job-name=sivlm
#SBATCH --partition=<PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
# One run on one GPU (an 80 GB GPU fits a run; two runs can share it by launching two commands in the background).
#   sbatch scripts/slurm_example.sbatch configs/reinforce_base.yaml
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# activate your environment here, e.g.:  conda activate sivlm
export COCO_DIR="${COCO_DIR:-data/coco}"
export OUTPUT_DIR="${OUTPUT_DIR:-runs}"
bash scripts/run.sh "${1:-configs/reinforce_base.yaml}"
