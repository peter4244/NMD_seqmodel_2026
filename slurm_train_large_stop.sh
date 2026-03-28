#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=nmd_lrg
#SBATCH --output=results/train_large_stop_%j.log
#SBATCH --array=1-2

# Train models with larger stop windows: STOP=1000 and STOP=2000
# ATG fixed at 100 (best from previous sweep)

cd /home/p.castaldi/cc/nmd_orf_model
eval "$(conda shell.bash hook)"
conda activate nmd_model

if [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then
    STOP=1000
elif [ "$SLURM_ARRAY_TASK_ID" -eq 2 ]; then
    STOP=2000
fi

ATG=100

echo "=== Training ATG=${ATG} STOP=${STOP} ==="
python 03_train.py --config config.yaml --atg-window ${ATG} --stop-window ${STOP}

echo ""
echo "=== Interpretation ATG=${ATG} STOP=${STOP} ==="
python 04_interpret_attention.py --results-dir results --tag atg${ATG}_stop${STOP}

python 05_interpret_structural.py --config config.yaml --tag atg${ATG}_stop${STOP} \
    --atg-window ${ATG} --stop-window ${STOP}
