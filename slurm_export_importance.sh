#!/bin/bash
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --job-name=nmd_exp
#SBATCH --output=results/export_importance_%j.log

cd /home/p.castaldi/cc/nmd_orf_model
eval "$(conda shell.bash hook)"
conda activate nmd_model

python 05_export_sample_importance.py \
    --config config.yaml \
    --tag atg100_stop500 \
    --atg-window 100 \
    --stop-window 500
