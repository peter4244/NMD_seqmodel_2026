#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --job-name=nmd_shap
#SBATCH --output=results/deepshap_%j.log

cd /home/p.castaldi/cc/nmd_orf_model
eval "$(conda shell.bash hook)"
conda activate nmd_model

python deepshap.py --config config.yaml --n-explain 2000 --n-background 100 --atg-window 20 --stop-window 500
