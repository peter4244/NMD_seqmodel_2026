#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=nmd_best
#SBATCH --output=results/train_best_%j.log

cd /home/p.castaldi/cc/nmd_orf_model
eval "$(conda shell.bash hook)"
conda activate nmd_model

echo "=== Training ATG=20 STOP=500 (best config) ==="
python 03_train.py --config config.yaml --atg-window 20 --stop-window 500

echo ""
echo "=== Evaluation ATG=20 STOP=500 ==="
python evaluate.py --config config.yaml --atg-window 20 --stop-window 500

echo ""
echo "=== Best config complete ==="
