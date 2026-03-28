#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=nmd_sweep
#SBATCH --output=results/train_sweep_%j.log

cd /home/p.castaldi/cc/nmd_orf_model
eval "$(conda shell.bash hook)"
conda activate nmd_model

# All 8 remaining window size combinations (ATG=20,STOP=500 already done)
for ATG_W in 20 100 500; do
  for STOP_W in 20 100 500; do
    if [ "$ATG_W" -eq 20 ] && [ "$STOP_W" -eq 500 ]; then
      echo "=== Skipping ATG=20 STOP=500 (already trained) ==="
      continue
    fi
    echo ""
    echo "=== Training ATG=$ATG_W STOP=$STOP_W ==="
    python 03_train.py --config config.yaml --atg-window $ATG_W --stop-window $STOP_W

    echo ""
    echo "=== Evaluation ATG=$ATG_W STOP=$STOP_W ==="
    python evaluate.py --config config.yaml --atg-window $ATG_W --stop-window $STOP_W
  done
done

echo ""
echo "=== All window size combinations complete ==="
