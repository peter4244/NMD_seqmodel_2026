#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=nmd_orf
#SBATCH --output=results/train_%j.log

cd /home/p.castaldi/cc/nmd_orf_model
eval "$(conda shell.bash hook)"
conda activate nmd_model

if [ ! -f results/nmd_orf_data.h5 ]; then
  echo "=== Data prep ==="
  python data_prep.py --results-dir results --workers 8
else
  echo "=== Skipping data prep (HDF5 exists) ==="
fi

# Sweep over all ATG x stop window size combinations
for ATG_W in 20 100 500; do
  for STOP_W in 20 100 500; do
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
