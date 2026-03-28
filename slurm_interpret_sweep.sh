#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --job-name=nmd_isweep
#SBATCH --output=results/interpret_sweep_%j.log

cd /home/p.castaldi/cc/nmd_orf_model
eval "$(conda shell.bash hook)"
conda activate nmd_model

# Interpret all 8 remaining window combos (ATG=20,STOP=500 done separately)
for ATG_W in 20 100 500; do
  for STOP_W in 20 100 500; do
    if [ "$ATG_W" -eq 20 ] && [ "$STOP_W" -eq 500 ]; then
      echo "=== Skipping ATG=20 STOP=500 (done in best job) ==="
      continue
    fi
    TAG="atg${ATG_W}_stop${STOP_W}"

    echo ""
    echo "=== Attention interpretation ($TAG) ==="
    python 04_interpret_attention.py --results-dir results --tag $TAG

    echo ""
    echo "=== Structural interpretation ($TAG) ==="
    python 05_interpret_structural.py --config config.yaml --tag $TAG --atg-window $ATG_W --stop-window $STOP_W
  done
done

echo ""
echo "=== All sweep interpretations complete ==="
