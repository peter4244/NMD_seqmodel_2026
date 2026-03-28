#!/bin/bash
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=nmd_h5
#SBATCH --output=results/rebuild_h5_%j.log

# Rebuild HDF5 with additional window sizes (1000, 2000)
# Existing window sizes (20, 100, 500) are also regenerated.
# Model checkpoints and results are NOT affected.

cd /home/p.castaldi/cc/nmd_orf_model
eval "$(conda shell.bash hook)"
conda activate nmd_model

python data_prep.py --results-dir results --workers 8
