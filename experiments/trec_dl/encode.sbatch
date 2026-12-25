#!/bin/bash
# One model per array task: predictions on the 97 NIST queries and on the generated queries.
# mteb 2.20.10 / gym 0.3.0 as in the paper's records, with torch built for the nodes' CUDA 12.8 driver;
# a model that fails under transformers 5 is retried under transformers 4 (some older remote-code models need it).
#SBATCH -J trecdl-enc
#SBATCH -p guest
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 6:00:00
#SBATCH --array=0-27%8
#SBATCH --exclude=slinky-1
#SBATCH -o /data/home/niklas/adnan/rcp-baseline/trecdl/logs/%x-%A_%a.out
H=/data/home/niklas/adnan/rcp-baseline/trecdl
M=$(python3 -c "import json;print(json.load(open('$H/models.json'))[$SLURM_ARRAY_TASK_ID])")
echo "model $M on $(hostname) gpu=$CUDA_VISIBLE_DEVICES $(date -Iseconds)"
cd $H
: "${HF_TOKEN:?set HF_TOKEN in the environment (gated models)}"
$H/.venv/bin/python -u gym_trecdl.py encode "$M" && exit 0
echo "=== retrying $M under transformers 4 ==="
$H/.venv-tf4/bin/python -u gym_trecdl.py encode "$M"
