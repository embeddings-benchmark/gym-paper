#!/bin/bash
# Serve JEV-27B as its model card says (vLLM 0.30 from envs/judge) and judge Cohere's human-study contests with Gym.
#SBATCH --job-name=jev-vl-human
#SBATCH --partition=guest
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/data/home/niklas/adnan/rcp-baseline/logs/%x-%j.out
set -uo pipefail
H=/data/home/niklas/adnan/rcp-baseline/human
S=/home/niklas/.cache/huggingface/hub/models--autotrust--JEV-27B-VL/snapshots/9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a
export HF_HUB_OFFLINE=1
export CPATH=/home/niklas/.local/share/uv/python/cpython-3.10.20-linux-x86_64-gnu/include/python3.10:${CPATH:-}
export C_INCLUDE_PATH=$CPATH LIBRARY_PATH=/usr/lib/x86_64-linux-gnu LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu TRITON_CACHE_DIR=/tmp/triton-$SLURM_JOB_ID
PORT=$((20000 + (SLURM_JOB_ID % 4000) * 10))
echo "job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, port $PORT"
/data/home/niklas/adnan/envs/judge/bin/python $S/serve_decide.py --model $S --served-model-name autotrust/JEV-27B-VL \
  --enable-lora --max-lora-rank 32 --lora-modules jev-decision=$S/adapter_vllm \
  --logprobs-mode processed_logprobs --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 16384 --enable-prefix-caching --mamba-cache-mode align --limit-mm-per-prompt '{"image": 10}' --mm-processor-kwargs '{"max_pixels": 1048576}' --trust-request-chat-template --port $PORT > /data/home/niklas/adnan/rcp-baseline/logs/vllm-jev-$SLURM_JOB_ID.log 2>&1 &
trap 'kill $(jobs -p) 2>/dev/null' EXIT
until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do
  sleep 10; kill -0 $! 2>/dev/null || { echo "server died"; tail -30 /data/home/niklas/adnan/rcp-baseline/logs/vllm-jev-$SLURM_JOB_ID.log; exit 1; }
done
echo "server up $(date -Iseconds)"
cd $H && /data/home/niklas/adnan/MTEB-gym/.venv/bin/python judge_contests_vl.py items_all.jsonl jev27bvl_vidore.jsonl http://127.0.0.1:$PORT
