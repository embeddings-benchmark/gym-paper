#!/bin/bash
# DeepSeek-V4-Flash (as gym-runs/serve_deepseek_v4_v030.sh) writes the 100 generated queries for the TREC DL subcorpus.
#SBATCH -J trecdl-gen
#SBATCH -p guest
#SBATCH --gres=gpu:4
#SBATCH -c 8
#SBATCH --mem=100G
#SBATCH -t 8:00:00
#SBATCH --exclude=slinky-1
#SBATCH -o /data/home/niklas/adnan/rcp-baseline/trecdl/logs/%x-%j.out
set -uo pipefail
H=/data/home/niklas/adnan/rcp-baseline/trecdl
ENV=/data/home/niklas/adnan/dsv4_test/env-vllm030
COMPAT=/home/niklas/.local/bin/miniconda3/envs/vllm-dsv4b/cuda-compat
C129=/data/home/niklas/adnan/dsv4_test/cudaroot
MODEL=/home/niklas/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Flash-0731/snapshots/7872f01b1d1fe23eabc4c98b48bffcef5a386062
PORT=$((20000 + (SLURM_JOB_ID % 4000) * 10))
L=/tmp/trecdl_dsv4_$SLURM_JOB_ID; mkdir -p $L/triton $L/inductor $L/vllm $L/xdg $L/deep_gemm
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
(export CUDA_HOME=$C129 PATH=$C129/bin:$PATH LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-} \
  TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor VLLM_CACHE_ROOT=$L/vllm XDG_CACHE_HOME=$L/xdg \
  DG_JIT_CACHE_DIR=$L/deep_gemm TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0
 exec "$ENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port $PORT --served-model-name deepseek-ai/DeepSeek-V4-Flash \
  --tensor-parallel-size 4 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 64 \
  --kv-cache-dtype fp8 --reasoning-parser deepseek_v4 --trust-remote-code) > $H/logs/vllm-dsv4-$SLURM_JOB_ID.log 2>&1 &
PID=$!; trap 'kill $PID 2>/dev/null' EXIT
until curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null; do sleep 10; kill -0 $PID 2>/dev/null || { echo "vllm died"; tail -30 $H/logs/vllm-dsv4-$SLURM_JOB_ID.log; exit 1; }; done
echo "generator up $(date -Iseconds)"
cd $H && /data/home/niklas/adnan/MTEB-gym/.venv/bin/python -u gym_trecdl.py generate http://127.0.0.1:$PORT/v1
