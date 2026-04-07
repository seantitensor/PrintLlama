#!/bin/bash
# ── Job config ───────────────────────────────────────────────────────────────
#SBATCH --job-name=openscad-inference
#SBATCH --output=logs/inference_%j.out
#SBATCH --error=logs/inference_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=128G
#
# ── Pick ONE GPU option below ────────────────────────────────────────────────
#
# OWNED (no preemption risk, may queue longer):
#SBATCH --gpus=h200:1            # H200 141GB — most headroom, owned nodes
# #SBATCH --gpus=l40s:1          # L40S 48GB — fits 27B with ~6GB headroom
# #SBATCH --gpus=a100:1          # A100 80GB
# #SBATCH --gpus=h100:1          # H100 96GB
#
# PREEMPTABLE (shorter queue, access to private department hardware):
# Checkpoint system saves each prompt atomically — safe to preempt/requeue.
#
# Best choice — 10 nodes of A100 available, shortest wait:
# #SBATCH --gpus=a100:1
# #SBATCH --qos=preemptable
# #SBATCH --requeue
#
# Highest VRAM — 1 node of B200 180GB:
# #SBATCH --gpus=b200:1
# #SBATCH --qos=preemptable
# #SBATCH --requeue
#
# Also available preemptable: h200, h100 (8x per node)
# ─────────────────────────────────────────────────────────────────────────────

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL="ziaoliu/Qwen3.5-27B-OpenSCAD-Instruct"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
PROMPTS="$REPO_DIR/prompts/test_suite.json"
OUTPUT="$REPO_DIR/results/raw_outputs.json"
CHECKPOINT_DIR="$REPO_DIR/results/checkpoints"
VENV="$REPO_DIR/.venv"
# ─────────────────────────────────────────────────────────────────────────────

echo "[$(date)] Job $SLURM_JOB_ID starting on $(hostname)"
echo "  Model : $MODEL"
echo "  Output: $OUTPUT"
echo "  Requeue: ${SLURM_RESTART_COUNT:-0} restarts so far"

mkdir -p "$REPO_DIR/logs" "$REPO_DIR/results" "$CHECKPOINT_DIR"

# ── CUDA ──────────────────────────────────────────────────────────────────────
module load cuda
echo "  CUDA  : $(nvcc --version | grep release)"
echo "  GPUs  : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# ── uv + venv ─────────────────────────────────────────────────────────────────
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv &> /dev/null; then
    echo "[INFO] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [ ! -d "$VENV" ]; then
    echo "[INFO] Creating venv..."
    uv venv "$VENV" --python 3.11
fi
source "$VENV/bin/activate"

uv pip install -q \
    torch \
    transformers \
    accelerate \
    huggingface_hub

# ── HF cache → scratch (persists across preemptions) ─────────────────────────
export HF_HOME="${SCRATCH:-$HOME/.cache}/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
mkdir -p "$HF_HOME"
echo "  HF cache: $HF_HOME"

# ── Run inference ──────────────────────────────────────────────────────────────
# Each completed prompt is checkpointed atomically to CHECKPOINT_DIR.
# On preemption + requeue, already-finished prompts are skipped automatically.
echo "[$(date)] Starting inference (restart #${SLURM_RESTART_COUNT:-0})..."

python "$SCRIPT_DIR/run_inference.py" \
    --model          "$MODEL" \
    --prompts        "$PROMPTS" \
    --output         "$OUTPUT" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --max_new_tokens 2048 \
    --tiers 1 2 3 4

EXIT=$?
echo "[$(date)] Inference done (exit $EXIT)"

# ── RLVR training reference ───────────────────────────────────────────────────
# For 8-GPU GRPO on a full preemptable A100 node (10 nodes available!):
#   #SBATCH --gpus=a100:8
#   #SBATCH --ntasks=64
#   #SBATCH --mem=768G
#   #SBATCH --qos=preemptable
#   #SBATCH --requeue
#   torchrun --nproc_per_node=8 train_grpo.py ...
