#!/bin/bash
# ── Job config ───────────────────────────────────────────────────────────────
#SBATCH --job-name=openscad-eval
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=16              # parallelise OpenSCAD compile across cores
#SBATCH --mem=32G
# No --gpus flag — OpenSCAD compile is CPU-only
# marylou12 has 128 cores/node and no GPU requirement, good fit for this job
# ─────────────────────────────────────────────────────────────────────────────

# ── Configuration ─────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
INPUTS="$REPO_DIR/results/raw_outputs.json"
OUTPUT="$REPO_DIR/results/eval_results.json"
SCAD_DIR="$REPO_DIR/results/scad_files"
STL_DIR="$REPO_DIR/results/stl_files"
VENV="$REPO_DIR/.venv"
OPENSCAD_EXTRACTED="$REPO_DIR/bin/openscad-extracted"
# ─────────────────────────────────────────────────────────────────────────────

echo "[$(date)] Eval job $SLURM_JOB_ID on $(hostname)"
mkdir -p "$REPO_DIR/logs" "$REPO_DIR/bin" "$SCAD_DIR" "$STL_DIR"

# ── OpenSCAD AppImage (no root needed) ────────────────────────────────────────
OPENSCAD_APPIMAGE="$REPO_DIR/bin/openscad.AppImage"

if [ ! -f "$OPENSCAD_APPIMAGE" ]; then
    echo "[INFO] Downloading OpenSCAD AppImage..."
    curl -L -o "$OPENSCAD_APPIMAGE" \
        "https://files.openscad.org/OpenSCAD-2021.01-x86_64.AppImage"
    chmod +x "$OPENSCAD_APPIMAGE"
fi

# HPC nodes typically lack FUSE — extract instead of mounting
if [ ! -d "$OPENSCAD_EXTRACTED" ]; then
    echo "[INFO] Extracting AppImage (FUSE workaround)..."
    cd "$REPO_DIR/bin"
    "$OPENSCAD_APPIMAGE" --appimage-extract > /dev/null 2>&1
    mv squashfs-root "$OPENSCAD_EXTRACTED"
    cd "$REPO_DIR"
fi

export OPENSCAD_BIN="$OPENSCAD_EXTRACTED/AppRun"

# Virtual framebuffer — OpenSCAD needs a display even for headless STL export
Xvfb :99 -screen 0 1024x768x24 &
XVFB_PID=$!
export DISPLAY=:99
sleep 2

# Smoke test
echo "sphere(5);" > /tmp/smoke_test.scad
"$OPENSCAD_BIN" -o /tmp/smoke_test.stl /tmp/smoke_test.scad 2>&1 \
    && echo "[INFO] OpenSCAD smoke test passed" \
    || echo "[WARN] OpenSCAD smoke test failed — check $OPENSCAD_BIN"

# ── Python env ────────────────────────────────────────────────────────────────
export PATH="$HOME/.local/bin:$PATH"
source "$VENV/bin/activate"

# run_eval.py only needs stdlib + pathlib, no heavy deps
uv pip install -q huggingface_hub   # in case print_report wants it later

# ── Run eval ──────────────────────────────────────────────────────────────────
echo "[$(date)] Compiling and scoring..."

python "$SCRIPT_DIR/run_eval.py" \
    --inputs   "$INPUTS" \
    --output   "$OUTPUT" \
    --scad_dir "$SCAD_DIR" \
    --stl_dir  "$STL_DIR"

# ── Print report ──────────────────────────────────────────────────────────────
python "$SCRIPT_DIR/print_report.py" \
    --results    "$OUTPUT" \
    --md_output  "$REPO_DIR/results/report.md"

# ── Cleanup ───────────────────────────────────────────────────────────────────
kill "$XVFB_PID" 2>/dev/null
echo "[$(date)] Eval complete. Results: $OUTPUT"
