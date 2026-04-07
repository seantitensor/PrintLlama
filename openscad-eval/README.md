# OpenSCAD Model Eval Suite

End-to-end evaluation pipeline for text-to-OpenSCAD models on BYU's HPC cluster.

## Structure

```
openscad-eval/
├── prompts/
│   └── test_suite.json       # 40 prompts across 4 tiers
├── scripts/
│   ├── run_inference.py      # Load model, generate .scad code
│   ├── run_eval.py           # Compile each .scad, score outputs
│   ├── print_report.py       # Pretty-print summary + markdown report
│   ├── submit_inference.sh   # SLURM job: inference (A100 GPU)
│   └── submit_eval.sh        # SLURM job: compile + eval (CPU)
└── results/                  # Created at runtime
    ├── raw_outputs.json
    ├── eval_results.json
    ├── report.md
    ├── scad_files/
    └── stl_files/
```

## Quickstart on BYU HPC

### 1. Clone/copy this directory to your scratch space

```bash
cp -r openscad-eval/ $SCRATCH/openscad-eval/
cd $SCRATCH/openscad-eval
```

### 2. Make scripts executable

```bash
chmod +x scripts/*.sh
```

### 3. Check/set the SLURM partition names

Edit the `#SBATCH --partition=` lines in both `.sh` files to match BYU's
partition names. Common ones are `gpu`, `gpulong`, `general`, `short`.

```bash
# Check available partitions
sinfo -s
```

### 4. Submit the inference job

```bash
cd scripts
sbatch submit_inference.sh
```

This runs on a single A100 (80GB). The 27B model in bfloat16 fits comfortably.
Expected runtime: ~45-90 minutes for all 40 prompts.

```bash
# Monitor the job
squeue -u $USER
tail -f logs/inference_<JOBID>.out
```

### 5. After inference completes, submit eval

```bash
sbatch submit_eval.sh
```

This runs on a CPU node. OpenSCAD is downloaded as an AppImage automatically.
Expected runtime: ~10-20 minutes.

### 6. Print the report

```bash
source .venv/bin/activate
python scripts/print_report.py
```

## Running locally (dev/test)

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create env
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install torch transformers accelerate huggingface_hub

# Run inference on just tier 1 (fast, for testing)
python scripts/run_inference.py \
    --model ziaoliu/Qwen3.5-27B-OpenSCAD-Instruct \
    --tiers 1 \
    --output results/raw_outputs_t1.json

# Run eval (requires openscad installed locally)
python scripts/run_eval.py \
    --inputs results/raw_outputs_t1.json \
    --output results/eval_results_t1.json

# Print report
python scripts/print_report.py --results results/eval_results_t1.json
```

## Interpreting Results

| Metric | What it means |
|--------|---------------|
| **Compile rate** | Did OpenSCAD produce a valid STL? Core quality gate. |
| **Parametric rate** | Does the code use named variables? Critical for usability. |
| **Keyword hit rate** | Fraction of expected OpenSCAD primitives used. Proxy for semantic match. |

### What to expect and what it implies

| Result pattern | Implication |
|----------------|-------------|
| Compile rate < 70% | SFT was insufficient — RLVR with compile reward is a clear target |
| High compile, low keyword hits | CADMonkey problem — model generates valid but wrong geometry. CLIP reward needed. |
| Low parametric rate | Model hardcodes values — fine-tune with more parametric examples |
| Tier 1 good, Tier 3-4 poor | Expected — indicates where complexity ceiling is |

## Adding more prompts

Edit `prompts/test_suite.json`. Each entry needs:
```json
{
  "id": "t2_011",
  "tier": 2,
  "tier_name": "assemblies",
  "prompt": "...",
  "expected_keywords": ["cube", "cylinder"],
  "expected_stl": true
}
```

## Changing the model

Pass `--model <hf_model_id>` to `run_inference.py` or edit `MODEL=` in
`submit_inference.sh`. Works with any HuggingFace causal LM.
