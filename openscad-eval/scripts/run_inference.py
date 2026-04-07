#!/usr/bin/env python3
"""
run_inference.py
Loads ziaoliu/Qwen3.5-27B-OpenSCAD-Instruct (or any HF model) and generates
OpenSCAD code for every prompt in the test suite.

Usage:
    python run_inference.py \
        --model ziaoliu/Qwen3.5-27B-OpenSCAD-Instruct \
        --prompts ../prompts/test_suite.json \
        --output ../results/raw_outputs.json
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = (
    "You are an expert OpenSCAD programmer. "
    "When given a description of a 3D object, respond with a complete, "
    "compilable OpenSCAD script and nothing else. "
    "Do not include any explanation or markdown fences — output only valid OpenSCAD code."
)


def extract_scad(raw: str) -> str:
    """Strip markdown fences if the model ignores the system prompt."""
    # Try to extract from ```openscad ... ``` or ``` ... ```
    fenced = re.search(r"```(?:openscad)?\s*\n(.*?)```", raw, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return raw.strip()


def load_model(model_id: str, device: str):
    print(f"[INFO] Loading tokenizer from {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    print(f"[INFO] Loading model in bfloat16 on {device}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def generate_scad(model, tokenizer, prompt: str, max_new_tokens: int = 2048) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    # Use apply_chat_template if available, otherwise fall back to manual format
    try:
        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
    except Exception:
        text = f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\n{prompt}\n<|assistant|>\n"
        input_ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)

    prompt_tokens = input_ids.shape[-1]
    t0 = time.time()

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy for reproducibility
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    elapsed = time.time() - t0
    new_tokens = output_ids.shape[-1] - prompt_tokens
    raw = tokenizer.decode(output_ids[0][prompt_tokens:], skip_special_tokens=True)

    return {
        "raw": raw,
        "scad": extract_scad(raw),
        "prompt_tokens": prompt_tokens,
        "output_tokens": new_tokens,
        "elapsed_s": round(elapsed, 2),
    }


def load_checkpoint(checkpoint_dir: str) -> dict:
    """Return a dict of already-completed prompt_id -> result."""
    done = {}
    ckpt_path = Path(checkpoint_dir)
    if ckpt_path.exists():
        for f in ckpt_path.glob("*.json"):
            try:
                data = json.loads(f.read_text())
                done[data["id"]] = data
            except Exception:
                pass
    return done


def save_checkpoint(checkpoint_dir: str, result: dict):
    """Atomically save a single result shard."""
    ckpt_path = Path(checkpoint_dir) / f"{result['id']}.json"
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.rename(ckpt_path)  # atomic on POSIX


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ziaoliu/Qwen3.5-27B-OpenSCAD-Instruct")
    parser.add_argument("--prompts", default="../prompts/test_suite.json")
    parser.add_argument("--output", default="../results/raw_outputs.json")
    parser.add_argument("--checkpoint_dir", default="../results/checkpoints",
                        help="Per-prompt checkpoint shards. Allows safe resume after preemption.")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--tiers", nargs="+", type=int, default=[1, 2, 3, 4],
                        help="Which tiers to run (e.g. --tiers 1 2)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    if device == "cuda":
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}, {props.total_memory // 1024**3}GB")

    with open(args.prompts) as f:
        suite = json.load(f)
    suite = [p for p in suite if p["tier"] in args.tiers]

    # Resume from checkpoint — skip already-completed prompts
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    completed = load_checkpoint(args.checkpoint_dir)
    remaining = [p for p in suite if p["id"] not in completed]

    print(f"[INFO] Total prompts : {len(suite)}")
    print(f"[INFO] Already done  : {len(completed)} (loaded from {args.checkpoint_dir})")
    print(f"[INFO] To generate   : {len(remaining)}")

    if remaining:
        model, tokenizer = load_model(args.model, device)
        for i, item in enumerate(remaining):
            print(f"[{i+1}/{len(remaining)}] {item['id']} ({item['tier_name']}) — {item['prompt'][:60]}...")
            gen = generate_scad(model, tokenizer, item["prompt"], args.max_new_tokens)
            result = {**item, **gen}
            save_checkpoint(args.checkpoint_dir, result)
            completed[item["id"]] = result
            print(f"  → {gen['output_tokens']} tokens in {gen['elapsed_s']}s")
    else:
        print("[INFO] All prompts already completed — assembling final output.")

    # Merge all shards in original suite order
    results = [completed[p["id"]] for p in suite if p["id"] in completed]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[DONE] {len(results)} results saved to {args.output}")


if __name__ == "__main__":
    main()
