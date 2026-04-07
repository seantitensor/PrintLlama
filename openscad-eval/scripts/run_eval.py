#!/usr/bin/env python3
"""
run_eval.py
Takes raw_outputs.json from run_inference.py, compiles each SCAD file
headlessly with OpenSCAD, and computes per-prompt metrics.

Metrics per prompt:
  - compile_success   (bool)   did openscad produce a valid STL?
  - stl_size_bytes    (int)    STL file size (0 if failed)
  - has_parameters    (bool)   does the code define named variables?
  - keyword_hits      (float)  fraction of expected_keywords present
  - compile_error     (str)    stderr on failure

Usage:
    python run_eval.py \
        --inputs ../results/raw_outputs.json \
        --output ../results/eval_results.json \
        --scad_dir ../results/scad_files \
        --stl_dir  ../results/stl_files
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


OPENSCAD_BIN = os.environ.get("OPENSCAD_BIN", "openscad")
COMPILE_TIMEOUT = 60  # seconds per file


def compile_scad(scad_code: str, stl_path: str) -> dict:
    """Write scad_code to a temp file and compile to STL."""
    with tempfile.NamedTemporaryFile(suffix=".scad", mode="w", delete=False) as f:
        f.write(scad_code)
        tmp_scad = f.name

    try:
        result = subprocess.run(
            [OPENSCAD_BIN, "-o", stl_path, tmp_scad],
            capture_output=True,
            text=True,
            timeout=COMPILE_TIMEOUT,
        )
        success = result.returncode == 0 and Path(stl_path).exists()
        stl_size = Path(stl_path).stat().st_size if success else 0
        return {
            "compile_success": success,
            "stl_size_bytes": stl_size,
            "compile_stdout": result.stdout[:500],
            "compile_error": result.stderr[:500] if not success else "",
        }
    except subprocess.TimeoutExpired:
        return {
            "compile_success": False,
            "stl_size_bytes": 0,
            "compile_stdout": "",
            "compile_error": f"TIMEOUT after {COMPILE_TIMEOUT}s",
        }
    except FileNotFoundError:
        return {
            "compile_success": False,
            "stl_size_bytes": 0,
            "compile_stdout": "",
            "compile_error": f"OpenSCAD binary not found at '{OPENSCAD_BIN}'. Set OPENSCAD_BIN env var.",
        }
    finally:
        Path(tmp_scad).unlink(missing_ok=True)


def has_parameters(scad_code: str) -> bool:
    """Check if the code defines named variables (parametric design indicator)."""
    # Look for lines like: var_name = value;  (not inside a module/function call)
    param_pattern = re.compile(r"^\s*[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*[\d\.\-]", re.MULTILINE)
    matches = param_pattern.findall(scad_code)
    return len(matches) >= 2  # at least 2 named parameters


def keyword_hit_rate(scad_code: str, keywords: list) -> float:
    """Fraction of expected OpenSCAD keywords found in the code."""
    if not keywords:
        return 1.0
    code_lower = scad_code.lower()
    hits = sum(1 for kw in keywords if kw.lower() in code_lower)
    return round(hits / len(keywords), 3)


def code_quality_score(scad_code: str) -> dict:
    """Heuristic code quality signals."""
    lines = scad_code.splitlines()
    comment_lines = sum(1 for l in lines if l.strip().startswith("//"))
    has_modules = bool(re.search(r"\bmodule\b", scad_code))
    has_functions = bool(re.search(r"\bfunction\b", scad_code))
    uses_for_loops = bool(re.search(r"\bfor\b\s*\(", scad_code))
    total_lines = len([l for l in lines if l.strip()])

    return {
        "total_lines": total_lines,
        "comment_ratio": round(comment_lines / max(total_lines, 1), 3),
        "has_modules": has_modules,
        "has_functions": has_functions,
        "uses_for_loops": uses_for_loops,
    }


def tier_summary(results: list) -> dict:
    """Aggregate metrics by tier."""
    tiers = {}
    for r in results:
        t = r["tier"]
        if t not in tiers:
            tiers[t] = {
                "tier_name": r["tier_name"],
                "count": 0,
                "compile_success": 0,
                "has_parameters": 0,
                "keyword_hit_rate_sum": 0.0,
            }
        tiers[t]["count"] += 1
        tiers[t]["compile_success"] += int(r["compile_success"])
        tiers[t]["has_parameters"] += int(r.get("has_parameters", False))
        tiers[t]["keyword_hit_rate_sum"] += r.get("keyword_hit_rate", 0.0)

    summary = {}
    for t, v in sorted(tiers.items()):
        n = v["count"]
        summary[f"tier_{t}_{v['tier_name']}"] = {
            "count": n,
            "compile_rate": round(v["compile_success"] / n, 3),
            "parametric_rate": round(v["has_parameters"] / n, 3),
            "avg_keyword_hit_rate": round(v["keyword_hit_rate_sum"] / n, 3),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", default="../results/raw_outputs.json")
    parser.add_argument("--output", default="../results/eval_results.json")
    parser.add_argument("--scad_dir", default="../results/scad_files")
    parser.add_argument("--stl_dir", default="../results/stl_files")
    args = parser.parse_args()

    Path(args.scad_dir).mkdir(parents=True, exist_ok=True)
    Path(args.stl_dir).mkdir(parents=True, exist_ok=True)

    with open(args.inputs) as f:
        raw_outputs = json.load(f)

    print(f"[INFO] Evaluating {len(raw_outputs)} outputs")
    print(f"[INFO] Using OpenSCAD binary: {OPENSCAD_BIN}")

    results = []
    for i, item in enumerate(raw_outputs):
        pid = item["id"]
        scad_code = item.get("scad", "")

        # Save .scad file
        scad_path = Path(args.scad_dir) / f"{pid}.scad"
        scad_path.write_text(scad_code)

        # Compile
        stl_path = str(Path(args.stl_dir) / f"{pid}.stl")
        compile_result = compile_scad(scad_code, stl_path)

        # Scoring
        params = has_parameters(scad_code)
        kw_rate = keyword_hit_rate(scad_code, item.get("expected_keywords", []))
        quality = code_quality_score(scad_code)

        result = {
            **item,
            **compile_result,
            "has_parameters": params,
            "keyword_hit_rate": kw_rate,
            **quality,
        }
        results.append(result)

        status = "✓" if compile_result["compile_success"] else "✗"
        print(
            f"[{i+1}/{len(raw_outputs)}] {status} {pid} | "
            f"compile={'OK' if compile_result['compile_success'] else 'FAIL'} | "
            f"kw={kw_rate:.2f} | "
            f"params={params}"
        )
        if not compile_result["compile_success"]:
            err = compile_result["compile_error"][:100].replace("\n", " ")
            print(f"   ERROR: {err}")

    # Overall summary
    total = len(results)
    compiled = sum(1 for r in results if r["compile_success"])
    parametric = sum(1 for r in results if r.get("has_parameters"))
    avg_kw = sum(r.get("keyword_hit_rate", 0) for r in results) / total

    overall = {
        "total_prompts": total,
        "overall_compile_rate": round(compiled / total, 3),
        "overall_parametric_rate": round(parametric / total, 3),
        "overall_avg_keyword_hit_rate": round(avg_kw, 3),
        "by_tier": tier_summary(results),
    }

    output = {"summary": overall, "results": results}

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    # Print summary table
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Total prompts:      {total}")
    print(f"Compile rate:       {compiled}/{total} ({overall['overall_compile_rate']:.1%})")
    print(f"Parametric rate:    {parametric}/{total} ({overall['overall_parametric_rate']:.1%})")
    print(f"Avg keyword hits:   {overall['overall_avg_keyword_hit_rate']:.1%}")
    print("\nBy tier:")
    for tier_key, metrics in overall["by_tier"].items():
        print(
            f"  {tier_key:35s} "
            f"compile={metrics['compile_rate']:.0%}  "
            f"parametric={metrics['parametric_rate']:.0%}  "
            f"keywords={metrics['avg_keyword_hit_rate']:.0%}"
        )
    print(f"\nFull results saved to {args.output}")


if __name__ == "__main__":
    main()
