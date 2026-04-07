#!/usr/bin/env python3
"""
print_report.py
Reads eval_results.json and prints a readable report to stdout.
Also saves a markdown report for inclusion in a paper or README.

Usage:
    python print_report.py --results ../results/eval_results.json
"""

import argparse
import json
from pathlib import Path


TIER_DESCRIPTIONS = {
    1: "Primitives (basic shapes, simple differences)",
    2: "Assemblies (multi-part objects, real-world items)",
    3: "Mechanical (gears, brackets, precise tolerances)",
    4: "Complex (parametric algorithms, organic forms)",
}


def render_bar(value: float, width: int = 20) -> str:
    filled = int(value * width)
    return "█" * filled + "░" * (width - filled) + f" {value:.0%}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="../results/eval_results.json")
    parser.add_argument("--md_output", default="../results/report.md")
    args = parser.parse_args()

    with open(args.results) as f:
        data = json.load(f)

    summary = data["summary"]
    results = data["results"]

    # ── Console report ────────────────────────────────────────────
    print("\n" + "="*65)
    print(" OPENSCAD MODEL EVALUATION REPORT")
    print("="*65)

    print(f"\n{'OVERALL METRICS':}")
    print(f"  Total prompts evaluated : {summary['total_prompts']}")
    print(f"  Compile success rate    : {render_bar(summary['overall_compile_rate'])}")
    print(f"  Parametric code rate    : {render_bar(summary['overall_parametric_rate'])}")
    print(f"  Avg keyword hit rate    : {render_bar(summary['overall_avg_keyword_hit_rate'])}")

    print(f"\n{'BY TIER':}")
    for tier_key, metrics in summary["by_tier"].items():
        tier_num = int(tier_key.split("_")[1])
        desc = TIER_DESCRIPTIONS.get(tier_num, "")
        print(f"\n  Tier {tier_num} — {desc}")
        print(f"    Compile     {render_bar(metrics['compile_rate'])}")
        print(f"    Parametric  {render_bar(metrics['parametric_rate'])}")
        print(f"    Keywords    {render_bar(metrics['avg_keyword_hit_rate'])}")

    # ── Failed prompts ────────────────────────────────────────────
    failures = [r for r in results if not r["compile_success"]]
    if failures:
        print(f"\n{'COMPILE FAILURES ({len(failures)}):':}")
        for r in failures:
            err = r.get("compile_error", "")[:80].replace("\n", " ")
            print(f"  [{r['id']}] {r['prompt'][:55]}...")
            print(f"    Error: {err}")

    # ── Best and worst prompts ─────────────────────────────────────
    scored = [r for r in results if r["compile_success"]]
    if scored:
        best = max(scored, key=lambda r: r.get("keyword_hit_rate", 0))
        print(f"\n  Best semantic match: [{best['id']}] {best['prompt'][:60]}")
        print(f"    keyword_hit_rate={best.get('keyword_hit_rate', 0):.0%}, "
              f"lines={best.get('total_lines', 0)}, "
              f"has_modules={best.get('has_modules', False)}")

    # ── Markdown report ───────────────────────────────────────────
    md_lines = [
        "# OpenSCAD Model Evaluation Report\n",
        "## Overall Metrics\n",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total prompts | {summary['total_prompts']} |",
        f"| Compile rate | {summary['overall_compile_rate']:.1%} |",
        f"| Parametric rate | {summary['overall_parametric_rate']:.1%} |",
        f"| Avg keyword hit rate | {summary['overall_avg_keyword_hit_rate']:.1%} |",
        "",
        "## Results by Tier\n",
        "| Tier | Description | Compile | Parametric | Keywords |",
        "|------|-------------|---------|------------|----------|",
    ]
    for tier_key, metrics in summary["by_tier"].items():
        tier_num = int(tier_key.split("_")[1])
        desc = TIER_DESCRIPTIONS.get(tier_num, "")
        md_lines.append(
            f"| {tier_num} | {desc} | "
            f"{metrics['compile_rate']:.0%} | "
            f"{metrics['parametric_rate']:.0%} | "
            f"{metrics['avg_keyword_hit_rate']:.0%} |"
        )

    md_lines += [
        "",
        "## Per-Prompt Results\n",
        "| ID | Tier | Compile | Parameters | KW Rate | Lines | Prompt |",
        "|----|------|---------|------------|---------|-------|--------|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['id']} | {r['tier']} | "
            f"{'✓' if r['compile_success'] else '✗'} | "
            f"{'✓' if r.get('has_parameters') else '✗'} | "
            f"{r.get('keyword_hit_rate', 0):.0%} | "
            f"{r.get('total_lines', 0)} | "
            f"{r['prompt'][:50]}... |"
        )

    Path(args.md_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_output).write_text("\n".join(md_lines))
    print(f"\n  Markdown report saved to {args.md_output}")


if __name__ == "__main__":
    main()
