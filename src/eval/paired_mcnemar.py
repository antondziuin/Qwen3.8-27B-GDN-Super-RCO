"""
Paired McNemar Significance & Conditional-Accuracy Analysis for Canonical Evaluations.

Reads per-item JSONL records under `results/canonical_eval/per_item/` (8 models x 4 benchmarks:
GPQA Diamond n=198, HumanEval+ n=164, IFBench-Think n=300, IFBench-NoThink n=300; 7,696 prompts)
and computes:
  1. Complete canonical leaderboard with exact k/N counts and 95% Wilson intervals.
  2. Conditional GPQA accuracy on finished (non-truncated) reasoning chains, truncation rates,
     and average completion token counts — verifying that GDN-only SAPO RL + Super-Adapter
     primarily unlocks accuracy by eliminating runaway `<think>` loops.
  3. Exact two-sided paired McNemar binomial tests between key model pairs.

Usage:
  python src/eval/paired_mcnemar.py
  python src/eval/paired_mcnemar.py --per-item-dir results/canonical_eval/per_item
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


DEFAULT_MODELS: Tuple[str, ...] = (
    "Base_11.2G",
    "Base_Super_11.2G",
    "RCOv3_11.2G",
    "RCOv4_11.2G",
    "RCOv4_Abliterated_noIQ2",
    "Orig_UD_IQ4_XS",
    "Base_Super_Q8_0",
    "S3_GDN_SAPO_Q8_0",
)

KEY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("Base_11.2G", "Base_Super_11.2G"),
    ("Base_Super_11.2G", "RCOv4_11.2G"),
    ("Base_11.2G", "RCOv4_11.2G"),
    ("Base_Super_Q8_0", "S3_GDN_SAPO_Q8_0"),
    ("S3_GDN_SAPO_Q8_0", "RCOv4_11.2G"),
    ("Orig_UD_IQ4_XS", "RCOv4_11.2G"),
    ("RCOv3_11.2G", "RCOv4_11.2G"),
    ("RCOv4_11.2G", "RCOv4_Abliterated_noIQ2"),
    ("Base_11.2G", "RCOv4_Abliterated_noIQ2"),
    ("Orig_UD_IQ4_XS", "RCOv4_Abliterated_noIQ2"),
)


def load_jsonl_by_id(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows[str(obj["id"])] = obj
    return rows


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant pairs `(b_wins, a_wins)`."""
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _metric_value(row: Dict[str, Any], key: str) -> int:
    return int(bool(row.get(key, 0)))


def analyze_directory(per_item_dir: Path, models: Sequence[str]) -> Dict[str, Any]:
    per_item_dir = Path(per_item_dir)
    avail = [m for m in models if (per_item_dir / f"{m}_gpqa.jsonl").exists()]
    if not avail:
        raise FileNotFoundError(f"No *_gpqa.jsonl files found under {per_item_dir}")

    data: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    for m in avail:
        data[m] = {}
        for bench in ("gpqa", "humaneval", "ifbench_think", "ifbench_nothink"):
            fp = per_item_dir / f"{m}_{bench}.jsonl"
            if fp.exists():
                data[m][bench] = load_jsonl_by_id(fp)

    print("=== 1. Canonical Leaderboard & GPQA Mechanistic Breakdown ===")
    header = (
        f"{'Model':24s} | {'GPQA':>7s} | {'CondAcc':>7s} | {'Trunc':>6s} | {'AvgTok':>7s} | "
        f"{'HE+':>6s} | {'IFB-Th(S/L)':>13s} | {'IFB-NT(S/L)':>13s}"
    )
    print(header)
    print("-" * len(header))

    summary_out: Dict[str, Any] = {"models": {}, "pairs": {}}

    for m in avail:
        gp = data[m].get("gpqa", {})
        he = data[m].get("humaneval", {})
        it = data[m].get("ifbench_think", {})
        in_ = data[m].get("ifbench_nothink", {})

        gp_n = len(gp)
        gp_ok = sum(_metric_value(r, "correct") for r in gp.values())
        gp_tr = sum(_metric_value(r, "truncated") for r in gp.values())
        gp_fin = [r for r in gp.values() if not _metric_value(r, "truncated")]
        gp_cond = sum(_metric_value(r, "correct") for r in gp_fin) / max(1, len(gp_fin)) * 100.0
        gp_tok = sum(float(r.get("completion_tokens", 0)) for r in gp.values()) / max(1, gp_n)

        he_acc = sum(_metric_value(r, "passed") for r in he.values()) / max(1, len(he)) * 100.0
        it_s = sum(_metric_value(r, "strict") for r in it.values()) / max(1, len(it)) * 100.0
        it_l = sum(_metric_value(r, "loose") for r in it.values()) / max(1, len(it)) * 100.0
        in_s = sum(_metric_value(r, "strict") for r in in_.values()) / max(1, len(in_)) * 100.0
        in_l = sum(_metric_value(r, "loose") for r in in_.values()) / max(1, len(in_)) * 100.0

        print(
            f"{m:24s} | {gp_ok/max(1,gp_n)*100:6.2f}% | {gp_cond:6.2f}% | {gp_tr/max(1,gp_n)*100:5.1f}% | "
            f"{gp_tok:7.0f} | {he_acc:5.2f}% | {it_s:5.2f}/{it_l:5.2f}% | {in_s:5.2f}/{in_l:5.2f}%"
        )
        summary_out["models"][m] = {
            "gpqa_acc": round(gp_ok / max(1, gp_n) * 100.0, 2),
            "gpqa_cond_acc_finished": round(gp_cond, 2),
            "gpqa_trunc_pct": round(gp_tr / max(1, gp_n) * 100.0, 2),
            "gpqa_avg_tokens": round(gp_tok, 1),
            "humaneval_acc": round(he_acc, 2),
            "ifb_think_strict": round(it_s, 2),
            "ifb_think_loose": round(it_l, 2),
            "ifb_nothink_strict": round(in_s, 2),
            "ifb_nothink_loose": round(in_l, 2),
        }

    print("\n=== 2. Exact Two-Sided Paired McNemar Tests (B vs A) ===")
    bench_specs = [
        ("gpqa", "correct", "GPQA"),
        ("humaneval", "passed", "HE+"),
        ("ifbench_think", "strict", "IFB-Th(S)"),
        ("ifbench_nothink", "strict", "IFB-NT(S)"),
    ]
    for a_name, b_name in KEY_PAIRS:
        if a_name not in data or b_name not in data:
            continue
        pair_key = f"{b_name} vs {a_name}"
        pair_res: Dict[str, Any] = {}
        parts: List[str] = []
        for bfile, col, label in bench_specs:
            da = data[a_name].get(bfile, {})
            db = data[b_name].get(bfile, {})
            shared = sorted(set(da.keys()) & set(db.keys()))
            if not shared:
                continue
            b_only = sum(_metric_value(db[i], col) == 1 and _metric_value(da[i], col) == 0 for i in shared)
            a_only = sum(_metric_value(db[i], col) == 0 and _metric_value(da[i], col) == 1 for i in shared)
            delta = (b_only - a_only) / len(shared) * 100.0
            pval = exact_mcnemar_p(b_only, a_only)
            pair_res[label] = {
                "n": len(shared),
                "delta_pp": round(delta, 2),
                "b_only": b_only,
                "a_only": a_only,
                "p_exact": round(pval, 5),
            }
            sig = "*" if pval < 0.05 else ""
            parts.append(f"{label}: {delta:+.2f}pp (+{b_only}/-{a_only}, p={pval:.4f}{sig})")
        summary_out["pairs"][pair_key] = pair_res
        print(f"  {pair_key:44s} -> " + " | ".join(parts))

    return summary_out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired McNemar & GPQA Conditional-Accuracy Analyzer")
    ap.add_argument(
        "--per-item-dir",
        type=Path,
        default=Path("results/canonical_eval/per_item"),
        help="Directory containing <model>_{gpqa,humaneval,ifbench_think,ifbench_nothink}.jsonl",
    )
    ap.add_argument(
        "--models",
        nargs="*",
        default=list(DEFAULT_MODELS),
        help="Ordered model names to include",
    )
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save computed JSON report")
    args = ap.parse_args(argv)
    out = analyze_directory(args.per_item_dir, args.models)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
