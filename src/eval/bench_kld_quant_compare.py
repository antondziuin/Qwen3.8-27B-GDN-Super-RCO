"""
KL-Divergence & Top-1 Agreement Benchmark via llama-perplexity (run when GPU is free!).

Compares quantization fidelity against a BF16 (or Q8_0) reference logits file using:
  Step 1: Dump reference log-probabilities once via `--kl-divergence-base <ref.kld>`
  Step 2: Measure Mean KLD, Max KLD, Top-1 agreement, and Perplexity for every quant
          (RCO-v3 11.2 GiB, RCO-v3 9.2 GiB, Orig UD-IQ4_XS, and any matched-quant ablation).

Example usage (when GPU is idle):
  # 1. Dump BF16 (or Q8_0) reference logits on WikiText-2 test (100 chunks x 512 tokens):
  python bench_kld_quant_compare.py \\
    --ref-model path/to/Qwen3.8-27B-BF16.gguf \\
    --dataset path/to/wiki.test.raw \\
    --kld-base ref_bf16_wikitext2.kld \\
    --chunks 100 --ctx 512 --ref-ngl 0 \\
    --models \\
      "RCOv4_16GB_11.2GiB=path/to/Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf" \\
      "Base_11.2G=path/to/Qwen3.8-27B-Base-DP-11.2GiB.gguf" \\
      "Orig_UD_IQ4_XS=path/to/Qwen3.8-27B-UD-IQ4_XS.gguf"

  # 2. If ref_bf16_wikitext2.kld already exists, omit --ref-model to skip Step 1!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List

_LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
DEFAULT_PPL_BIN = (
    _LLAMA_CPP_DIR / "build" / "bin" / "llama-perplexity"
    if os.name != "nt"
    else _LLAMA_CPP_DIR / "build" / "bin" / "Release" / "llama-perplexity.exe"
)
DEFAULT_CUDA_BIN = Path(os.environ.get("CUDA_PATH", "")) / "bin" if os.environ.get("CUDA_PATH") else Path("")
DEFAULT_OUT_JSON = Path(os.environ.get("KLD_OUT_JSON", "./results/canonical_eval/kld_quant_comparison.json"))


def _make_env(ppl_bin: Path) -> dict:
    env = os.environ.copy()
    extra = [str(ppl_bin.parent)]
    if os.name == "nt" and str(DEFAULT_CUDA_BIN) not in ("", ".") and DEFAULT_CUDA_BIN.exists():
        extra.append(str(DEFAULT_CUDA_BIN))
    env["PATH"] = os.pathsep.join(extra) + os.pathsep + env.get("PATH", "")
    if os.name != "nt":
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{ppl_bin.parent}:{ld}" if ld else str(ppl_bin.parent)
    return env


def _parse_kld_output(text: str) -> Dict[str, Any]:
    """Parse llama-perplexity --kl-divergence summary metrics from stdout/stderr (handles both ± and +/-)."""
    out: Dict[str, Any] = {}
    pm = r"(?:±|\+/-)"

    m_ppl = re.search(rf"(?:Final estimate:\s*PPL\s*=|Mean\s+PPL\(Q\)\s*:)\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_ppl:
        out["ppl"] = float(m_ppl.group(1))
        out["ppl_stderr"] = float(m_ppl.group(2))

    m_ratio = re.search(rf"Mean\s+PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_ratio:
        out["ppl_ratio"] = float(m_ratio.group(1))
        out["ppl_ratio_stderr"] = float(m_ratio.group(2))

    m_diff = re.search(rf"Mean\s+PPL\(Q\)-PPL\(base\)\s*:\s*([+-]?[0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_diff:
        out["ppl_diff"] = float(m_diff.group(1))
        out["ppl_diff_stderr"] = float(m_diff.group(2))

    m_kld = re.search(rf"Mean\s+KLD:\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_kld:
        out["mean_kld"] = float(m_kld.group(1))
        out["mean_kld_stderr"] = float(m_kld.group(2))

    m_max = re.search(r"Maximum\s+KLD:\s*([0-9.]+)", text)
    if m_max:
        out["max_kld"] = float(m_max.group(1))

    m_p99 = re.search(r"(?:99(?:\.0)?%\s+(?:quantile|KLD)):\s*([0-9.]+)", text)
    if m_p99:
        out["kld_p99"] = float(m_p99.group(1))

    m_med = re.search(r"Median\s+KLD:\s*([0-9.]+)", text)
    if m_med:
        out["kld_median"] = float(m_med.group(1))

    # Top-1 / same-top-p agreement reported by llama-perplexity KLD mode (supports both "87.318 ± 0.208 %" and "87.318% +/- 0.208%")
    m_top1 = re.search(rf"Same\s+top\s+p:\s*([0-9.]+)%?\s*{pm}\s*([0-9.]+)\s*%", text)
    if m_top1:
        out["top1_agreement_pct"] = float(m_top1.group(1))
        out["top1_agreement_stderr"] = float(m_top1.group(2))

    m_dppl = re.search(r"Delta\s+PPL:\s*([+-]?[0-9.]+)%", text)
    if m_dppl:
        out["delta_ppl_pct"] = float(m_dppl.group(1))

    return out


def _run_cmd(cmd: List[str], env: dict, log_path: Path) -> str:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        tail = proc.stdout[-1500:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}). Log tail:\n{tail}")
    return proc.stdout


def _ensure_wikitext_dataset(dataset_path: Path) -> Path:
    """Deterministically materialize WikiText-2 raw test split if dataset_path is missing or empty."""
    if dataset_path.exists() and dataset_path.stat().st_size > 0:
        return dataset_path
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(row["text"] for row in ds if row.get("text") is not None)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dataset_path.with_suffix(dataset_path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(dataset_path)
    print(
        f"Auto-generated WikiText-2 raw test corpus ({len(text):,} chars) -> {dataset_path}",
        flush=True,
    )
    return dataset_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute llama-perplexity KL-divergence and Top-1 agreement across GGUF quants.")
    parser.add_argument("--ppl-bin", type=Path, default=DEFAULT_PPL_BIN, help="Path to llama-perplexity executable.")
    parser.add_argument("--dataset", type=Path, required=True, help="Held-out raw text file (e.g. wikitext-2 wiki.test.raw).")
    parser.add_argument("--auto-wikitext", action="store_true", help="If --dataset is missing/empty, auto-generate from Salesforce/wikitext (wikitext-2-raw-v1, test split).")
    parser.add_argument("--prepare-dataset-only", action="store_true", help="Only ensure --dataset exists (with --auto-wikitext) and exit.")
    parser.add_argument("--kld-base", type=Path, default=None, help="Path to reference logits file (.kld).")
    parser.add_argument("--ref-model", type=str, default="", help="BF16/Q8_0 reference GGUF (ignored when --kld-base already exists and is non-empty).")
    parser.add_argument("--ref-ngl", type=int, default=0, help="-ngl for the reference model (use 0 for 54GB BF16 on CPU/RAM, or 99 on A100-80GB).")
    parser.add_argument("--ngl", type=int, default=99, help="-ngl for quantized models under test.")
    parser.add_argument("--ctx", type=int, default=512, help="Chunk context length (standard KLD: 512).")
    parser.add_argument("--chunks", type=int, default=100, help="Number of chunks to evaluate (standard: 100 = 51,200 tokens).")
    parser.add_argument("--threads", type=int, default=16, help="CPU threads.")
    parser.add_argument("--models", nargs="+", default=None, help="List of LABEL=PATH_TO_GGUF entries.")
    parser.add_argument("--skip-missing", action="store_true", help="Warn and record status='missing' for absent model GGUFs instead of aborting.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    if args.auto_wikitext:
        _ensure_wikitext_dataset(args.dataset)
    if args.prepare_dataset_only:
        if not args.dataset.exists() or args.dataset.stat().st_size == 0:
            raise FileNotFoundError(f"Dataset file not found or empty: {args.dataset}")
        return

    if args.kld_base is None:
        parser.error("--kld-base is required unless --prepare-dataset-only is set")
    if not args.models:
        parser.error("--models is required unless --prepare-dataset-only is set")

    if not args.ppl_bin.exists():
        raise FileNotFoundError(f"llama-perplexity binary not found: {args.ppl_bin}")
    if not args.dataset.exists() or args.dataset.stat().st_size == 0:
        raise FileNotFoundError(f"Dataset file not found or empty: {args.dataset}")

    env = _make_env(args.ppl_bin)
    log_dir = args.out_json.parent / "kld_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Generate reference logits if not already cached
    if not args.kld_base.exists() or args.kld_base.stat().st_size == 0:
        ref_str = (args.ref_model or "").strip()
        ref_model = Path(ref_str) if ref_str else None
        if ref_model is None or not ref_model.is_file():
            raise FileNotFoundError(
                f"Reference logits file {args.kld_base} does not exist (or is empty); pass --ref-model <BF16_or_Q8_0.gguf> to generate it."
            )
        args.kld_base.parent.mkdir(parents=True, exist_ok=True)
        cmd_ref = [
            str(args.ppl_bin),
            "-m", str(ref_model),
            "-f", str(args.dataset),
            "-c", str(args.ctx),
            "--chunks", str(args.chunks),
            "-ngl", str(args.ref_ngl),
            "-t", str(args.threads),
            "-fa", "on",
            "--kl-divergence-base", str(args.kld_base),
        ]
        _run_cmd(cmd_ref, env, log_dir / "ref_dump.log")
        print(f"Saved reference logits -> {args.kld_base}")
    else:
        kld_mb = args.kld_base.stat().st_size / (1024 ** 2)
        print(f"Reusing existing reference logits: {args.kld_base} ({kld_mb:.1f} MiB) — skipping --ref-model check")

    # Step 2: Evaluate each quantized model against the reference logits
    results: Dict[str, Any] = {
        "dataset": str(args.dataset),
        "kld_base": str(args.kld_base),
        "ctx": args.ctx,
        "chunks": args.chunks,
        "models": {},
    }

    evaluated_count = 0
    for entry in args.models:
        if "=" not in entry:
            raise ValueError(f"Expected LABEL=PATH format, got: {entry}")
        label, m_str = entry.split("=", 1)
        m_path = Path(m_str)
        if not m_path.exists():
            if args.skip_missing:
                print(f"  [WARN] Skipping missing model {label}: {m_path}", flush=True)
                results["models"][label] = {"status": "missing", "path": str(m_path)}
                continue
            raise FileNotFoundError(f"Model not found for {label}: {m_path}")

        cmd = [
            str(args.ppl_bin),
            "-m", str(m_path),
            "-f", str(args.dataset),
            "-c", str(args.ctx),
            "--chunks", str(args.chunks),
            "-ngl", str(args.ngl),
            "-t", str(args.threads),
            "-fa", "on",
            "--kl-divergence",
            "--kl-divergence-base", str(args.kld_base),
        ]
        out_txt = _run_cmd(cmd, env, log_dir / f"kld_{label}.log")
        metrics = _parse_kld_output(out_txt)
        metrics["status"] = "ok"
        metrics["size_gib"] = round(m_path.stat().st_size / (1024 ** 3), 2)
        metrics["path"] = str(m_path)
        results["models"][label] = metrics
        evaluated_count += 1
        print(f"  [{label}] {metrics}")

    if evaluated_count == 0:
        raise RuntimeError("No models were evaluated (all specified GGUFs were missing).")

    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON summary -> {args.out_json}\n")

    # Print paste-ready Markdown table for HF README.md
    print("| Model | Size (GiB) | PPL | Mean KLD (nats) | Max KLD | Top-1 Agreement (%) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for label, m in results["models"].items():
        if m.get("status") == "missing":
            print(f"| `{label}` | MISSING | — | — | — | — |")
            continue
        ppl = f"{m['ppl']:.4f}" if "ppl" in m else "—"
        kld = f"{m['mean_kld']:.5f} ± {m.get('mean_kld_stderr', 0.0):.5f}" if "mean_kld" in m else "—"
        mx = f"{m['max_kld']:.3f}" if "max_kld" in m else "—"
        t1 = f"{m['top1_agreement_pct']:.2f}%" if "top1_agreement_pct" in m else "—"
        print(f"| `{label}` | {m['size_gib']:.2f} | {ppl} | {kld} | {mx} | {t1} |")


if __name__ == "__main__":
    main()
