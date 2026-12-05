"""
Canonical P0 Full-Benchmark Evaluation Runner for Qwen3.8-27B GGUF Builds.

Eliminates all small-slice / RNG-mismatch confounds from earlier scripts by evaluating
the FULL canonical test sets in deterministic order:
  1. GPQA Diamond (full 198 questions)  — Think ON, T=0.6, max_tokens=16384
  2. HumanEval+   (full 164 tasks)      — Think ON, T=0.6, max_tokens=4096 (import & helper preserving!)
  3. IFBench      (full 294 prompts)    — Think ON (T=0.6, 16384 cap) AND No-Think (T=0.0, 2048 cap)

Uses verified safe continuous-batched llama-server flags (#22):
  - Default fixed per-slot: -ngl 99 -np 16 -c 294912 -b 2048 -ub 512 -fa on -ctk q8_0 -ctv q8_0
  - Optional --kvu dynamic: -ngl 99 -np 16 -c 163840 -kvu -b 2048 -ub 512 -fa on -ctk q8_0 -ctv q8_0

Features:
  - ThreadPoolExecutor(max_workers=np) continuous batching
  - Thread-safe per-prompt incremental JSONL flush + full --resume skipping completed prompt IDs
  - Exact k/N counts, 95% Wilson CIs, truncation rates, conditional accuracies, and throughput
  - Supports single (--model + --name) or multi-model (--models name1=path1 name2=path2) runs

Example:
  python src/eval/run_p0_full_eval.py \
      --model ./models/Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf \
      --name RCOv4_11.2G \
      --out-dir ./results/canonical_eval \
      --benchmarks gpqa,humaneval,ifbench
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests


_LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
DEFAULT_SERVER_BIN = (
    _LLAMA_CPP_DIR / "build" / "bin" / "llama-server"
    if os.name != "nt"
    else _LLAMA_CPP_DIR / "build" / "bin" / "Release" / "llama-server.exe"
)
DEFAULT_OUT_DIR = Path(os.environ.get("EVAL_OUT_DIR", "./results/canonical_eval"))
DEFAULT_IFBENCH_REPO = Path(os.environ.get("IFBENCH_DIR", "./IFBench"))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Return (pct, ci_low_pct, ci_high_pct) for 95% Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return round(p * 100.0, 2), round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def _reconstruct_message_content(msg: Dict[str, Any]) -> str:
    """Return raw assistant text, reconstructing `<think>...</think>` if server split out `reasoning_content`."""
    raw_content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if reasoning and "<think>" not in raw_content and "</think>" not in raw_content:
        if raw_content.strip():
            return f"<think>\n{reasoning}\n</think>\n{raw_content}"
        # Truncated mid-think (no final content emitted) -> unclosed `<think>` so `_strip_thinking` returns ""
        return f"<think>\n{reasoning}"
    return raw_content


def _strip_thinking(content: str) -> str:
    """Remove <think>...</think> blocks cleanly (including pre-filled prompt <think> where only </think> appears).

    If truncated mid-think (unclosed <think>), returns only text preceding <think> (typically '').
    """
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    if "</think>" in cleaned:
        # Prompt pre-filled opening `<think>` (e.g., Qwen4 chat_template under `--reasoning-format none`)
        cleaned = cleaned.rsplit("</think>", 1)[1]
    if "<think>" in cleaned:
        # Unclosed think block (hit max_tokens before finishing thought); keep only text BEFORE <think>
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def _extract_python_block(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip("\n")
    return text.strip()


def assemble_humaneval_code(prompt: str, completion: str, entry_point: str) -> str:
    """Assemble runnable HumanEval+ solution while preserving top-level imports & helper defs from prompt.

    Fixes the bug where models emitting `def <entry_point>(...)` lost `from typing import ...`,
    `import math`, or prompt-defined helper functions (e.g., `encode_cyclic`).
    """
    code = _extract_python_block(completion)
    has_def = bool(re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE))

    if not has_def:
        lines = code.splitlines()
        first_nonempty = next((ln for ln in lines if ln.strip()), "")
        if first_nonempty and not first_nonempty.startswith((" ", "\t")):
            code = "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
        return prompt.rstrip("\n") + "\n" + code + "\n"

    # Extract top-level imports & helper definitions from prompt before entry_point
    prefix_chunks: List[str] = []
    parsed_ok = False
    try:
        # Prompts end at the docstring of `entry_point`; add `pass` so ast.parse succeeds
        tree = ast.parse(prompt + "\n    pass\n")
        prompt_lines = prompt.splitlines()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                seg = "\n".join(prompt_lines[node.lineno - 1 : node.end_lineno])
                if seg.strip() and seg.strip() not in code:
                    prefix_chunks.append(seg)
            elif isinstance(node, ast.FunctionDef) and node.name != entry_point:
                if not re.search(rf"^\s*def\s+{re.escape(node.name)}\b", code, flags=re.MULTILINE):
                    seg = "\n".join(prompt_lines[node.lineno - 1 : node.end_lineno])
                    if seg.strip():
                        prefix_chunks.append(seg)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                seg = "\n".join(prompt_lines[node.lineno - 1 : node.end_lineno])
                if seg.strip() and seg.strip() not in code:
                    prefix_chunks.append(seg)
        parsed_ok = True
    except SyntaxError:
        parsed_ok = False

    if not parsed_ok:
        for ln in prompt.splitlines():
            s = ln.strip()
            if (s.startswith("import ") or s.startswith("from ")) and s not in code:
                prefix_chunks.append(ln)

    header = ("\n".join(prefix_chunks) + "\n\n") if prefix_chunks else ""
    return header + code + "\n"


def _exec_humaneval(full_code: str, test_code: str, entry_point: str, timeout: float = 10.0) -> Tuple[bool, str]:
    script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tmp_path = tf.name
        proc = subprocess.run(
            [sys.executable, tmp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True, "pass"
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (err_tail[-1][:160] if err_tail else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"exc:{type(e).__name__}"
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _extract_gpqa_choice(ans: str) -> str:
    m = re.findall(r"Final Answer:\s*\(?([A-D])\)?", ans, flags=re.IGNORECASE)
    if not m:
        m = re.findall(r"(?:Answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?", ans)
    if not m:
        m = re.findall(r"\b([A-D])\b", ans[-100:])
    return m[-1].upper() if m else ""


def _make_server_env(server_bin: Path) -> dict:
    env = os.environ.copy()
    extra = [str(server_bin.parent)]

    env["PATH"] = os.pathsep.join(extra) + os.pathsep + env.get("PATH", "")
    if os.name != "nt":
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{server_bin.parent}:{ld}" if ld else str(server_bin.parent)
    return env


class LlamaServerHandle:
    """Context-managed llama-server process with clean log FD closing and SIGTERM->SIGKILL teardown."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        port: int,
        log_path: Path,
        np_slots: int = 16,
        ctx_size: int = 294912,
        use_kvu: bool = False,
        batch_size: int = 2048,
        ubatch_size: int = 512,
        ngl: int = 99,
        cache_type_k: str = "q8_0",
        cache_type_v: str = "q8_0",
        backend_sampling: bool = False,
        reasoning_format: str = "none",
        lora_path: Optional[Path] = None,
        extra_args: Optional[List[str]] = None,
    ) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.port = port
        self.log_path = log_path
        self.base_url = f"http://127.0.0.1:{port}"
        self.cmd = [
            str(server_bin),
            "-m", str(model_path),
            "-ngl", str(ngl),
            "-np", str(np_slots),
            "-c", str(ctx_size),
            "-b", str(batch_size),
            "-ub", str(ubatch_size),
            "-fa", "on",
            "-ctk", cache_type_k,
            "-ctv", cache_type_v,
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if use_kvu:
            self.cmd.append("-kvu")
        if backend_sampling:
            self.cmd.append("-bs")
        if lora_path is not None:
            self.cmd.extend(["--lora", str(lora_path)])
        has_reasoning_fmt = bool(extra_args and any(a == "--reasoning-format" or a.startswith("--reasoning-format=") for a in extra_args))
        if not has_reasoning_fmt and reasoning_format:
            # Keep raw `<think>...</think>` inline inside `message.content` (or override e.g. `deepseek`)
            self.cmd.extend(["--reasoning-format", reasoning_format])
        if extra_args:
            self.cmd.extend(extra_args)
        self._proc: Optional[subprocess.Popen] = None
        self._log_f = None

    def __enter__(self) -> "LlamaServerHandle":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[server] Starting: {' '.join(self.cmd)}", flush=True)
        self._log_f = open(self.log_path, "wb")
        self._proc = subprocess.Popen(
            self.cmd,
            env=_make_server_env(self.server_bin),
            stdout=self._log_f,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 240.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self._close_log()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"llama-server exited early (rc={self._proc.returncode}):\n{tail}")
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    print(f"[server] Ready at {self.base_url} (log={self.log_path.name})", flush=True)
                    return self
            except Exception:
                pass
            time.sleep(1.0)
        self.__exit__(None, None, None)
        raise TimeoutError(f"llama-server did not become healthy within 240s (log={self.log_path})")

    def _close_log(self) -> None:
        if self._log_f is not None:
            try:
                self._log_f.close()
            except Exception:
                pass
            self._log_f = None

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        self._proc = None
        self._close_log()
        time.sleep(1.5)


def _chat_request(
    base_url: str,
    prompt: str,
    max_tokens: int,
    enable_thinking: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    presence_penalty: float,
    seed: int,
    timeout: Any = (30.0, 3600.0),
    max_retries: int = 3,
) -> Tuple[str, str, int, float, float]:
    req_timeout = (30.0, float(timeout)) if isinstance(timeout, (int, float)) else timeout
    payload: Dict[str, Any] = {
        "model": "qwen",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if temperature > 0.0:
        payload.update(
            {
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "presence_penalty": presence_penalty,
            }
        )

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        t_att = time.perf_counter()
        try:
            r = requests.post(f"{base_url}/v1/chat/completions", json=payload, timeout=req_timeout)
            r.raise_for_status()
            d = r.json()
            ch = d["choices"][0]
            msg = ch["message"]
            raw_content = _reconstruct_message_content(msg)
            cleaned = _strip_thinking(raw_content)
            fin = str(ch.get("finish_reason") or "")
            ntok = int(d.get("usage", {}).get("completion_tokens", 0))
            tim = d.get("timings") or {}
            tps = float(tim.get("predicted_per_second", 0.0))
            pps = float(tim.get("prompt_per_second", 0.0))
            return cleaned, fin, ntok, tps, pps
        except Exception as e:
            dt = time.perf_counter() - t_att
            last_err = e
            print(f"  [WARN] chat attempt {attempt}/{max_retries} failed after {dt:.1f}s: {e}", flush=True)
            if attempt < max_retries:
                time.sleep(min(10.0, 2.0 ** attempt))
    raise RuntimeError(f"Chat completion failed after {max_retries} attempts: {last_err}")


def _load_existing_jsonl(path: Path) -> Dict[str, dict]:
    records: Dict[str, dict] = {}
    if not path.exists():
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "id" in rec:
                    records[str(rec["id"])] = rec
            except json.JSONDecodeError:
                continue
    return records


def _setup_ifbench(repo_dir: Path):
    if not repo_dir.exists():
        print(f"[IFBench] Cloning allenai/IFBench -> {repo_dir}", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/allenai/IFBench.git", str(repo_dir)], check=True)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    try:
        import evaluation_lib as ifeval_lib  # noqa: F401
        import nltk
    except ImportError:
        print("[IFBench] Installing IFBench verifier dependencies (syllapy, nltk, langdetect, ...)...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "syllapy", "nltk", "langdetect", "immutabledict", "emoji", "absl-py"],
            check=True,
        )
        import nltk
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    import evaluation_lib as ifeval_lib
    return ifeval_lib


def _load_canonical_gpqa(limit: int = 0) -> List[dict]:
    from datasets import load_dataset

    tok = os.environ.get("HF_TOKEN")
    rows = list(load_dataset("fingertap/GPQA-Diamond", split="test", token=tok))
    out = []
    for idx, r in enumerate(rows):
        out.append({"id": f"gpqa_{idx:03d}", "question": r["question"], "answer": str(r["answer"]).strip().upper()})
    return out[:limit] if limit > 0 else out


def _load_canonical_humaneval(limit: int = 0) -> List[dict]:
    from datasets import load_dataset

    tok = os.environ.get("HF_TOKEN")
    rows = list(load_dataset("evalplus/humanevalplus", split="test", token=tok))
    out = []
    for idx, r in enumerate(rows):
        tid = str(r.get("task_id") or f"HumanEval/{idx}")
        out.append(
            {
                "id": tid,
                "prompt": r["prompt"],
                "test": r["test"],
                "entry_point": r["entry_point"],
            }
        )
    return out[:limit] if limit > 0 else out


def _load_canonical_ifbench(repo_dir: Path, limit: int = 0) -> List[dict]:
    tok = os.environ.get("HF_TOKEN")
    try:
        from datasets import load_dataset

        rows = list(load_dataset("allenai/IFBench_test", split="train", token=tok))
    except Exception as e:
        local_jsonl = repo_dir / "data" / "IFBench_test.jsonl"
        if not local_jsonl.exists():
            raise RuntimeError(f"Failed to load allenai/IFBench_test ({e}) and no local {local_jsonl}") from e
        rows = [json.loads(ln) for ln in local_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    out = []
    for idx, r in enumerate(rows):
        rid = str(r.get("key", f"ifb_{idx:03d}"))
        out.append(
            {
                "id": rid,
                "key": r["key"],
                "prompt": r["prompt"],
                "instruction_id_list": r["instruction_id_list"],
                "kwargs": r["kwargs"],
            }
        )
    return out[:limit] if limit > 0 else out


def _run_concurrent_benchmark(
    bench_name: str,
    rows: List[dict],
    jsonl_path: Path,
    worker_fn,
    max_workers: int,
    resume: bool,
) -> List[dict]:
    existing = _load_existing_jsonl(jsonl_path) if resume else {}
    if not resume and jsonl_path.exists():
        jsonl_path.unlink()

    pending = [r for r in rows if r["id"] not in existing]
    total = len(rows)
    done_count = len(existing)
    print(f"  [{bench_name}] total={total} | resumed={done_count} | remaining={len(pending)} | workers={max_workers}", flush=True)

    lock = threading.Lock()
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if pending:
        with open(jsonl_path, "a", encoding="utf-8") as fout:
            def _wrapped(row: dict) -> dict:
                rec = worker_fn(row)
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    existing[str(rec["id"])] = rec
                    n_now = len(existing)
                    if n_now % 20 == 0 or n_now == total:
                        elapsed_m = (time.perf_counter() - t0) / 60.0
                        print(f"    [{bench_name}] {n_now}/{total} done ({elapsed_m:.1f}m)", flush=True)
                return rec

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(_wrapped, r) for r in pending]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    # Return in deterministic canonical row order
    return [existing[r["id"]] for r in rows if r["id"] in existing]


def eval_gpqa(base_url: str, rows: List[dict], jsonl_path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    def _one(row: dict) -> dict:
        prompt = (
            f"{row['question']}\n\n"
            "Reason carefully and end your final response with exactly: "
            "Final Answer: X (where X is A, B, C, or D)."
        )
        ans, fin, ntok, tps, pps = _chat_request(
            base_url=base_url,
            prompt=prompt,
            max_tokens=args.gpqa_max_tokens,
            enable_thinking=True,
            temperature=args.gpqa_temp,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            presence_penalty=args.presence_penalty,
            seed=args.seed,
            timeout=(30.0, args.request_timeout),
        )
        pred = _extract_gpqa_choice(ans)
        return {
            "id": row["id"],
            "gold": row["answer"],
            "pred": pred,
            "correct": int(pred == row["answer"]),
            "truncated": int(fin == "length"),
            "finish_reason": fin,
            "completion_tokens": ntok,
            "decode_tps": round(tps, 2),
            "prompt_tps": round(pps, 2),
        }

    recs = _run_concurrent_benchmark("gpqa", rows, jsonl_path, _one, args.np, args.resume)
    n = len(recs)
    k = sum(int(r["correct"]) for r in recs)
    trunc = sum(int(r["truncated"]) for r in recs)
    fin_recs = [r for r in recs if not r["truncated"]]
    fin_k = sum(int(r["correct"]) for r in fin_recs)
    acc, lo, hi = wilson_ci(k, n)
    tps_vals = [r["decode_tps"] for r in recs if r["decode_tps"] > 0]
    pps_vals = [r["prompt_tps"] for r in recs if r["prompt_tps"] > 0]
    return {
        "acc": acc,
        "ci95": [lo, hi],
        "correct": k,
        "total": n,
        "truncated_pct": round(trunc / max(1, n) * 100.0, 2),
        "finished_pct": round((n - trunc) / max(1, n) * 100.0, 2),
        "cond_acc_finished": round(fin_k / max(1, len(fin_recs)) * 100.0, 2) if fin_recs else 0.0,
        "avg_tokens": round(float(np.mean([r["completion_tokens"] for r in recs])), 1) if recs else 0.0,
        "avg_decode_tps": round(float(np.mean(tps_vals)), 1) if tps_vals else 0.0,
        "avg_prompt_tps": round(float(np.mean(pps_vals)), 1) if pps_vals else 0.0,
        "sampling": {"temp": args.gpqa_temp, "max_tokens": args.gpqa_max_tokens, "thinking": True},
    }


def eval_humaneval(base_url: str, rows: List[dict], jsonl_path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    def _one(row: dict) -> dict:
        prompt = (
            "Complete the following Python function. Output ONLY the complete valid Python code inside a ```python``` block.\n\n"
            f"```python\n{row['prompt']}\n```"
        )
        ans, fin, ntok, tps, pps = _chat_request(
            base_url=base_url,
            prompt=prompt,
            max_tokens=args.he_max_tokens,
            enable_thinking=True,
            temperature=args.he_temp,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            presence_penalty=args.presence_penalty,
            seed=args.seed,
            timeout=(30.0, args.request_timeout),
        )
        full_code = assemble_humaneval_code(row["prompt"], ans, row["entry_point"])
        passed, status = _exec_humaneval(full_code, row["test"], row["entry_point"], timeout=10.0)
        return {
            "id": row["id"],
            "entry_point": row["entry_point"],
            "passed": int(passed),
            "status": status,
            "truncated": int(fin == "length"),
            "finish_reason": fin,
            "completion_tokens": ntok,
            "decode_tps": round(tps, 2),
            "prompt_tps": round(pps, 2),
        }

    recs = _run_concurrent_benchmark("humaneval_plus", rows, jsonl_path, _one, args.np, args.resume)
    n = len(recs)
    k = sum(int(r["passed"]) for r in recs)
    trunc = sum(int(r["truncated"]) for r in recs)
    acc, lo, hi = wilson_ci(k, n)
    tps_vals = [r["decode_tps"] for r in recs if r["decode_tps"] > 0]
    return {
        "pass_at_1": acc,
        "ci95": [lo, hi],
        "passed": k,
        "total": n,
        "truncated_pct": round(trunc / max(1, n) * 100.0, 2),
        "avg_tokens": round(float(np.mean([r["completion_tokens"] for r in recs])), 1) if recs else 0.0,
        "avg_decode_tps": round(float(np.mean(tps_vals)), 1) if tps_vals else 0.0,
        "sampling": {"temp": args.he_temp, "max_tokens": args.he_max_tokens, "thinking": True},
    }


def eval_ifbench(
    base_url: str,
    rows: List[dict],
    ifeval_lib: Any,
    jsonl_path: Path,
    args: argparse.Namespace,
    enable_thinking: bool,
) -> Dict[str, Any]:
    mode_tag = "ifbench_think" if enable_thinking else "ifbench_nothink"
    max_tokens = args.ifb_think_max_tokens if enable_thinking else args.ifb_nothink_max_tokens
    temp = args.ifb_think_temp if enable_thinking else args.ifb_nothink_temp
    pres_pen = args.presence_penalty if enable_thinking else 0.0
    # IFBench evaluation_lib uses shared NLTK/langdetect helpers; guard checker with a lightweight lock
    eval_lock = threading.Lock()

    def _one(row: dict) -> dict:
        ans, fin, ntok, tps, pps = _chat_request(
            base_url=base_url,
            prompt=row["prompt"],
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            temperature=temp,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            presence_penalty=pres_pen,
            seed=args.seed,
            timeout=(30.0, args.request_timeout),
        )
        inp = ifeval_lib.InputExample(
            key=row["key"],
            instruction_id_list=row["instruction_id_list"],
            prompt=row["prompt"],
            kwargs=[{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]],
        )
        with eval_lock:
            strict_ok = bool(ifeval_lib.test_instruction_following_strict(inp, {row["prompt"]: ans}).follow_all_instructions)
            loose_ok = bool(ifeval_lib.test_instruction_following_loose(inp, {row["prompt"]: ans}).follow_all_instructions)
        return {
            "id": row["id"],
            "strict": int(strict_ok),
            "loose": int(loose_ok),
            "truncated": int(fin == "length"),
            "finish_reason": fin,
            "completion_tokens": ntok,
            "decode_tps": round(tps, 2),
            "prompt_tps": round(pps, 2),
        }

    recs = _run_concurrent_benchmark(mode_tag, rows, jsonl_path, _one, args.np, args.resume)
    n = len(recs)
    k_s = sum(int(r["strict"]) for r in recs)
    k_l = sum(int(r["loose"]) for r in recs)
    trunc = sum(int(r["truncated"]) for r in recs)
    fin_recs = [r for r in recs if not r["truncated"]]
    fin_s = sum(int(r["strict"]) for r in fin_recs)
    s_acc, s_lo, s_hi = wilson_ci(k_s, n)
    l_acc, l_lo, l_hi = wilson_ci(k_l, n)
    tps_vals = [r["decode_tps"] for r in recs if r["decode_tps"] > 0]
    return {
        "strict_acc": s_acc,
        "strict_ci95": [s_lo, s_hi],
        "strict_passed": k_s,
        "loose_acc": l_acc,
        "loose_ci95": [l_lo, l_hi],
        "loose_passed": k_l,
        "total": n,
        "truncated_pct": round(trunc / max(1, n) * 100.0, 2),
        "finished_pct": round((n - trunc) / max(1, n) * 100.0, 2),
        "cond_strict_finished": round(fin_s / max(1, len(fin_recs)) * 100.0, 2) if fin_recs else 0.0,
        "avg_tokens": round(float(np.mean([r["completion_tokens"] for r in recs])), 1) if recs else 0.0,
        "avg_decode_tps": round(float(np.mean(tps_vals)), 1) if tps_vals else 0.0,
        "sampling": {"temp": temp, "max_tokens": max_tokens, "thinking": enable_thinking},
    }


def _expand_benchmarks(raw: str) -> List[str]:
    out: List[str] = []
    for item in [x.strip().lower() for x in raw.split(",") if x.strip()]:
        if item == "ifbench":
            out.extend(["ifbench_think", "ifbench_nothink"])
        elif item in ("gpqa", "humaneval", "ifbench_think", "ifbench_nothink"):
            out.append(item)
        else:
            raise ValueError(f"Unknown benchmark {item!r} (valid: gpqa, humaneval, ifbench, ifbench_think, ifbench_nothink)")
    # Deduplicate while preserving order
    return list(dict.fromkeys(out))


def _parse_targets(args: argparse.Namespace) -> List[Tuple[str, Optional[Path], Optional[Path]]]:
    targets: List[Tuple[str, Optional[Path], Optional[Path]]] = []
    if args.server_url:
        name = args.name or "external_server"
        targets.append((name, Path(args.model) if args.model else None, Path(args.lora) if args.lora else None))
        return targets

    if args.model:
        mpath = Path(args.model)
        name = args.name or mpath.stem
        targets.append((name, mpath, Path(args.lora) if args.lora else None))

    for spec in args.models or []:
        if "=" not in spec:
            raise ValueError(f"--models entries must be NAME=PATH (optionally NAME=PATH::LORA), got: {spec}")
        label, rest = spec.split("=", 1)
        if "::" in rest:
            m_str, l_str = rest.split("::", 1)
            targets.append((label.strip(), Path(m_str.strip()), Path(l_str.strip())))
        else:
            targets.append((label.strip(), Path(rest.strip()), None))

    if not targets:
        raise ValueError("Specify --model <path> (with --name), --models label=path ..., or --server-url <url>.")
    return targets


def _atomic_merge_combined_summary(combined_path: Path, label: str, rec: Dict[str, Any]) -> None:
    """Process-safe read-modify-write update of p0_full_eval_summary.json across parallel eval waves."""
    lock_path = combined_path.with_suffix(".json.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lf:
        if os.name != "nt":
            import fcntl

            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            cur = json.loads(combined_path.read_text(encoding="utf-8")) if combined_path.exists() else {}
            cur[label] = rec
            tmp = combined_path.with_suffix(f".json.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
            tmp.replace(combined_path)
        finally:
            if os.name != "nt":
                import fcntl

                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Canonical P0 Full-Eval runner for Qwen3.8-27B GGUF models.")
    ap.add_argument("--model", type=str, default="", help="Path to single GGUF model to evaluate.")
    ap.add_argument("--name", type=str, default="", help="Label for single --model.")
    ap.add_argument("--lora", type=str, default="", help="Optional F16 GGUF LoRA path for --model.")
    ap.add_argument("--models", nargs="*", default=[], help="Optional multiple LABEL=PATH[::LORA] specs.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--benchmarks", type=str, default="gpqa,humaneval,ifbench", help="Comma-separated: gpqa,humaneval,ifbench,ifbench_think,ifbench_nothink")
    ap.add_argument("--server-bin", type=Path, default=DEFAULT_SERVER_BIN)
    ap.add_argument("--server-url", type=str, default="", help="Use an already-running OpenAI-compatible server URL instead of launching llama-server.")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--np", type=int, default=16, help="llama-server parallel slots and HTTP worker threads (verified safe default: 16).")
    ap.add_argument("--kvu", action="store_true", help="Enable unified/dynamic KV pool (-c 163840 -kvu, ~23.9 GiB) instead of fixed per-slot (-c 294912, ~28.1 GiB).")
    ap.add_argument("--ctx", type=int, default=0, help="Explicit total -c context override (default: 163840 with --kvu, else 294912).")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--ubatch-size", type=int, default=512)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--cache-type-k", type=str, default="q8_0")
    ap.add_argument("--cache-type-v", type=str, default="q8_0")
    ap.add_argument("--backend-sampling", action="store_true", help="Pass -bs (--backend-sampling) to run top_k/top_p/temp sampling on GPU.")
    ap.add_argument("--reasoning-format", type=str, default="none", help="Pass --reasoning-format FORMAT to llama-server (default: none; e.g. deepseek for pre-filled <think> templates).")
    ap.add_argument("--extra-server-args", nargs="*", default=[])
    ap.add_argument("--ifbench-repo", type=Path, default=DEFAULT_IFBENCH_REPO)
    ap.add_argument("--gpqa-max-tokens", type=int, default=16384)
    ap.add_argument("--gpqa-temp", type=float, default=0.6)
    ap.add_argument("--he-max-tokens", type=int, default=4096)
    ap.add_argument("--he-temp", type=float, default=0.6)
    ap.add_argument("--ifb-think-max-tokens", type=int, default=16384)
    ap.add_argument("--ifb-think-temp", type=float, default=0.6)
    ap.add_argument("--ifb-nothink-max-tokens", type=int, default=2048)
    ap.add_argument("--ifb-nothink-temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--request-timeout", type=float, default=3600.0, help="Per-request HTTP read timeout in seconds (default: 3600s).")
    ap.add_argument("--limit", type=int, default=0, help="0 = FULL canonical set (default). Set >0 only for quick smoke checks.")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True, help="Resume skipping completed prompt IDs in JSONL (default: True).")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing JSONLs and re-run from scratch.")
    args = ap.parse_args(argv)

    benches = _expand_benchmarks(args.benchmarks)
    targets = _parse_targets(args)
    ctx_size = args.ctx if args.ctx > 0 else (163840 if args.kvu else 294912)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.server_url and not args.server_bin.exists():
        raise FileNotFoundError(f"llama-server binary not found: {args.server_bin}")
    for label, mpath, lpath in targets:
        if mpath is not None and not mpath.exists():
            raise FileNotFoundError(f"Model file not found for {label}: {mpath}")
        if lpath is not None and not lpath.exists():
            raise FileNotFoundError(f"LoRA file not found for {label}: {lpath}")

    # Load full canonical datasets ONCE (deterministic order, zero RNG subsampling)
    gpqa_rows = _load_canonical_gpqa(args.limit) if "gpqa" in benches else []
    he_rows = _load_canonical_humaneval(args.limit) if "humaneval" in benches else []
    ifeval_lib = None
    ifb_rows: List[dict] = []
    if "ifbench_think" in benches or "ifbench_nothink" in benches:
        ifeval_lib = _setup_ifbench(args.ifbench_repo)
        ifb_rows = _load_canonical_ifbench(args.ifbench_repo, args.limit)

    print(
        f"=== Canonical P0 Full Eval | models={[t[0] for t in targets]} | benches={benches} "
        f"| GPQA={len(gpqa_rows)} HE+={len(he_rows)} IFB={len(ifb_rows)} | -np {args.np} -c {ctx_size} kvu={args.kvu} ===",
        flush=True,
    )

    combined_path = args.out_dir / "p0_full_eval_summary.json"
    combined: Dict[str, Any] = json.loads(combined_path.read_text(encoding="utf-8")) if combined_path.exists() else {}

    for label, mpath, lpath in targets:
        t_model = time.perf_counter()
        slug = _safe_slug(label)
        model_summary_path = args.out_dir / f"{slug}_summary.json"
        rec: Dict[str, Any] = json.loads(model_summary_path.read_text(encoding="utf-8")) if (args.resume and model_summary_path.exists()) else {}
        rec.update(
            {
                "name": label,
                "model": str(mpath) if mpath else args.server_url,
                "lora": str(lpath) if lpath else None,
                "size_gib": round(mpath.stat().st_size / (1024 ** 3), 3) if (mpath and mpath.exists()) else None,
                "server_cfg": {
                    "np": args.np,
                    "ctx": ctx_size,
                    "kvu": args.kvu,
                    "batch": args.batch_size,
                    "ubatch": args.ubatch_size,
                    "cache_k": args.cache_type_k,
                    "cache_v": args.cache_type_v,
                    "backend_sampling": args.backend_sampling,
                },
            }
        )
        rec.setdefault("benchmarks", {})

        print(f"\n{'=' * 76}\nEVALUATING: {label} ({mpath or args.server_url})\n{'=' * 76}", flush=True)

        def _run_all(base_url: str) -> None:
            for b in benches:
                t_b = time.perf_counter()
                jpath = args.out_dir / f"{slug}_{b}.jsonl"
                if b == "gpqa":
                    res = eval_gpqa(base_url, gpqa_rows, jpath, args)
                elif b == "humaneval":
                    res = eval_humaneval(base_url, he_rows, jpath, args)
                elif b == "ifbench_think":
                    res = eval_ifbench(base_url, ifb_rows, ifeval_lib, jpath, args, enable_thinking=True)
                elif b == "ifbench_nothink":
                    res = eval_ifbench(base_url, ifb_rows, ifeval_lib, jpath, args, enable_thinking=False)
                else:
                    continue
                res["elapsed_min"] = round((time.perf_counter() - t_b) / 60.0, 2)
                rec["benchmarks"][b] = res
                rec["elapsed_min"] = round((time.perf_counter() - t_model) / 60.0, 2)
                tmp_ms = model_summary_path.with_suffix(f".json.tmp.{os.getpid()}")
                tmp_ms.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                tmp_ms.replace(model_summary_path)
                _atomic_merge_combined_summary(combined_path, label, rec)
                print(f"  ==> [{label} / {b}] {json.dumps(res)}", flush=True)

        if args.server_url:
            _run_all(args.server_url.rstrip("/"))
        else:
            assert mpath is not None
            srv_log = args.out_dir / f"{slug}_server.log"
            with LlamaServerHandle(
                server_bin=args.server_bin,
                model_path=mpath,
                port=args.port,
                log_path=srv_log,
                np_slots=args.np,
                ctx_size=ctx_size,
                use_kvu=args.kvu,
                batch_size=args.batch_size,
                ubatch_size=args.ubatch_size,
                ngl=args.ngl,
                cache_type_k=args.cache_type_k,
                cache_type_v=args.cache_type_v,
                backend_sampling=args.backend_sampling,
                reasoning_format=args.reasoning_format,
                lora_path=lpath,
                extra_args=args.extra_server_args,
            ) as srv:
                _run_all(srv.base_url)

    print(f"\n=== P0 FULL EVAL COMPLETE -> {combined_path} ===", flush=True)


if __name__ == "__main__":
    main()
