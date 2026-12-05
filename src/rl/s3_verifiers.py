"""
Session S3 Verifiable RL Reward Suite & Prompt Pool for Qwen3.8-27B GDN-SAPO.

Implements the exact public API consumed by `qwen27b_upgrade/run_s3_gdn_sapo.py`:
  1. `build_s3_prompt_pool(n_if=400, n_math=600, n_code=400, seed=42, exclude_ifbench_test=True)`
  2. `apply_dre_think_edit(raw_text, domain, passed, min_saved_chars=200)`
  3. `score_rollout(item, raw_text, completion_tokens, l_max=2048, l_cache=512, overlong_lambda=0.5)`
  4. `score_group_parallel(items_and_rollouts, l_max=2048, l_cache=512, overlong_lambda=0.5, max_workers=16)`

Key design guarantees:
  - IF domain is STRICTLY DISJOINT from held-out `allenai/IFBench_test` (verified via normalized
    exact match, 80-char prefix match, and token-Jaccard >= 0.70 filtering), with 50%
    `enable_thinking=False` and 50% `enable_thinking=True` to cure No-Think IFBench regression.
  - Pure-Python deterministic checkers (`check_if_constraints`) covering 24 standard IFEval
    constraints + 20 programmatic multi-constraint families (JSON/YAML/CSV schemas, word/sentence/
    paragraph counts, bullets/numbered lists, section headers, keywords/forbidden words, casing,
    punctuation, start/end phrases, titles, postscripts, quotation wrapping), plus optional IFBench
    `evaluation_lib` delegation.
  - MATH domain uses train-only GSM8K + MATH-lighteval (never held-out MATH-500 test!) with
    nested-brace `\\boxed{...}` extraction, exact rational/float comparison, optional SymPy
    symbolic equivalence, and deterministic offline synthetic fallback.
  - CODE domain uses train/validation-only MBPP (never MBPP test or HumanEval+!) with AST
    function-signature extraction (`def <name>(...)` + example assertion), AST safety filtering,
    and strict 5s-timeout isolated subprocess execution on NVMe/system temp.
  - Implements DAPO Soft Overlong Reward Shaping (`arXiv:2503.14476`) and lightweight Dynamic
    Rollout Editing (`DRE`, `arXiv:2606.17890`) supporting both `<think>...</think>` and
    prompt-prefixed `...</think>` Qwen3/3.5/3.8 chat-template completions.
"""

from __future__ import annotations

import ast
import builtins
import concurrent.futures
import csv
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import yaml as _yaml  # type: ignore
except Exception:
    _yaml = None

try:
    import sympy as _sympy  # type: ignore
    from sympy.parsing.sympy_parser import (  # type: ignore
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
except Exception:
    _sympy = None

try:
    import langdetect as _langdetect  # type: ignore
except Exception:
    _langdetect = None


_PY_BUILTINS: Set[str] = set(dir(builtins)) | {
    "assert",
    "math",
    "re",
    "sys",
    "collections",
    "itertools",
    "functools",
    "heapq",
    "bisect",
    "string",
    "operator",
    "decimal",
    "fractions",
    "datetime",
    "statistics",
}

_DEFAULT_IFBENCH_PATHS: Tuple[Path, ...] = (
    Path(os.environ.get("IFBENCH_DIR", "./IFBench")) / "data" / "IFBench_test.jsonl",
    Path(os.environ.get("IFBENCH_DIR", "./IFBench")) / "ifbench" / "data" / "IFBench_test.jsonl",
)

_IFBENCH_CACHE: Optional[Tuple[Set[str], Set[str], List[Set[str]]]] = None
_IFBENCH_EVAL_LOCK = threading.Lock()

_DISALLOWED_CODE_MODULES: Set[str] = {
    "os",
    "posix",
    "nt",
    "_io",
    "importlib",
    "builtins",
    "runpy",
    "pty",
    "mmap",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "requests",
    "http",
    "ftplib",
    "smtplib",
    "ctypes",
    "multiprocessing",
    "pathlib",
    "signal",
    "webbrowser",
    "tempfile",
    "glob",
}

_DISALLOWED_CODE_ATTRS: Set[str] = {
    "open",
    "system",
    "popen",
    "unlink",
    "rmdir",
    "removedirs",
    "chmod",
    "chown",
    "fork",
    "kill",
    "execv",
    "execve",
    "spawnv",
}

# =============================================================================
# 1. Thinking Tag Parsing & DRE (Dynamic Rollout Editing, arXiv:2606.17890)
# =============================================================================


def split_thinking(raw_text: str) -> Tuple[str, str, str, bool]:
    """Split raw completion into `(prefix, think_body, after_think, unclosed_think)`.

    Handles all Qwen3 / Qwen3.5 / Qwen3.8 completion styles:
      1. Full `<think>...</think>` block(s) in completion.
      2. Prompt-injected `<think>` where completion begins directly with thought text and closes
         with `</think>` (no opening `<think>` tag in completion).
      3. Truncated unclosed `<think>` (returns `unclosed_think=True` and empty `after_think`).
      4. Plain no-think completion (`think_body=""`, `after_think=raw_text.strip()`).
    """
    if not raw_text:
        return "", "", "", False

    # Case 1: Explicit <think>...</think>
    m_full = re.search(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL)
    if m_full:
        prefix = raw_text[: m_full.start()]
        think_body = m_full.group(1)
        after = raw_text[m_full.end() :]
        # Strip any secondary/stray think blocks in after_think
        after_clean = re.sub(r"<think>.*?</think>", "", after, flags=re.DOTALL)
        if "<think>" in after_clean:
            # Unclosed second think block -> keep only text before it
            return prefix, think_body, after_clean.split("<think>", 1)[0].strip(), True
        return prefix, think_body, after_clean.strip(), False

    # Case 2: Unclosed explicit <think> (hit max_tokens mid-thought)
    if "<think>" in raw_text:
        before, rest = raw_text.split("<think>", 1)
        return before, rest, "", True

    # Case 3: Prompt-injected `<think>` -> completion contains closing `</think>` only
    if "</think>" in raw_text:
        think_body, after = raw_text.split("</think>", 1)
        return "", think_body, after.strip(), False

    # Case 4: Standard no-think text
    return "", "", raw_text.strip(), False


def strip_thinking(raw_text: str) -> str:
    """Return final user-visible answer text with `<think>...</think>` cleanly stripped."""
    _, _, after, unclosed = split_thinking(raw_text)
    if unclosed and not after:
        return ""
    return after


_DRE_VERIFY_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, flags=re.IGNORECASE)
    for pat in (
        r"(?:^|\n\s*|\.\s+)(?:wait\b|hold on\b)",
        r"(?:^|\n\s*|\.\s+)(?:let me|let's|lets)\s+(?:double[- ]?check|re[- ]?check|verify|check again|make sure|confirm)",
        r"(?:^|\n\s*|\.\s+)actually,?\s+(?:let me|let's|lets)\s+(?:re[- ]?check|double[- ]?check|check|verify)",
        r"(?:^|\n\s*|\.\s+)(?:just to be sure|to double[- ]?check|to verify|to be completely sure|let me review)",
    )
)


def _extract_dre_anchors(after_think: str, domain: str) -> List[str]:
    """Extract solution anchor strings from the verified final answer for DRE prefix detection."""
    anchors: List[str] = []
    dom = (domain or "").lower()
    if dom == "math":
        boxed = extract_boxed(after_think)
        if boxed:
            anchors.append(boxed.strip())
            norm = _normalize_math_str(boxed)
            if norm and norm not in anchors:
                anchors.append(norm)
        ans = extract_math_answer(after_think)
        if ans and ans not in anchors:
            anchors.append(ans)
            norm2 = _normalize_math_str(ans)
            if norm2 and norm2 not in anchors:
                anchors.append(norm2)
    elif dom == "code":
        code = extract_python_code(after_think)
        m_def = re.search(r"def\s+([a-zA-Z_]\w*)\s*\(", code)
        if m_def:
            anchors.append(f"def {m_def.group(1)}")
            anchors.append(m_def.group(1))
        ret_lines = [ln.strip() for ln in code.splitlines() if ln.strip().startswith("return ")]
        if ret_lines:
            anchors.append(ret_lines[-1])
    else:
        # IF domain: look for distinctive literal anchors (JSON keys, end phrase, or first substantive line)
        cleaned = after_think.strip()
        lines = [ln.strip() for ln in cleaned.splitlines() if len(ln.strip()) >= 12]
        if lines:
            anchors.append(lines[0][:40])
            if len(lines) > 1:
                anchors.append(lines[-1][-40:])
        # Also detect JSON keys if final answer is JSON
        try:
            obj = json.loads(_strip_code_fences(cleaned))
            if isinstance(obj, dict):
                for k in list(obj.keys())[:3]:
                    anchors.append(f'"{k}"')
        except Exception:
            pass

    # Filter out overly short single-char anchors unless math numeric answer
    filtered: List[str] = []
    for a in anchors:
        a = a.strip()
        if not a:
            continue
        if dom != "math" and len(a) < 4:
            continue
        if a not in filtered:
            filtered.append(a)
    return filtered


def _find_solution_reaching_pos(think_body: str, after_think: str, domain: str) -> int:
    """Find earliest char index in `think_body` where the verified solution first appears."""
    anchors = _extract_dre_anchors(after_think, domain)
    think_lower = think_body.lower()
    best_end: Optional[int] = None

    for anc in anchors:
        # For short numeric math answers, avoid partial matches inside 3.42 / 42.5 / x42,
        # while ALLOWING sentence-ending punctuation like "get 42." or "is 42,".
        if domain == "math" and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", anc):
            num_pat = rf"(?<!\d\.)(?<!\w){re.escape(anc)}(?!\.\d)(?!\w)"
            # Prefer occurrences near conclusion markers first, else earliest standalone token
            m_conc = re.search(
                rf"(?:=|\b(?:is|equals|answer|result|therefore|so|thus|get|gives|total|obtain|yields)\b)[^\n]{{0,24}}{num_pat}",
                think_body,
                flags=re.IGNORECASE,
            )
            if m_conc:
                pos_end = m_conc.end()
                if best_end is None or pos_end < best_end:
                    best_end = pos_end
                continue
            m_tok = re.search(num_pat, think_body)
            if m_tok:
                pos_end = m_tok.end()
                if best_end is None or pos_end < best_end:
                    best_end = pos_end
        else:
            idx = think_lower.find(anc.lower())
            if idx != -1:
                pos_end = idx + len(anc)
                if best_end is None or pos_end < best_end:
                    best_end = pos_end

    if best_end is not None:
        # Advance to end of the current sentence/line so we don't slice mid-derivation
        m_eol = re.search(r"(?:\n|\.(?:\s|$))", think_body[best_end:])
        if m_eol:
            return min(len(think_body), best_end + m_eol.end())
        return best_end

    # Fallback for IF/code where final answer may be drafted implicitly: look for explicit draft markers
    if domain == "if":
        m_draft = re.search(
            r"(?:draft|response|final version|here is the response|so the answer)\s*:",
            think_body,
            flags=re.IGNORECASE,
        )
        if m_draft:
            return m_draft.end()

    return -1


def apply_dre_think_edit(
    raw_text: str,
    domain: str,
    passed: bool,
    min_saved_chars: int = 200,
) -> Tuple[Optional[str], int]:
    """Dynamic Rollout Editing (`arXiv:2606.17890`) for passed `<think>` trajectories.

    When `passed=True` and `<think>...</think>` contains repeated self-verification loops
    (`"Wait"`, `"Let me double check"`, `"Let's verify"`, `"Actually, let me re-check"`, ...)
    *after* the verified solution first emerges in `<think>`, trims the redundant trailing
    verification loop while keeping the exact final answer after `</think>` untouched.

    Returns:
        `(edited_text, approx_saved_tokens)` or `(None, 0)` if no clean redundancy >= `min_saved_chars`.
    """
    if not passed or not raw_text:
        return None, 0

    prefix, think_body, after_think, unclosed = split_thinking(raw_text)
    if unclosed or not think_body or not after_think:
        return None, 0

    sol_pos = _find_solution_reaching_pos(think_body, after_think, domain)
    if sol_pos < 0 or sol_pos >= len(think_body):
        return None, 0

    # Find earliest self-verification / loop trigger occurring at or after sol_pos
    search_tail = think_body[sol_pos:]
    earliest_rel: Optional[int] = None
    for pat in _DRE_VERIFY_PATTERNS:
        m = pat.search(search_tail)
        if m is not None:
            # Start cut cleanly after any leading delimiter ('. ' or '\n') matched by group
            rel = m.start()
            matched_seg = m.group(0)
            if matched_seg.startswith("."):
                rel += 1
            elif matched_seg.startswith("\n"):
                rel += 1
            if earliest_rel is None or rel < earliest_rel:
                earliest_rel = rel

    if earliest_rel is None:
        return None, 0

    cut_pos = sol_pos + earliest_rel
    edited_think = think_body[:cut_pos].rstrip()
    if len(edited_think) < 24:
        return None, 0

    saved_chars = len(think_body) - len(edited_think)
    if saved_chars < int(min_saved_chars):
        return None, 0

    # Reconstruct preserving exact original tag convention and exact post-</think> suffix
    has_open_tag = "<think>" in raw_text and re.search(r"<think>.*?</think>", raw_text, flags=re.DOTALL) is not None
    if has_open_tag:
        m_full = re.search(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL)
        assert m_full is not None
        exact_after = raw_text[m_full.end() :]
        leading_nl = "\n" if think_body.startswith("\n") else ""
        trailing_nl = "\n" if think_body.endswith("\n") else ""
        edited_text = f"{prefix}<think>{leading_nl}{edited_think.lstrip()}{trailing_nl}</think>{exact_after}"
    else:
        # Prompt-injected `<think>` convention: completion started inside think and ended with `</think>`
        _, exact_after = raw_text.split("</think>", 1)
        trailing_nl = "\n" if think_body.endswith("\n") else ""
        edited_text = f"{edited_think}{trailing_nl}</think>{exact_after}"

    approx_saved_tokens = max(1, saved_chars // 4)
    return edited_text, approx_saved_tokens


# =============================================================================
# 2. IFBench Disjointness Filter & Pure-Python Deterministic IF Verifiers
# =============================================================================


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _token_set(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def load_ifbench_test_blocklist(
    local_paths: Sequence[Path] = _DEFAULT_IFBENCH_PATHS,
    allow_hf: bool = True,
) -> Tuple[Set[str], Set[str], List[Set[str]]]:
    """Load normalized held-out `allenai/IFBench_test` prompts for strict disjointness filtering."""
    global _IFBENCH_CACHE
    if _IFBENCH_CACHE is not None:
        return _IFBENCH_CACHE

    prompts: List[str] = []
    for p in local_paths:
        if p.exists():
            try:
                for ln in p.read_text(encoding="utf-8").splitlines():
                    ln = ln.strip()
                    if ln:
                        row = json.loads(ln)
                        if row.get("prompt"):
                            prompts.append(str(row["prompt"]))
                if prompts:
                    break
            except Exception:
                prompts = []

    if not prompts and allow_hf:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("allenai/IFBench_test", split="train", token=os.environ.get("HF_TOKEN"))
            prompts = [str(r["prompt"]) for r in ds if r.get("prompt")]
        except Exception:
            prompts = []

    exact_set: Set[str] = set()
    prefix_set: Set[str] = set()
    tok_sets: List[Set[str]] = []
    for pr in prompts:
        np_str = _norm_prompt(pr)
        if not np_str:
            continue
        exact_set.add(np_str)
        if len(np_str) >= 48:
            prefix_set.add(np_str[:80])
        ts = _token_set(np_str)
        if len(ts) >= 6:
            tok_sets.append(ts)

    _IFBENCH_CACHE = (exact_set, prefix_set, tok_sets)
    return _IFBENCH_CACHE


def is_prompt_overlapping_ifbench(
    prompt: str,
    blocklist: Tuple[Set[str], Set[str], List[Set[str]]],
    jaccard_thresh: float = 0.70,
) -> bool:
    """Return True if `prompt` matches or closely overlaps any `allenai/IFBench_test` prompt."""
    exact_set, prefix_set, tok_sets = blocklist
    if not exact_set:
        return False
    np_str = _norm_prompt(prompt)
    if np_str in exact_set:
        return True
    if len(np_str) >= 48 and np_str[:80] in prefix_set:
        return True
    ts = _token_set(np_str)
    if len(ts) < 6:
        return False
    len_ts = len(ts)
    for b_ts in tok_sets:
        # Fast length-ratio bound before computing intersection
        len_b = len(b_ts)
        if min(len_ts, len_b) / max(len_ts, len_b) < jaccard_thresh:
            continue
        inter = len(ts & b_ts)
        union = len_ts + len_b - inter
        if union > 0 and (inter / union) >= jaccard_thresh:
            return True
    return False


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)\n?```$", s, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return s


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:['’-]\w+)*\b", text))


def _split_sentences(text: str) -> List[str]:
    """Deterministic zero-dep sentence splitter (handles common abbreviations & decimals)."""
    s = text.strip()
    if not s:
        return []
    # Protect common abbreviations and decimals
    protected = re.sub(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|P\.S|P\.P\.S)\.", lambda m: m.group(0).replace(".", "<DOT>"), s)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", protected)
    out = [p.replace("<DOT>", ".").strip() for p in parts if p.strip() and re.search(r"[A-Za-z0-9]", p)]
    return out


def _split_paragraphs(text: str, divider: Optional[str] = None) -> List[str]:
    if divider:
        parts = [p.strip() for p in text.split(divider)]
        return [p for p in parts if p]
    parts = [p.strip() for p in re.split(r"\n\s*\n+", text.strip())]
    return [p for p in parts if p]


def _check_relation(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel in ("at least", ">=", "ge"):
        return actual >= target
    if rel in ("less than", "<", "lt"):
        return actual < target
    if rel in ("at most", "<=", "le"):
        return actual <= target
    if rel in ("more than", ">", "gt"):
        return actual > target
    if rel in ("equal", "exact", "==", "eq"):
        return actual == target
    return actual >= target


def _parse_simple_yaml(raw: str) -> Optional[Dict[str, Any]]:
    """Parse YAML mapping via PyYAML if available, else clean pure-Python fallback."""
    cleaned = _strip_code_fences(raw)
    if not cleaned:
        return None
    if _yaml is not None:
        try:
            obj = _yaml.safe_load(cleaned)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    # Pure-Python fallback for simple top-level key: value YAML mappings
    out: Dict[str, Any] = {}
    cur_key: Optional[str] = None
    for ln in cleaned.splitlines():
        if not ln.strip() or ln.strip().startswith("#"):
            continue
        if re.match(r"^\s+-\s+", ln) and cur_key is not None:
            if not isinstance(out[cur_key], list):
                out[cur_key] = []
            out[cur_key].append(ln.strip()[2:].strip())
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*:\s*(.*)$", ln)
        if not m:
            if ln.startswith((" ", "\t")) and cur_key is not None:
                continue
            return None
        cur_key = m.group(1)
        val = m.group(2).strip()
        out[cur_key] = val
    return out if out else None


def _check_single_if_constraint(text: str, constraint: Dict[str, Any]) -> Tuple[bool, str]:
    """Evaluate a single deterministic IF constraint (IFEval or programmatic S3 constraint)."""
    cid = str(constraint.get("id") or "")
    kw = constraint.get("kwargs") or {}
    s = text.strip()
    if not s:
        return False, f"{cid}:empty"

    # ---- Programmatic S3 constraints ----
    if cid == "prog:word_count_range":
        n = _count_words(s)
        lo = int(kw.get("min_words", 0))
        hi = int(kw.get("max_words", 10**9))
        ok = lo <= n <= hi
        return ok, f"{cid}(words={n},range=[{lo},{hi}])"

    if cid == "prog:sentence_count_range":
        n = len(_split_sentences(s))
        lo = int(kw.get("min_sentences", 0))
        hi = int(kw.get("max_sentences", 10**9))
        ok = lo <= n <= hi
        return ok, f"{cid}(sents={n},range=[{lo},{hi}])"

    if cid == "prog:paragraph_count_exact":
        div = kw.get("divider")
        n = len(_split_paragraphs(s, divider=div))
        tgt = int(kw["num_paragraphs"])
        return n == tgt, f"{cid}(paras={n},tgt={tgt})"

    if cid == "prog:json_schema":
        strict_no_fence = bool(kw.get("strict_no_fence", False))
        candidate = s if strict_no_fence else _strip_code_fences(s)
        try:
            obj = json.loads(candidate)
        except Exception:
            return False, f"{cid}:invalid_json"
        if not isinstance(obj, dict):
            return False, f"{cid}:not_object"
        req_keys = [str(k) for k in (kw.get("required_keys") or [])]
        missing = [k for k in req_keys if k not in obj]
        if missing:
            return False, f"{cid}:missing_keys={missing}"
        if kw.get("exact_keys"):
            extra = [k for k in obj.keys() if k not in req_keys]
            if extra:
                return False, f"{cid}:extra_keys={extra}"
        key_types = kw.get("key_types") or {}
        type_map = {"str": str, "int": int, "float": (int, float), "list": list, "bool": bool, "dict": dict}
        for k, tname in key_types.items():
            if k in obj and tname in type_map:
                v = obj[k]
                if tname == "int" and isinstance(v, bool):
                    return False, f"{cid}:bad_type({k})"
                if not isinstance(v, type_map[tname]):
                    return False, f"{cid}:bad_type({k})"
        return True, f"{cid}:ok"

    if cid == "prog:yaml_schema":
        obj = _parse_simple_yaml(s)
        if not isinstance(obj, dict):
            return False, f"{cid}:invalid_yaml"
        req_keys = [str(k) for k in (kw.get("required_keys") or [])]
        missing = [k for k in req_keys if k not in obj]
        if missing:
            return False, f"{cid}:missing_keys={missing}"
        return True, f"{cid}:ok"

    if cid == "prog:csv_schema":
        candidate = _strip_code_fences(s)
        try:
            rows = [r for r in csv.reader(io.StringIO(candidate)) if any(cell.strip() for cell in r)]
        except Exception:
            return False, f"{cid}:invalid_csv"
        headers = [h.strip() for h in (kw.get("headers") or [])]
        if not rows:
            return False, f"{cid}:empty_csv"
        got_hdr = [c.strip() for c in rows[0]]
        if [h.lower() for h in got_hdr] != [h.lower() for h in headers]:
            return False, f"{cid}:bad_header={got_hdr}"
        data_rows = rows[1:]
        tgt_rows = int(kw.get("num_rows", 1))
        if len(data_rows) != tgt_rows:
            return False, f"{cid}:rows={len(data_rows)},tgt={tgt_rows}"
        if any(len(r) != len(headers) for r in data_rows):
            return False, f"{cid}:ragged_columns"
        return True, f"{cid}:ok"

    if cid == "prog:required_keywords":
        low = s.lower()
        kws = [str(k) for k in (kw.get("keywords") or [])]
        missing = [k for k in kws if not re.search(rf"(?<!\w){re.escape(k.lower())}(?!\w)", low)]
        return len(missing) == 0, f"{cid}:missing={missing}"

    if cid == "prog:forbidden_words":
        low = s.lower()
        fw = [str(w) for w in (kw.get("forbidden_words") or [])]
        found = [w for w in fw if re.search(rf"\b{re.escape(w.lower())}\b", low)]
        return len(found) == 0, f"{cid}:found={found}"

    if cid == "prog:bullet_count_exact":
        bullets = re.findall(r"^\s*(?:[-*•])\s+\S+", s, flags=re.MULTILINE)
        tgt = int(kw["num_bullets"])
        return len(bullets) == tgt, f"{cid}(bullets={len(bullets)},tgt={tgt})"

    if cid == "prog:numbered_list_exact":
        items = re.findall(r"^\s*\d+[.)]\s+\S+", s, flags=re.MULTILINE)
        tgt = int(kw["num_items"])
        return len(items) == tgt, f"{cid}(items={len(items)},tgt={tgt})"

    if cid == "prog:section_headers":
        req_headers = [str(h) for h in (kw.get("headers") or [])]
        found_headers = [m.strip().lower() for m in re.findall(r"^\s*##+\s+(.+?)\s*$", s, flags=re.MULTILINE)]
        missing = [h for h in req_headers if h.strip().lower() not in found_headers]
        ok = len(missing) == 0 and len(found_headers) == len(req_headers)
        return ok, f"{cid}(found={len(found_headers)},missing={missing})"

    if cid == "prog:all_uppercase":
        has_alpha = any(ch.isalpha() for ch in s)
        return has_alpha and s == s.upper(), f"{cid}"

    if cid == "prog:all_lowercase":
        has_alpha = any(ch.isalpha() for ch in s)
        return has_alpha and s == s.lower(), f"{cid}"

    if cid == "prog:no_commas":
        return "," not in s, f"{cid}"

    if cid == "prog:no_exclamation":
        return "!" not in s, f"{cid}"

    if cid == "prog:start_phrase":
        phrase = str(kw["phrase"]).strip()
        return s.lower().startswith(phrase.lower()), f"{cid}"

    if cid == "prog:end_phrase":
        phrase = str(kw["phrase"]).strip()
        norm_s = s.rstrip().rstrip('"').rstrip("'").strip().lower()
        norm_p = phrase.strip().lower()
        return norm_s.endswith(norm_p), f"{cid}"

    if cid == "prog:title_wrapped":
        return bool(re.search(r"<<[^<>\n]{2,}>>", s)), f"{cid}"

    if cid == "prog:postscript":
        marker = str(kw.get("marker") or "P.S.")
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(rf"(?:^|\n)\s*{pat}\s*\S+", s, flags=re.IGNORECASE)), f"{cid}"

    if cid == "prog:quote_wrapped":
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"', f"{cid}"

    if cid == "prog:word_frequency":
        word = str(kw["word"]).lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", s.lower()))
        rel = str(kw.get("relation") or "at least")
        tgt = int(kw["frequency"])
        return _check_relation(cnt, tgt, rel), f"{cid}(cnt={cnt},{rel} {tgt})"

    # ---- Standard google/IFEval 25 instruction IDs ----
    if cid == "punctuation:no_comma":
        return "," not in s, cid

    if cid == "keywords:existence":
        low = s.lower()
        kws = [str(k) for k in (kw.get("keywords") or [])]
        ok = all(re.search(rf"(?<!\w){re.escape(k.lower())}(?!\w)", low) for k in kws)
        return ok, cid

    if cid == "keywords:forbidden_words":
        low = s.lower()
        fw = [str(w) for w in (kw.get("forbidden_words") or [])]
        ok = all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in fw)
        return ok, cid

    if cid == "keywords:frequency":
        word = str(kw.get("keyword") or "").lower()
        freq = int(kw.get("frequency") or 1)
        rel = str(kw.get("relation") or "at least")
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", s.lower()))
        return _check_relation(cnt, freq, rel), f"{cid}({cnt},{rel},{freq})"

    if cid == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        freq = int(kw.get("let_frequency") or 1)
        rel = str(kw.get("let_relation") or "at least")
        cnt = s.lower().count(letter) if letter else 0
        return _check_relation(cnt, freq, rel), f"{cid}({cnt},{rel},{freq})"

    if cid == "length_constraints:number_words":
        n = _count_words(s)
        tgt = int(kw.get("num_words") or 0)
        rel = str(kw.get("relation") or "at least")
        return _check_relation(n, tgt, rel), f"{cid}({n},{rel},{tgt})"

    if cid == "length_constraints:number_sentences":
        n = len(_split_sentences(s))
        tgt = int(kw.get("num_sentences") or 0)
        rel = str(kw.get("relation") or "at least")
        return _check_relation(n, tgt, rel), f"{cid}({n},{rel},{tgt})"

    if cid == "length_constraints:number_paragraphs":
        tgt = int(kw.get("num_paragraphs") or 1)
        # IFEval paragraph constraints use `***` divider
        if "***" in s:
            paras = [p.strip() for p in s.split("***") if p.strip()]
        else:
            paras = _split_paragraphs(s)
        return len(paras) == tgt, f"{cid}({len(paras)},tgt={tgt})"

    if cid == "length_constraints:nth_paragraph_first_word":
        tgt_p = int(kw.get("num_paragraphs") or 1)
        nth = int(kw.get("nth_paragraph") or 1)
        first_w = str(kw.get("first_word") or "").strip().lower()
        paras = _split_paragraphs(s)
        if len(paras) != tgt_p or not (1 <= nth <= len(paras)):
            return False, f"{cid}(paras={len(paras)},tgt={tgt_p})"
        words = re.findall(r"[A-Za-z0-9']+", paras[nth - 1])
        ok = bool(words) and words[0].lower() == first_w
        return ok, cid

    if cid == "detectable_format:number_bullet_lists":
        tgt = int(kw.get("num_bullets") or 1)
        bullets = re.findall(r"^\s*(?:\*|-)\s+\S+", s, flags=re.MULTILINE)
        return len(bullets) == tgt, f"{cid}({len(bullets)},tgt={tgt})"

    if cid == "detectable_format:number_highlighted_sections":
        tgt = int(kw.get("num_highlights") or 1)
        # IFEval highlights: *section* or **section**
        hl = re.findall(r"\*+[^*\n]+\*+", s)
        return len(hl) >= tgt, f"{cid}({len(hl)}>={tgt})"

    if cid == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        tgt = int(kw.get("num_sections") or 1)
        matches = re.findall(rf"\b{re.escape(splitter)}\s+\d+", s, flags=re.IGNORECASE)
        return len(matches) >= tgt, f"{cid}({len(matches)}>={tgt})"

    if cid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", s)), cid

    if cid == "detectable_format:json_format":
        try:
            json.loads(_strip_code_fences(s))
            return True, cid
        except Exception:
            return False, cid

    if cid == "detectable_format:constrained_response":
        allowed = ("my answer is yes.", "my answer is no.", "my answer is maybe.")
        low = s.lower()
        return any(a in low for a in allowed), cid

    if cid == "detectable_content:number_placeholders":
        tgt = int(kw.get("num_placeholders") or 1)
        ph = re.findall(r"\[[^\[\]\n]+\]", s)
        return len(ph) >= tgt, f"{cid}({len(ph)}>={tgt})"

    if cid == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.")
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(rf"(?:^|\n)\s*{pat}\s*\S+", s, flags=re.IGNORECASE)), cid

    if cid == "change_case:english_capital":
        has_alpha = any(ch.isalpha() for ch in s)
        return has_alpha and s == s.upper(), cid

    if cid == "change_case:english_lowercase":
        has_alpha = any(ch.isalpha() for ch in s)
        return has_alpha and s == s.lower(), cid

    if cid == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency") or 1)
        rel = str(kw.get("capital_relation") or "at least")
        words = re.findall(r"\b[A-Z]{2,}\b", s)
        return _check_relation(len(words), freq, rel), f"{cid}({len(words)},{rel},{freq})"

    if cid == "startend:end_checker":
        phrase = str(kw.get("end_phrase") or "").strip().lower()
        norm_s = s.rstrip().rstrip('"').rstrip("'").strip().lower()
        return bool(phrase) and norm_s.endswith(phrase), cid

    if cid == "startend:quotation":
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"', cid

    if cid == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(pr) and s.lower().startswith(pr), cid

    if cid == "combination:two_responses":
        parts = [p.strip() for p in s.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower(), cid

    if cid == "language:response_language":
        target_lang = str(kw.get("language") or "en").lower()
        if _langdetect is not None:
            try:
                return _langdetect.detect(s).lower() == target_lang, cid
            except Exception:
                return False, cid
        # Fallback: cannot verify non-English reliably without langdetect
        return False, f"{cid}:no_langdetect"

    return False, f"unknown_constraint:{cid}"


def check_if_constraints(
    text: str,
    constraints: List[Dict[str, Any]],
    meta: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, float, List[str]]:
    """Pure-Python deterministic IF checker returning `(all_passed, pass_fraction, failed_reasons)`.

    Also supports optional `IFBench` `evaluation_lib` delegation when `meta["checker"] == "ifbench"`
    and `evaluation_lib` is importable.
    """
    if meta and meta.get("checker") == "ifbench":
        try:
            import evaluation_lib as ifeval_lib  # type: ignore

            prompt_key = str(meta.get("prompt") or "")
            raw_kwargs = meta.get("kwargs") or []
            clean_kwargs = [
                {k: v for k, v in (kw or {}).items() if v is not None}
                for kw in raw_kwargs
            ]
            inp = ifeval_lib.InputExample(
                key=meta.get("key", 0),
                instruction_id_list=meta["instruction_id_list"],
                prompt=prompt_key,
                kwargs=clean_kwargs,
            )
            with _IFBENCH_EVAL_LOCK:
                out = ifeval_lib.test_instruction_following_strict(inp, {inp.prompt: text})
            results = list(out.follow_instruction_list)
            passed_cnt = sum(1 for r in results if r)
            frac = passed_cnt / max(1, len(results))
            failed = [
                cid for cid, ok in zip(meta["instruction_id_list"], results) if not ok
            ]
            return all(results) and len(results) > 0, frac, failed
        except Exception:
            pass

    if not constraints:
        return bool(text.strip()), (1.0 if text.strip() else 0.0), ([] if text.strip() else ["empty"])

    passed_cnt = 0
    failed: List[str] = []
    for c in constraints:
        ok, info = _check_single_if_constraint(text, c)
        if ok:
            passed_cnt += 1
        else:
            failed.append(info)
    frac = passed_cnt / len(constraints)
    return (passed_cnt == len(constraints)), frac, failed


# =============================================================================
# 3. Programmatic Multi-Constraint IF Prompt Generator (Zero Leakage)
# =============================================================================

_IF_TOPICS: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    ("distributed consensus protocols", ("quorum", "leader", "latency", "fault"), ("magic", "easy", "always")),
    ("photosynthesis in marine algae", ("chlorophyll", "carbon", "oxygen", "light"), ("animal", "battery", "metal")),
    ("cache coherence in multi-core CPUs", ("cache", "memory", "invalidation", "bus"), ("wireless", "cloud", "simple")),
    ("supply chain resilience", ("inventory", "supplier", "buffer", "disruption"), ("guarantee", "perfect", "cheap")),
    ("orbital mechanics for low-Earth satellites", ("altitude", "drag", "velocity", "orbit"), ("gravity-free", "instant", "magic")),
    ("sourdough fermentation microbiology", ("yeast", "lactic", "flour", "acid"), ("bleach", "instant", "synthetic")),
    ("public-key cryptography fundamentals", ("prime", "signature", "cipher", "key"), ("unbreakable", "secretless", "simple")),
    ("urban heat island mitigation", ("canopy", "albedo", "pavement", "shade"), ("winter", "glacier", "impossible")),
    ("relational database indexing", ("btree", "lookup", "page", "query"), ("magic", "unlimited", "instant")),
    ("acoustic design of concert halls", ("reverberation", "diffuser", "echo", "timbre"), ("silent", "digital", "plastic")),
    ("mRNA vaccine delivery mechanisms", ("lipid", "ribosome", "antigen", "cell"), ("antibiotic", "metal", "permanent")),
    ("wind turbine aerodynamic efficiency", ("blade", "torque", "lift", "rotor"), ("coal", "static", "frictionless")),
    ("memory garbage collection strategies", ("heap", "reference", "pause", "cycle"), ("infinite", "zero", "manual")),
    ("coral reef symbiosis and bleaching", ("polyp", "thermal", "algae", "calcium"), ("freshwater", "desert", "frozen")),
    ("central bank inflation targeting", ("rate", "liquidity", "yield", "demand"), ("guaranteed", "free", "static")),
    ("lidar mapping in autonomous vehicles", ("pulse", "point", "reflection", "range"), ("radar", "guess", "invisible")),
    ("ancient Roman concrete durability", ("volcanic", "lime", "mineral", "seawater"), ("steel", "plastic", "fragile")),
    ("transformer attention scaling tradeoffs", ("context", "kv", "softmax", "throughput"), ("infinite", "trivial", "lossless")),
    ("battery thermal runaway prevention", ("separator", "electrolyte", "vent", "cell"), ("gasoline", "cold", "indestructible")),
    ("honeybee waggle dance navigation", ("nectar", "angle", "hive", "distance"), ("speech", "map", "radio")),
    ("high-speed rail ballast engineering", ("vibration", "track", "sleeper", "drainage"), ("asphalt", "flight", "soft")),
    ("compiler loop vectorization", ("register", "stride", "pipeline", "branch"), ("interpreted", "slow", "random")),
    ("deep-sea hydrothermal vent ecosystems", ("sulfide", "chemosynthesis", "plume", "microbe"), ("sunlight", "forest", "shallow")),
    ("ergonomic mechanical keyboard layouts", ("posture", "wrist", "switch", "travel"), ("touchscreen", "heavy", "noisy")),
    ("municipal wastewater treatment stages", ("aeration", "sludge", "filtration", "biofilm"), ("ocean", "chemical-free", "instant")),
    ("chess endgame opposition theory", ("king", "tempo", "pawn", "zugzwang"), ("queen", "luck", "opening")),
    ("semiconductor EUV lithography", ("wafer", "mirror", "resist", "wavelength"), ("inkjet", "manual", "coarse")),
    ("geothermal district heating networks", ("borehole", "exchanger", "aquifer", "loop"), ("solar", "coal", "portable")),
    ("airline yield management pricing", ("fare", "demand", "seat", "forecast"), ("random", "flat", "free")),
    ("glacier ice-core paleoclimatology", ("bubble", "isotope", "layer", "atmosphere"), ("fossil", "volcano", "modern")),
    ("container orchestration scheduling", ("node", "quota", "replica", "probe"), ("baremetal", "manual", "single")),
    ("human circadian rhythm entrainment", ("melatonin", "retina", "cortisol", "zeitgeber"), ("caffeine", "alarm", "random")),
)

_END_PHRASES: Tuple[str, ...] = (
    "End of technical brief.",
    "Verification complete.",
    "Summary concluded.",
    "Notes finalized.",
    "Report closed.",
    "Briefing finished.",
)

_START_PHRASES: Tuple[str, ...] = (
    "Executive Overview:",
    "Technical Note:",
    "Field Summary:",
    "Key Findings:",
    "Analytical Brief:",
)

_JSON_SCHEMAS: Tuple[Tuple[str, Tuple[str, ...], Dict[str, str]], ...] = (
    ("system summary", ("topic", "key_mechanism", "risks", "score"), {"topic": "str", "key_mechanism": "str", "risks": "list", "score": "int"}),
    ("comparison card", ("subject", "advantages", "limitations", "recommended"), {"subject": "str", "advantages": "list", "limitations": "list", "recommended": "bool"}),
    ("diagnostic record", ("domain", "primary_factor", "metrics", "status"), {"domain": "str", "primary_factor": "str", "metrics": "list", "status": "str"}),
    ("briefing object", ("title", "summary", "takeaways", "confidence"), {"title": "str", "summary": "str", "takeaways": "list", "confidence": "int"}),
)

_YAML_SCHEMAS: Tuple[Tuple[str, ...], ...] = (
    ("topic", "overview", "key_factors", "tradeoff"),
    ("subject", "mechanism", "benefits", "constraint"),
    ("domain", "summary", "steps", "risk"),
)

_CSV_SCHEMAS: Tuple[Tuple[str, ...], ...] = (
    ("component", "role", "bottleneck"),
    ("stage", "input", "output"),
    ("factor", "impact", "mitigation"),
    ("metric", "target", "tradeoff"),
)

_SECTION_SETS: Tuple[Tuple[str, ...], ...] = (
    ("Overview", "Mechanism", "Tradeoffs"),
    ("Background", "Key Drivers", "Open Challenges"),
    ("Core Principle", "Practical Impact"),
    ("Context", "Failure Modes", "Mitigations"),
)


def _generate_programmatic_if_items(
    count: int,
    rng: random.Random,
    blocklist: Tuple[Set[str], Set[str], List[Set[str]]],
    start_idx: int = 0,
) -> List[Dict[str, Any]]:
    """Deterministically synthesize `count` diverse, non-contradictory multi-constraint IF tasks."""
    items: List[Dict[str, Any]] = []
    modes = ("prose_multi", "bullets", "numbered", "sections", "json", "yaml", "csv", "case_style")
    attempt = 0

    while len(items) < count and attempt < count * 8 + 100:
        idx = start_idx + len(items)
        mode = modes[(idx + attempt) % len(modes)]
        attempt += 1

        topic, req_pool, forb_pool = _IF_TOPICS[rng.randrange(len(_IF_TOPICS))]
        req_kws = rng.sample(list(req_pool), k=2)
        forb_ws = rng.sample(list(forb_pool), k=2)
        constraints: List[Dict[str, Any]] = []
        instr_lines: List[str] = []

        if mode == "json":
            schema_name, req_keys, key_types = _JSON_SCHEMAS[rng.randrange(len(_JSON_SCHEMAS))]
            strict_raw = rng.random() < 0.5
            constraints.append(
                {
                    "id": "prog:json_schema",
                    "kwargs": {
                        "required_keys": list(req_keys),
                        "exact_keys": True,
                        "key_types": dict(key_types),
                        "strict_no_fence": strict_raw,
                    },
                }
            )
            fmt_rule = (
                "Output ONLY raw valid JSON (no markdown code fences and no extra text)"
                if strict_raw
                else "Output a valid JSON object with no surrounding explanation"
            )
            type_desc = ", ".join(f'"{k}" ({key_types[k]})' for k in req_keys)
            instr_lines.append(f"{fmt_rule} representing a {schema_name} with these exact keys and types: {type_desc}.")
            constraints.append({"id": "prog:required_keywords", "kwargs": {"keywords": req_kws}})
            instr_lines.append(f"Include the words '{req_kws[0]}' and '{req_kws[1]}' somewhere in the JSON string values.")
            constraints.append({"id": "prog:forbidden_words", "kwargs": {"forbidden_words": forb_ws}})
            instr_lines.append(f"Do NOT use the words '{forb_ws[0]}' or '{forb_ws[1]}'.")
            prompt = f"Create a structured JSON analysis of {topic}.\nFollow ALL constraints strictly:\n" + "\n".join(
                f"- {ln}" for ln in instr_lines
            )

        elif mode == "yaml":
            req_keys = _YAML_SCHEMAS[rng.randrange(len(_YAML_SCHEMAS))]
            constraints.append({"id": "prog:yaml_schema", "kwargs": {"required_keys": list(req_keys)}})
            instr_lines.append(
                f"Respond ONLY with valid YAML containing top-level keys: {', '.join(req_keys)}."
            )
            constraints.append({"id": "prog:required_keywords", "kwargs": {"keywords": req_kws}})
            instr_lines.append(f"Include both keywords '{req_kws[0]}' and '{req_kws[1]}'.")
            constraints.append({"id": "prog:no_exclamation", "kwargs": {}})
            instr_lines.append("Do not include any exclamation marks (!).")
            constraints.append({"id": "prog:forbidden_words", "kwargs": {"forbidden_words": [forb_ws[0]]}})
            instr_lines.append(f"Never use the word '{forb_ws[0]}'.")
            prompt = f"Write a concise YAML specification explaining {topic}.\nRequirements:\n" + "\n".join(
                f"- {ln}" for ln in instr_lines
            )

        elif mode == "csv":
            headers = _CSV_SCHEMAS[rng.randrange(len(_CSV_SCHEMAS))]
            nrows = rng.choice([3, 4, 5])
            constraints.append({"id": "prog:csv_schema", "kwargs": {"headers": list(headers), "num_rows": nrows}})
            instr_lines.append(
                f"Output ONLY valid CSV (no prose before or after) with exact header `{','.join(headers)}` and exactly {nrows} data rows."
            )
            constraints.append({"id": "prog:required_keywords", "kwargs": {"keywords": [req_kws[0]]}})
            instr_lines.append(f"Include the term '{req_kws[0]}' in at least one cell.")
            constraints.append({"id": "prog:forbidden_words", "kwargs": {"forbidden_words": [forb_ws[0]]}})
            instr_lines.append(f"Do not use the word '{forb_ws[0]}'.")
            prompt = f"Summarize {topic} as a compact CSV table.\nConstraints:\n" + "\n".join(
                f"- {ln}" for ln in instr_lines
            )

        elif mode == "bullets":
            nb = rng.choice([3, 4, 5, 6])
            constraints.append({"id": "prog:bullet_count_exact", "kwargs": {"num_bullets": nb}})
            instr_lines.append(f"Use exactly {nb} Markdown bullet points (each line starting with `- ` or `* `).")
            constraints.append({"id": "prog:required_keywords", "kwargs": {"keywords": req_kws}})
            instr_lines.append(f"Include the words '{req_kws[0]}' and '{req_kws[1]}'.")
            constraints.append({"id": "prog:forbidden_words", "kwargs": {"forbidden_words": forb_ws}})
            instr_lines.append(f"Do not include the forbidden words '{forb_ws[0]}' or '{forb_ws[1]}'.")
            if rng.random() < 0.5:
                constraints.append({"id": "prog:no_commas", "kwargs": {}})
                instr_lines.append("Do not use any commas (,) anywhere in your response.")
            else:
                constraints.append({"id": "prog:title_wrapped", "kwargs": {}})
                instr_lines.append("Include a short title wrapped in double angle brackets like <<Your Title>>.")
            lo, hi = rng.choice([(45, 110), (60, 140)])
            constraints.append({"id": "prog:word_count_range", "kwargs": {"min_words": lo, "max_words": hi}})
            instr_lines.append(f"Keep the total word count strictly between {lo} and {hi} words.")
            prompt = f"Explain the core principles of {topic}.\nFollow EVERY constraint:\n" + "\n".join(
                f"- {ln}" for ln in instr_lines
            )

        elif mode == "numbered":
            ni = rng.choice([3, 4, 5])
            constraints.append({"id": "prog:numbered_list_exact", "kwargs": {"num_items": ni}})
            instr_lines.append(f"Format your response as a numbered list with exactly {ni} items (`1. `, `2. `, ...).")
            constraints.append({"id": "prog:required_keywords", "kwargs": {"keywords": req_kws}})
            instr_lines.append(f"Use both words '{req_kws[0]}' and '{req_kws[1]}'.")
            constraints.append({"id": "prog:no_exclamation", "kwargs": {}})
            instr_lines.append("Do not use any exclamation marks (!).")
            if rng.random() < 0.5:
                ep = _END_PHRASES[rng.randrange(len(_END_PHRASES))]
                constraints.append({"id": "prog:end_phrase", "kwargs": {"phrase": ep}})
                instr_lines.append(f"End your entire response with the exact phrase: {ep}")
            else:
                constraints.append({"id": "prog:postscript", "kwargs": {"marker": "P.S."}})
                instr_lines.append("Add a short postscript on a new line at the end starting with `P.S.`.")
            prompt = f"Outline the main stages or considerations in {topic}.\nStrict instructions:\n" + "\n".join(
                f"- {ln}" for ln in instr_lines
            )

        elif mode == "sections":
            sec = _SECTION_SETS[rng.randrange(len(_SECTION_SETS))]
            constraints.append({"id": "prog:section_headers", "kwargs": {"headers": list(sec)}})
            hdr_list = ", ".join(f"`## {h}`" for h in sec)
            instr_lines.append(f"Organize the response using ONLY these exact Markdown level-2 section headings: {hdr_list}.")
            lo, hi = rng.choice([(70, 150), (90, 180)])
            constraints.append({"id": "prog:word_count_range", "kwargs": {"min_words": lo, "max_words": hi}})
            instr_lines.append(f"Total length must be between {lo} and {hi} words.")
            constraints.append({"id": "prog:required_keywords", "kwargs": {"keywords": req_kws}})
            instr_lines.append(f"Mention '{req_kws[0]}' and '{req_kws[1]}'.")
            constraints.append({"id": "prog:forbidden_words", "kwargs": {"forbidden_words": [forb_ws[0]]}})
            instr_lines.append(f"Avoid using the word '{forb_ws[0]}'.")
            prompt = f"Write a structured technical explainer on {topic}.\nFollow all formatting rules:\n" + "\n".join(
                f"- {ln}" for ln in instr_lines
            )

        elif mode == "case_style":
            use_lower = rng.random() < 0.55
            if use_lower:
                constraints.append({"id": "prog:all_lowercase", "kwargs": {}})
                instr_lines.append("Write your ENTIRE response in lowercase letters only (zero capital letters).")
            else:
                constraints.append({"id": "prog:all_uppercase", "kwargs": {}})
                instr_lines.append("Write your ENTIRE response in ALL CAPITAL LETTERS (zero lowercase letters).")
            ns_lo, ns_hi = rng.choice([(3, 4), (4, 5), (2, 3)])
            constraints.append(
                {"id": "prog:sentence_count_range", "kwargs": {"min_sentences": ns_lo, "max_sentences": ns_hi}}
            )
            instr_lines.append(f"Write between {ns_lo} and {ns_hi} complete sentences.")
            constraints.append({"id": "prog:no_commas", "kwargs": {}})
            instr_lines.append("Do not use any commas (,).")
            constraints.append({"id": "prog:required_keywords", "kwargs": {"keywords": [req_kws[0]]}})
            instr_lines.append(f"Include the word '{req_kws[0]}' (matching your required letter casing).")
            if rng.random() < 0.45:
                constraints.append({"id": "prog:quote_wrapped", "kwargs": {}})
                instr_lines.append('Wrap your entire response inside double quotation marks (`"..."`).')
            prompt = f"Briefly describe {topic}.\nObey EVERY constraint:\n" + "\n".join(
                f"- {ln}" for ln in instr_lines
            )

        else:  # prose_multi
            np_cnt = rng.choice([2, 3])
            constraints.append({"id": "prog:paragraph_count_exact", "kwargs": {"num_paragraphs": np_cnt}})
            instr_lines.append(f"Write exactly {np_cnt} paragraphs separated by blank lines.")
            lo, hi = (60, 130) if np_cnt == 2 else (90, 180)
            constraints.append({"id": "prog:word_count_range", "kwargs": {"min_words": lo, "max_words": hi}})
            instr_lines.append(f"Keep the total word count between {lo} and {hi} words.")
            constraints.append({"id": "prog:required_keywords", "kwargs": {"keywords": req_kws}})
            instr_lines.append(f"Include both '{req_kws[0]}' and '{req_kws[1]}'.")
            constraints.append({"id": "prog:forbidden_words", "kwargs": {"forbidden_words": forb_ws}})
            instr_lines.append(f"Do not use the words '{forb_ws[0]}' or '{forb_ws[1]}'.")
            if rng.random() < 0.5:
                sp = _START_PHRASES[rng.randrange(len(_START_PHRASES))]
                constraints.append({"id": "prog:start_phrase", "kwargs": {"phrase": sp}})
                instr_lines.append(f"Begin your response with the exact words: {sp}")
            else:
                ep = _END_PHRASES[rng.randrange(len(_END_PHRASES))]
                constraints.append({"id": "prog:end_phrase", "kwargs": {"phrase": ep}})
                instr_lines.append(f"Finish your response with the exact phrase: {ep}")
            prompt = f"Explain {topic} clearly and accurately.\nStrictly obey all rules:\n" + "\n".join(
                f"- {ln}" for ln in instr_lines
            )

        if is_prompt_overlapping_ifbench(prompt, blocklist):
            continue

        # Balanced 50/50 No-Think / Think across all programmatic IF modes
        enable_thinking = (len(items) % 2 == 1)
        items.append(
            {
                "id": f"if_prog_{idx:04d}",
                "domain": "if",
                "prompt": prompt,
                "meta": {
                    "source": "programmatic",
                    "mode": mode,
                    "constraints": constraints,
                    "partial_credit": False,
                },
                "enable_thinking": enable_thinking,
            }
        )

    return items


def _load_filtered_ifeval_items(
    max_count: int,
    rng: random.Random,
    blocklist: Tuple[Set[str], Set[str], List[Set[str]]],
) -> List[Dict[str, Any]]:
    """Load `google/IFEval` prompts strictly filtered against `allenai/IFBench_test`."""
    if max_count <= 0:
        return []
    try:
        from datasets import load_dataset  # type: ignore

        ds = list(load_dataset("google/IFEval", split="train", token=os.environ.get("HF_TOKEN")))
    except Exception:
        return []

    supported_ids: Set[str] = {
        "punctuation:no_comma",
        "keywords:existence",
        "keywords:forbidden_words",
        "keywords:frequency",
        "keywords:letter_frequency",
        "length_constraints:number_words",
        "length_constraints:number_sentences",
        "length_constraints:number_paragraphs",
        "length_constraints:nth_paragraph_first_word",
        "detectable_format:number_bullet_lists",
        "detectable_format:number_highlighted_sections",
        "detectable_format:multiple_sections",
        "detectable_format:title",
        "detectable_format:json_format",
        "detectable_format:constrained_response",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "change_case:english_capital",
        "change_case:english_lowercase",
        "change_case:capital_word_frequency",
        "startend:end_checker",
        "startend:quotation",
        "combination:repeat_prompt",
        "combination:two_responses",
    }
    if _langdetect is not None:
        supported_ids.add("language:response_language")

    order = list(range(len(ds)))
    rng.shuffle(order)

    out: List[Dict[str, Any]] = []
    for pos in order:
        if len(out) >= max_count:
            break
        row = ds[pos]
        prompt = str(row.get("prompt") or "").strip()
        id_list = list(row.get("instruction_id_list") or [])
        kw_list = list(row.get("kwargs") or [])
        if not prompt or not id_list or len(id_list) != len(kw_list):
            continue
        if any(cid not in supported_ids for cid in id_list):
            continue
        if is_prompt_overlapping_ifbench(prompt, blocklist):
            continue
        constraints = [
            {"id": str(cid), "kwargs": {k: v for k, v in (kw or {}).items() if v is not None}}
            for cid, kw in zip(id_list, kw_list)
        ]
        # Alternate 50% No-Think and 50% Think
        enable_thinking = (len(out) % 2 == 1)
        out.append(
            {
                "id": f"if_ifeval_{row.get('key', pos)}",
                "domain": "if",
                "prompt": prompt,
                "meta": {
                    "source": "google/IFEval",
                    "constraints": constraints,
                    "partial_credit": False,
                },
                "enable_thinking": enable_thinking,
            }
        )
    return out


# =============================================================================
# 4. MATH Domain: Nested-Brace Boxed Extractor, Symbolic Verifier & Train Pool
# =============================================================================


def extract_boxed(text: str) -> Optional[str]:
    """Extract the LAST `\\boxed{...}` content, properly matching arbitrarily nested braces."""
    if not text:
        return None
    matches: List[str] = []
    idx = 0
    needle = r"\boxed{"
    n = len(text)
    while True:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        i = pos + len(needle)
        depth = 1
        start = i
        while i < n and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            matches.append(text[start : i - 1].strip())
        idx = i
    return matches[-1] if matches else None


def extract_math_answer(text: str) -> str:
    """Extract final math answer from clean (think-stripped) model output."""
    if not text:
        return ""
    boxed = extract_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip()
    m_hash = re.findall(r"####\s*([^\n]+)", text)
    if m_hash:
        return m_hash[-1].strip()
    m_final = re.findall(
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?([^\n.$]+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if m_final:
        return m_final[-1].strip().rstrip(".")
    # Last numeric or fraction token in trailing window
    m_num = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?%?", text[-240:])
    return m_num[-1].strip() if m_num else ""


def _normalize_math_str(expr: str) -> str:
    s = (expr or "").strip()
    # Unwrap surrounding $ ... $ or \( ... \)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    # Unwrap \text{...}, \mathrm{...}, \mathbf{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", "").replace(r"\;", "").replace(r"\!", "").replace(r"\ ", "")
    s = s.replace(r"\%", "%").replace(r"\$", "")
    s = s.replace("−", "-").replace("×", "*").replace(r"\cdot", "*").replace(r"\times", "*")
    # Strip trailing period and leading '+'
    s = s.strip().rstrip(".")
    if s.startswith("+"):
        s = s[1:].strip()
    # Remove thousands commas inside digits (e.g. 1,250 -> 1250) without breaking tuples (1, 2)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    # Remove spaces around operators/parens
    s = re.sub(r"\s+", "", s)
    return s


def _latex_to_basic_expr(s: str) -> str:
    """Convert common LaTeX math constructs (`\\frac`, `\\sqrt`, `\\pi`, `^`) to parseable math."""
    out = _normalize_math_str(s)
    # Replace \frac{a}{b} iteratively (supports nested fractions)
    for _ in range(6):
        pos = out.find(r"\frac{")
        if pos == -1:
            break
        # Parse numerator brace group
        i = pos + 6
        depth = 1
        while i < len(out) and depth > 0:
            if out[i] == "{":
                depth += 1
            elif out[i] == "}":
                depth -= 1
            i += 1
        if depth != 0 or i >= len(out) or out[i] != "{":
            break
        num = out[pos + 6 : i - 1]
        j = i + 1
        depth = 1
        while j < len(out) and depth > 0:
            if out[j] == "{":
                depth += 1
            elif out[j] == "}":
                depth -= 1
            j += 1
        if depth != 0:
            break
        den = out[i + 1 : j - 1]
        out = out[:pos] + f"(({num})/({den}))" + out[j:]

    # Replace \sqrt{x} -> sqrt(x) and \sqrt[n]{x} -> (x)**(1/(n))
    out = re.sub(r"\\sqrt\[([^\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", out)
    for _ in range(4):
        pos = out.find(r"\sqrt{")
        if pos == -1:
            break
        i = pos + 6
        depth = 1
        while i < len(out) and depth > 0:
            if out[i] == "{":
                depth += 1
            elif out[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break
        inner = out[pos + 6 : i - 1]
        out = out[:pos] + f"sqrt({inner})" + out[i:]

    out = out.replace(r"\pi", "pi")
    out = out.replace("^", "**")
    out = out.replace("{", "(").replace("}", ")")
    return out


def _try_to_fraction(s: str) -> Optional[Fraction]:
    """Parse plain integers, decimals, and simple fractions `a/b` or `((a)/(b))` to exact Fraction."""
    norm = _latex_to_basic_expr(s)
    if not norm:
        return None
    # Strip balanced outer parens
    while norm.startswith("(") and norm.endswith(")"):
        depth = 0
        balanced = True
        for idx, ch in enumerate(norm):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(norm) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            norm = norm[1:-1]
        else:
            break

    # Handle trailing percent sign cleanly only when explicit
    is_pct = norm.endswith("%")
    core = norm[:-1] if is_pct else norm
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", core):
        val = Fraction(core)
        return val / 100 if is_pct else val
    m_frac = re.fullmatch(r"\(?([-+]?\d+(?:\.\d+)?)\)?/\(?([-+]?\d+(?:\.\d+)?)\)?", core)
    if m_frac:
        den = Fraction(m_frac.group(2))
        if den == 0:
            return None
        val = Fraction(m_frac.group(1)) / den
        return val / 100 if is_pct else val
    return None


def verify_math_answer(pred_raw: str, gold_raw: str) -> Tuple[bool, str]:
    """Verify mathematical equivalence between predicted and gold answer strings."""
    if not pred_raw or not gold_raw:
        return False, "empty_math"

    p_norm = _normalize_math_str(pred_raw)
    g_norm = _normalize_math_str(gold_raw)
    if not p_norm or not g_norm:
        return False, "empty_norm"
    if p_norm.lower() == g_norm.lower():
        return True, "exact"

    # Handle case where one has trailing '%' and the other matches numerically as percentage value
    if (p_norm.endswith("%") != g_norm.endswith("%")):
        p_strip = p_norm[:-1] if p_norm.endswith("%") else p_norm
        g_strip = g_norm[:-1] if g_norm.endswith("%") else g_norm
        if p_strip.lower() == g_strip.lower():
            return True, "exact_pct"

    # Exact rational / float comparison
    pf = _try_to_fraction(p_norm)
    gf = _try_to_fraction(g_norm)
    if pf is not None and gf is not None:
        if pf == gf:
            return True, "exact_fraction"
        p_fl, g_fl = float(pf), float(gf)
        if math.isfinite(p_fl) and math.isfinite(g_fl):
            if abs(p_fl - g_fl) <= 1e-6 * max(1.0, abs(g_fl)):
                return True, "close_float"
        return False, f"num_mismatch({p_norm}!={g_norm})"

    # Optional SymPy symbolic equivalence (guarded against huge/malformed expressions)
    if _sympy is not None and len(p_norm) <= 120 and len(g_norm) <= 120:
        p_expr_s = _latex_to_basic_expr(p_norm)
        g_expr_s = _latex_to_basic_expr(g_norm)
        # Reject suspicious strings containing dunder/unsafe characters
        if not re.search(r"__|import|lambda|eval|exec", p_expr_s + g_expr_s):
            try:
                trans = standard_transformations + (implicit_multiplication_application, convert_xor)
                local_dict = {"pi": _sympy.pi, "sqrt": _sympy.sqrt, "E": _sympy.E, "I": _sympy.I}
                pe = parse_expr(p_expr_s, local_dict=local_dict, transformations=trans)
                ge = parse_expr(g_expr_s, local_dict=local_dict, transformations=trans)
                # Fast numeric check for constant expressions first
                if not pe.free_symbols and not ge.free_symbols:
                    pv = complex(pe.evalf(20))
                    gv = complex(ge.evalf(20))
                    if abs(pv - gv) <= 1e-6 * max(1.0, abs(gv)):
                        return True, "sympy_evalf"
                diff = _sympy.simplify(pe - ge)
                if diff == 0:
                    return True, "sympy_exact"
            except Exception:
                pass

    return False, f"mismatch({p_norm}!={g_norm})"


def _generate_synthetic_math_items(count: int, rng: random.Random, start_idx: int = 0) -> List[Dict[str, Any]]:
    """Deterministic offline math fallback covering arithmetic, algebra, fractions, combinatorics, geometry."""
    items: List[Dict[str, Any]] = []
    for k in range(count):
        kind = k % 6
        if kind == 0:
            # Linear equation a*x + b = c
            a = rng.randint(2, 15)
            x = rng.randint(-12, 25)
            b = rng.randint(-30, 30)
            c = a * x + b
            b_str = f"+ {b}" if b >= 0 else f"- {abs(b)}"
            q = f"Solve for $x$: ${a}x {b_str} = {c}$."
            gold = str(x)
        elif kind == 1:
            # Exact fraction sum/difference
            n1, d1 = rng.randint(1, 11), rng.randint(2, 12)
            n2, d2 = rng.randint(1, 11), rng.randint(2, 12)
            op = rng.choice(["+", "-"])
            val = Fraction(n1, d1) + Fraction(n2, d2) if op == "+" else Fraction(n1, d1) - Fraction(n2, d2)
            q = f"Compute the exact value of $\\frac{{{n1}}}{{{d1}}} {op} \\frac{{{n2}}}{{{d2}}}$ as a reduced fraction or integer."
            gold = str(val.numerator) if val.denominator == 1 else f"\\frac{{{val.numerator}}}{{{val.denominator}}}"
        elif kind == 2:
            # Multi-step word problem
            boxes = rng.randint(4, 18)
            per_box = rng.randint(6, 24)
            sold = rng.randint(5, boxes * per_box - 5)
            extra = rng.randint(3, 25)
            ans = boxes * per_box - sold + extra
            q = (
                f"A warehouse starts with {boxes} crates containing {per_box} sensors each. "
                f"Workers ship {sold} sensors in the morning and receive a delivery of {extra} more sensors in the afternoon. "
                f"How many sensors are in the warehouse at the end of the day?"
            )
            gold = str(ans)
        elif kind == 3:
            # Combinatorics: C(n, r)
            n = rng.randint(6, 12)
            r = rng.randint(2, min(4, n - 1))
            ans = math.comb(n, r)
            q = f"In how many ways can a committee of {r} engineers be chosen from a pool of {n} distinct engineers?"
            gold = str(ans)
        elif kind == 4:
            # Modular arithmetic
            base = rng.randint(3, 19)
            exp = rng.randint(4, 15)
            mod = rng.choice([5, 7, 9, 11, 13])
            ans = pow(base, exp, mod)
            q = f"What is the remainder when ${base}^{{{exp}}}$ is divided by ${mod}$?"
            gold = str(ans)
        else:
            # System of two linear equations -> x + y or x*y
            x = rng.randint(2, 14)
            y = rng.randint(2, 14)
            s1 = x + y
            s2 = 2 * x + 3 * y
            q = f"If $x + y = {s1}$ and $2x + 3y = {s2}$, what is the value of $x \\cdot y$?"
            gold = str(x * y)

        items.append(
            {
                "id": f"math_syn_{start_idx + k:04d}",
                "domain": "math",
                "prompt": f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{q}",
                "meta": {"source": "synthetic_math", "gold": gold},
                "enable_thinking": True,
            }
        )
    return items


def _build_math_pool(n_math: int, rng: random.Random) -> List[Dict[str, Any]]:
    if n_math <= 0:
        return []
    out: List[Dict[str, Any]] = []
    n_gsm = n_math // 2
    n_comp = n_math - n_gsm

    # 1) GSM8K train split
    try:
        from datasets import load_dataset  # type: ignore

        gsm = list(load_dataset("openai/gsm8k", "main", split="train", token=os.environ.get("HF_TOKEN")))
        idxs = list(range(len(gsm)))
        rng.shuffle(idxs)
        for i in idxs:
            if len(out) >= n_gsm:
                break
            row = gsm[i]
            m = re.search(r"####\s*([^\n]+)", str(row.get("answer") or ""))
            if not m:
                continue
            gold = m.group(1).strip()
            q = str(row["question"]).strip()
            out.append(
                {
                    "id": f"math_gsm8k_{i:05d}",
                    "domain": "math",
                    "prompt": f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{q}",
                    "meta": {"source": "openai/gsm8k:train", "gold": gold},
                    "enable_thinking": True,
                }
            )
    except Exception:
        pass

    # 2) Competition MATH train split (NEVER MATH-500 test!)
    math_added = 0
    for ds_name in ("DigitalLearningGmbH/MATH-lighteval", "hendrycks/competition_math"):
        if math_added >= n_comp:
            break
        try:
            from datasets import load_dataset  # type: ignore

            mds = list(load_dataset(ds_name, split="train", token=os.environ.get("HF_TOKEN")))
            idxs = list(range(len(mds)))
            rng.shuffle(idxs)
            for i in idxs:
                if math_added >= n_comp:
                    break
                row = mds[i]
                sol = str(row.get("solution") or "")
                gold = extract_boxed(sol)
                if not gold or len(gold) > 64:
                    continue
                prob = str(row.get("problem") or "").strip()
                if not prob:
                    continue
                out.append(
                    {
                        "id": f"math_comp_{i:05d}",
                        "domain": "math",
                        "prompt": f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{prob}",
                        "meta": {
                            "source": f"{ds_name}:train",
                            "gold": gold,
                            "level": str(row.get("level") or ""),
                            "type": str(row.get("type") or ""),
                        },
                        "enable_thinking": True,
                    }
                )
                math_added += 1
            break
        except Exception:
            continue

    # 3) Fill any shortfall offline deterministically
    if len(out) < n_math:
        out.extend(_generate_synthetic_math_items(n_math - len(out), rng, start_idx=len(out)))

    return out[:n_math]


# =============================================================================
# 5. CODE Domain: AST MBPP Signature Builder & Sandboxed Subprocess Verifier
# =============================================================================


def extract_mbpp_signature(row: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Extract required entry-point function name & exact `def ...` signature via AST."""
    code = str(row.get("code") or "")
    tests = row.get("test_list") or []
    code_lines = code.splitlines()

    defs: Dict[str, str] = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                sig_line = (
                    code_lines[node.lineno - 1].strip()
                    if 0 <= node.lineno - 1 < len(code_lines)
                    else f"def {node.name}():"
                )
                defs[node.name] = sig_line
    except SyntaxError:
        for ln in code_lines:
            m = re.match(r"^\s*def\s+([a-zA-Z_]\w*)\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:", ln)
            if m:
                defs[m.group(1)] = ln.strip()

    called: List[str] = []
    for t in tests:
        try:
            t_tree = ast.parse(str(t))
            for node in ast.walk(t_tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    fn = node.func.id
                    if fn not in _PY_BUILTINS and fn not in called:
                        called.append(fn)
        except SyntaxError:
            for fn in re.findall(r"\b([a-zA-Z_]\w*)\s*\(", str(t)):
                if fn not in _PY_BUILTINS and fn not in called:
                    called.append(fn)

    for fn in called:
        if fn in defs:
            return fn, defs[fn]
    if called:
        return called[0], None
    if defs:
        last_name = list(defs.keys())[-1]
        return last_name, defs[last_name]
    return None, None


def format_mbpp_prompt(
    description: str,
    entry_name: Optional[str],
    signature: Optional[str],
    test_list: Sequence[str],
) -> str:
    """Build MBPP prompt explicitly including `def <name>(...)` signature & example assertion."""
    hints: List[str] = []
    if signature:
        hints.append(f"Use this exact function signature:\n```python\n{signature}\n```")
    elif entry_name:
        hints.append(f"Name your function `{entry_name}`.")
    if test_list:
        hints.append(f"Your function must pass this example test:\n```python\n{test_list[0]}\n```")
    hint_block = ("\n\n" + "\n\n".join(hints)) if hints else ""
    return (
        "Write a clean, self-contained Python solution for the following task. "
        "Put your final Python code inside a ```python``` block.\n\n"
        f"{description.strip()}{hint_block}"
    )


def extract_python_code(text: str) -> str:
    """Extract Python code from fenced markdown block (last block preferred) or raw text."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip("\n")
    return text.strip()


def _check_code_safety(code: str) -> Optional[str]:
    """Static AST guard blocking destructive OS/network/file-write primitives in untrusted rollouts."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax_error:{e.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _DISALLOWED_CODE_MODULES:
                    return f"blocked_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _DISALLOWED_CODE_MODULES:
                return f"blocked_import:{root}"
        elif isinstance(node, ast.Attribute):
            if node.attr in _DISALLOWED_CODE_ATTRS:
                return f"blocked_attr:{node.attr}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("__import__", "eval", "exec", "compile"):
                return f"blocked_call:{node.func.id}"
            if node.func.id == "open":
                return "blocked_call:open"
    return None


def _get_nvme_temp_dir() -> str:
    """Return fast local/system temp directory."""
    override = os.environ.get("S3_TEMP_DIR")
    if override:
        Path(override).mkdir(parents=True, exist_ok=True)
        return override
    return tempfile.gettempdir()


def verify_code_solution(
    clean_text: str,
    test_list: Sequence[str],
    test_setup: str = "",
    timeout: float = 5.0,
) -> Tuple[bool, str]:
    """Execute Python solution against unit tests in an isolated subprocess with strict 5s timeout."""
    code_body = extract_python_code(clean_text)
    if not code_body:
        return False, "empty_code"

    safety_err = _check_code_safety(code_body)
    if safety_err is not None:
        return False, safety_err

    setup_str = (test_setup or "").strip()
    tests_str = "\n".join(str(t) for t in test_list)
    full_script = f"{setup_str}\n\n{code_body}\n\n{tests_str}\n"

    tmp_path: Optional[str] = None
    proc: Optional[subprocess.Popen[str]] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            prefix="s3_code_",
            dir=_get_nvme_temp_dir(),
            delete=False,
            encoding="utf-8",
        ) as tf:
            tf.write(full_script)
            tmp_path = tf.name

        proc = subprocess.Popen(
            [sys.executable, "-I", tmp_path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out, err = proc.communicate(timeout=float(timeout))
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            return False, "timeout"

        if proc.returncode == 0:
            return True, "pass"
        err_lines = (err or out or "").strip().splitlines()
        tail = err_lines[-1][:140] if err_lines else f"rc={proc.returncode}"
        return False, tail
    except Exception as e:
        return False, f"exec_exc:{type(e).__name__}"
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _generate_synthetic_code_items(count: int, rng: random.Random, start_idx: int = 0) -> List[Dict[str, Any]]:
    """Deterministic offline algorithmic Python fallback with exact signatures & real assertions."""
    templates: List[Tuple[str, str, str, List[str]]] = [
        (
            "sum_multiples",
            "def sum_multiples(n: int, k: int) -> int:",
            "Return the sum of all positive integers strictly less than `n` that are divisible by `k`.",
            [
                "assert sum_multiples(10, 3) == 18",
                "assert sum_multiples(1, 5) == 0",
                "assert sum_multiples(20, 4) == 40",
                "assert sum_multiples(15, 5) == 15",
            ],
        ),
        (
            "rotate_right",
            "def rotate_right(nums: list, k: int) -> list:",
            "Return a new list obtained by rotating `nums` to the right by `k` positions.",
            [
                "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]",
                "assert rotate_right([], 3) == []",
                "assert rotate_right([10, 20], 5) == [20, 10]",
                "assert rotate_right([7], 0) == [7]",
            ],
        ),
        (
            "run_length_encode",
            "def run_length_encode(s: str) -> list:",
            "Encode consecutive repeated characters of `s` into a list of `(char, count)` tuples.",
            [
                "assert run_length_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]",
                "assert run_length_encode('') == []",
                "assert run_length_encode('x') == [('x', 1)]",
                "assert run_length_encode('abbbba') == [('a', 1), ('b', 4), ('a', 1)]",
            ],
        ),
        (
            "merge_intervals",
            "def merge_intervals(intervals: list) -> list:",
            "Given a list of `[start, end]` intervals, merge all overlapping intervals and return them sorted by start.",
            [
                "assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]",
                "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]",
                "assert merge_intervals([]) == []",
                "assert merge_intervals([[5, 7], [1, 2], [2, 4]]) == [[1, 4], [5, 7]]",
            ],
        ),
        (
            "second_largest_unique",
            "def second_largest_unique(nums: list):",
            "Return the second largest distinct number in `nums`, or `None` if fewer than two distinct numbers exist.",
            [
                "assert second_largest_unique([4, 1, 7, 7, 3]) == 4",
                "assert second_largest_unique([5, 5, 5]) is None",
                "assert second_largest_unique([-10, -2, -5]) == -5",
                "assert second_largest_unique([9]) is None",
            ],
        ),
        (
            "is_balanced_brackets",
            "def is_balanced_brackets(s: str) -> bool:",
            "Return `True` if brackets `()`, `[]`, and `{}` in string `s` are properly balanced, else `False`.",
            [
                "assert is_balanced_brackets('([{}])') is True",
                "assert is_balanced_brackets('(]') is False",
                "assert is_balanced_brackets('a+(b*[c-d])') is True",
                "assert is_balanced_brackets('(((') is False",
            ],
        ),
        (
            "longest_increasing_run",
            "def longest_increasing_run(nums: list) -> int:",
            "Return the length of the longest strictly increasing contiguous subarray in `nums`.",
            [
                "assert longest_increasing_run([1, 3, 5, 4, 7]) == 3",
                "assert longest_increasing_run([]) == 0",
                "assert longest_increasing_run([2, 2, 2]) == 1",
                "assert longest_increasing_run([1, 2, 3, 4]) == 4",
            ],
        ),
        (
            "matrix_transpose",
            "def matrix_transpose(grid: list) -> list:",
            "Return the transpose of a rectangular 2D list `grid` (or `[]` if `grid` is empty).",
            [
                "assert matrix_transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]",
                "assert matrix_transpose([]) == []",
                "assert matrix_transpose([[7]]) == [[7]]",
                "assert matrix_transpose([[1], [2], [3]]) == [[1, 2, 3]]",
            ],
        ),
    ]

    items: List[Dict[str, Any]] = []
    for i in range(count):
        base_fn, sig, desc, tests = templates[i % len(templates)]
        suffix = f"_{i // len(templates)}" if i >= len(templates) else ""
        fn_name = f"{base_fn}{suffix}"
        mod_sig = sig.replace(f"def {base_fn}(", f"def {fn_name}(")
        mod_tests = [t.replace(f"{base_fn}(", f"{fn_name}(") for t in tests]
        items.append(
            {
                "id": f"code_syn_{start_idx + i:04d}",
                "domain": "code",
                "prompt": format_mbpp_prompt(desc, fn_name, mod_sig, mod_tests),
                "meta": {
                    "source": "synthetic_code",
                    "entry_point": fn_name,
                    "signature": mod_sig,
                    "test_list": mod_tests,
                    "test_setup": "",
                },
                "enable_thinking": True,
            }
        )
    return items


def _build_code_pool(n_code: int, rng: random.Random) -> List[Dict[str, Any]]:
    if n_code <= 0:
        return []
    out: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set()

    # Prefer MBPP sanitized train first (cleanest descriptions), then MBPP full train + validation
    # STRICTLY NEVER load MBPP `test` split or HumanEval+!
    sanitized_by_tid: Dict[int, Dict[str, Any]] = {}
    try:
        from datasets import load_dataset  # type: ignore

        san_tr = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train", token=os.environ.get("HF_TOKEN")))
        for r in san_tr:
            sanitized_by_tid[int(r["task_id"])] = r
    except Exception:
        sanitized_by_tid = {}

    raw_rows: List[Dict[str, Any]] = []
    try:
        from datasets import load_dataset  # type: ignore

        for sp in ("train", "validation"):
            ds = list(load_dataset("google-research-datasets/mbpp", "full", split=sp, token=os.environ.get("HF_TOKEN")))
            for r in ds:
                tid = int(r["task_id"])
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                if tid in sanitized_by_tid:
                    sr = sanitized_by_tid[tid]
                    raw_rows.append(
                        {
                            "task_id": tid,
                            "description": str(sr.get("prompt") or r.get("text") or "").strip(),
                            "code": str(sr.get("code") or r.get("code") or ""),
                            "test_list": list(sr.get("test_list") or r.get("test_list") or []),
                            "test_setup": "\n".join(sr.get("test_imports") or []) or str(r.get("test_setup_code") or ""),
                            "source": f"mbpp:sanitized+{sp}",
                        }
                    )
                else:
                    raw_rows.append(
                        {
                            "task_id": tid,
                            "description": str(r.get("text") or "").strip(),
                            "code": str(r.get("code") or ""),
                            "test_list": list(r.get("test_list") or []),
                            "test_setup": str(r.get("test_setup_code") or ""),
                            "source": f"mbpp:full:{sp}",
                        }
                    )
    except Exception:
        # If full failed but sanitized loaded, still use sanitized
        for tid, sr in sanitized_by_tid.items():
            raw_rows.append(
                {
                    "task_id": tid,
                    "description": str(sr.get("prompt") or "").strip(),
                    "code": str(sr.get("code") or ""),
                    "test_list": list(sr.get("test_list") or []),
                    "test_setup": "\n".join(sr.get("test_imports") or []),
                    "source": "mbpp:sanitized:train",
                }
            )

    rng.shuffle(raw_rows)
    for r in raw_rows:
        if len(out) >= n_code:
            break
        if not r["description"] or not r["test_list"]:
            continue
        entry_name, sig = extract_mbpp_signature(r)
        if not entry_name and not sig:
            continue
        prompt = format_mbpp_prompt(r["description"], entry_name, sig, r["test_list"])
        out.append(
            {
                "id": f"code_mbpp_{r['task_id']}",
                "domain": "code",
                "prompt": prompt,
                "meta": {
                    "source": r["source"],
                    "task_id": r["task_id"],
                    "entry_point": entry_name,
                    "signature": sig,
                    "test_list": r["test_list"],
                    "test_setup": r["test_setup"],
                },
                "enable_thinking": True,
            }
        )

    if len(out) < n_code:
        out.extend(_generate_synthetic_code_items(n_code - len(out), rng, start_idx=len(out)))

    return out[:n_code]


# =============================================================================
# 6. Public Pool Builder, Rollout Scorer & Parallel Group Scorer
# =============================================================================


def build_s3_prompt_pool(
    n_if: int = 400,
    n_math: int = 600,
    n_code: int = 400,
    seed: int = 42,
    exclude_ifbench_test: bool = True,
) -> List[Dict[str, Any]]:
    """Build deterministic multi-domain S3 verifiable RL prompt pool.

    Returns a shuffled list of dicts, each with exact schema:
        `{"id": str, "domain": "if"|"math"|"code", "prompt": str, "meta": dict, "enable_thinking": bool}`

    Guarantees:
      - IF domain is strictly disjoint from held-out `allenai/IFBench_test` when `exclude_ifbench_test=True`.
      - IF domain is balanced 50% `enable_thinking=False` and 50% `enable_thinking=True`.
      - MATH and CODE domains use train/validation splits only (zero overlap with MATH-500 or HumanEval+).
    """
    rng = random.Random(int(seed))
    blocklist = load_ifbench_test_blocklist() if exclude_ifbench_test else (set(), set(), [])

    # IF pool: ~40% filtered google/IFEval + ~60% programmatic multi-constraint IF (100% programmatic offline)
    if_items: List[Dict[str, Any]] = []
    if n_if > 0:
        n_ifeval_target = min(int(n_if * 0.40), n_if)
        ifeval_items = _load_filtered_ifeval_items(n_ifeval_target, rng, blocklist)
        if_items.extend(ifeval_items)
        rem_if = n_if - len(if_items)
        if rem_if > 0:
            if_items.extend(_generate_programmatic_if_items(rem_if, rng, blocklist, start_idx=0))
        # Guarantee exact 50/50 No-Think / Think balance across the IF pool
        for idx, it in enumerate(if_items):
            it["enable_thinking"] = (idx % 2 == 1)

    math_items = _build_math_pool(n_math, rng)
    code_items = _build_code_pool(n_code, rng)

    pool = if_items + math_items + code_items
    rng.shuffle(pool)
    return pool


def score_rollout(
    item: Dict[str, Any],
    raw_text: str,
    completion_tokens: int,
    l_max: int = 2048,
    l_cache: int = 512,
    overlong_lambda: float = 0.5,
) -> Dict[str, Any]:
    """Score a single rollout with domain verifier, DAPO soft overlong shaping, and DRE editing.

    Returns exact dict:
        `{"raw_reward": float, "shaped_reward": float, "passed": bool, "clean_text": str,
          "dre_edited_text": Optional[str], "dre_saved_tokens": int, "reason": str}`
    """
    domain = str(item.get("domain") or "").lower()
    meta = item.get("meta") or {}

    _, _, clean_text, unclosed = split_thinking(raw_text or "")

    passed = False
    raw_reward = 0.0
    reason = "fail"

    if unclosed and not clean_text:
        passed = False
        raw_reward = 0.0
        reason = "unclosed_think"
    elif domain == "if":
        constraints = meta.get("constraints") or []
        if_meta = meta
        if meta.get("checker") == "ifbench" and "prompt" not in meta:
            if_meta = {**meta, "prompt": str(item.get("prompt") or "")}
        all_ok, frac, failed = check_if_constraints(clean_text, constraints, meta=if_meta)
        passed = bool(all_ok)
        if meta.get("partial_credit", False):
            raw_reward = float(frac)
        else:
            raw_reward = 1.0 if passed else 0.0
        reason = "pass" if passed else f"if_fail({frac:.2f}):{';'.join(failed[:3])}"
    elif domain == "math":
        pred = extract_math_answer(clean_text)
        gold = str(meta.get("gold") or "")
        ok, detail = verify_math_answer(pred, gold)
        passed = bool(ok)
        raw_reward = 1.0 if passed else 0.0
        reason = f"math_{detail}"
    elif domain == "code":
        test_list = meta.get("test_list") or []
        test_setup = str(meta.get("test_setup") or "")
        timeout = float(meta.get("timeout", 5.0))
        ok, detail = verify_code_solution(clean_text, test_list, test_setup=test_setup, timeout=timeout)
        passed = bool(ok)
        raw_reward = 1.0 if passed else 0.0
        reason = f"code_{detail}"
    else:
        reason = f"unknown_domain:{domain}"

    # DAPO Soft Overlong Reward Shaping (arXiv:2503.14476)
    excess = max(0, int(completion_tokens) - (int(l_max) - int(l_cache)))
    r_len = -float(overlong_lambda) * (excess / max(1, int(l_cache)))
    r_len = max(-float(overlong_lambda), min(0.0, r_len))
    shaped_reward = float(raw_reward) + r_len

    # Dynamic Rollout Editing (DRE, arXiv:2606.17890)
    dre_edited_text, dre_saved_tokens = apply_dre_think_edit(
        raw_text or "",
        domain=domain,
        passed=passed,
    )

    return {
        "raw_reward": float(raw_reward),
        "shaped_reward": float(shaped_reward),
        "passed": bool(passed),
        "clean_text": clean_text,
        "dre_edited_text": dre_edited_text,
        "dre_saved_tokens": int(dre_saved_tokens),
        "reason": reason,
    }


def _score_worker_tuple(
    args: Tuple[Dict[str, Any], str, int, int, int, float]
) -> Dict[str, Any]:
    item, raw_text, completion_tokens, l_max, l_cache, overlong_lambda = args
    return score_rollout(
        item=item,
        raw_text=raw_text,
        completion_tokens=completion_tokens,
        l_max=l_max,
        l_cache=l_cache,
        overlong_lambda=overlong_lambda,
    )


def score_group_parallel(
    items_and_rollouts: List[Tuple[Dict[str, Any], str, int]],
    l_max: int = 2048,
    l_cache: int = 512,
    overlong_lambda: float = 0.5,
    max_workers: int = 16,
) -> List[Dict[str, Any]]:
    """Verify a batch of rollouts in parallel, strictly preserving input order.

    Uses `ProcessPoolExecutor` on POSIX for larger batches (falling back to `ThreadPoolExecutor`
    if multiprocessing is unavailable/unpicklable) and `ThreadPoolExecutor` on Windows where code
    tests already execute in isolated OS subprocesses without Windows process-spawn overhead.
    """
    n = len(items_and_rollouts)
    if n == 0:
        return []
    if n == 1 or max_workers <= 1:
        return [
            score_rollout(it, txt, ntok, l_max=l_max, l_cache=l_cache, overlong_lambda=overlong_lambda)
            for (it, txt, ntok) in items_and_rollouts
        ]

    workers = min(int(max_workers), n)
    payloads = [
        (it, txt, ntok, l_max, l_cache, overlong_lambda)
        for (it, txt, ntok) in items_and_rollouts
    ]

    # On Linux/Colab, ProcessPoolExecutor parallelizes CPU-bound SymPy/regex/IF grading across cores;
    # on Windows, ThreadPoolExecutor avoids 16x Python spawn overhead while code runs in subprocesses.
    if os.name != "nt" and n > 8:
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                return list(ex.map(_score_worker_tuple, payloads))
        except Exception:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_score_worker_tuple, payloads))


__all__ = [
    "apply_dre_think_edit",
    "build_s3_prompt_pool",
    "check_if_constraints",
    "extract_boxed",
    "extract_math_answer",
    "extract_mbpp_signature",
    "extract_python_code",
    "format_mbpp_prompt",
    "is_prompt_overlapping_ifbench",
    "load_ifbench_test_blocklist",
    "score_group_parallel",
    "score_rollout",
    "split_thinking",
    "strip_thinking",
    "verify_code_solution",
    "verify_math_answer",
]
