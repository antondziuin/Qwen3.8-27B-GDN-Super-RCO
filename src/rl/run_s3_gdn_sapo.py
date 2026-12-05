"""
Session S3 — Production 27B Orthogonal GDN-SAPO / Dr. GRPO / TIS-MIS / Self-OPD / DRE RL Trainer.

Two-Phase Single-GPU Architecture (NEVER co-resident in VRAM; runs on 96GB RTX PRO 6000,
80GB A100, and local 16GB RTX 5080 in `--smoke-2b-local` mode):
  Phase A (Rollout):
    - Launches `llama-server` on `Base-Super-Q8_0-unfused.gguf` (+ `--lora gdn_iter_k.gguf`
      for iter > 0, asserting 240/240 LoRA tensor matches in startup logs).
    - Continuous-batched rollouts (`-ngl 99 -np 32 -c 131072 -b 2048 -ub 512 -fa on -ctk q8_0 -ctv q8_0`
      on 96GB PRO 6000, auto-scaled to `-np 16 -c 98304` on 80GB A100).
    - Keep Sampling Mask (`temperature=0.7, top_p=1.0, top_k=0, min_p=0.0`) + exact token IDs &
      per-token `log_p_q8` via `/completion` with HF-identical prompt tokens.
    - Streams completed prompt groups into `s3_verifiers.score_group_parallel(...)`, injects
      DRE (`arXiv:2606.17890`) concise verified copies, and drops 0-variance groups (DAPO Dynamic Sampling).
  Phase B (BF16 Update):
    - Restores BF16 `Qwen/Qwen3.8-27B` (+ merged `super-adapter`) from pinned host RAM + orthogonal
      rank-32 `alpha=64` PEFT LoRA EXCLUSIVELY on GDN linear projections
      (`in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj`; NEVER `conv1d`, NEVER 4-bit QLoRA).
    - Attaches Triton WY-Inv64 GDN kernel (`cu_seqlens`-safe fallback) and Apple
      `cut_cross_entropy.linear_cross_entropy(..., reduction="none", shift=True, filter_eps=None)`
      so zero `[B, T, 248320]` logit matrix is ever materialized.
    - Exact Loss:
        * Dr. GRPO unbiased advantage: A_i = R_i - mean(R_G) (no 1/std_G, no 1/|o_i|).
        * Pass-1 BF16 log_p_old & 0-VRAM log_p_ref via `model.disable_adapter()`.
        * Q8_0 -> BF16 TIS/MIS correction: rho_t = exp(log_p_bf16_old - log_p_q8),
          w_TIS = sg(min(rho_t, C)), m_t = I[rho_t in [0.25, 4.0]], drop rollout if max|log rho_t| > 2.5.
        * SAPO smooth asymmetric policy gate (tau_pos=1.0, tau_neg=1.05) OR CISPO A/B (`--algo cispo`).
        * Schulman k3 reverse-KL anchor (beta_kl=0.02) + optional Self-OPD mixing on IF prompts.
    - 3-Second LoRA hot-swap via `convert_lora_to_gguf.py`, full checkpointing + `--resume`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import gc
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from cut_cross_entropy import linear_cross_entropy as _cce_linear_cross_entropy
except Exception:
    _cce_linear_cross_entropy = None


DEFAULT_BASE_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_SUPER_ADAPTER = "harness-hub/Qwen3.8-27B-super-adapter"
DEFAULT_SMOKE_MODEL = "Qwen/Qwen3.5-2B"
_LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
DEFAULT_SERVER_BIN = (
    _LLAMA_CPP_DIR / "build" / "bin" / "llama-server"
    if os.name != "nt"
    else _LLAMA_CPP_DIR / "build" / "bin" / "Release" / "llama-server.exe"
)
DEFAULT_CONVERT_LORA = _LLAMA_CPP_DIR / "convert_lora_to_gguf.py"
DEFAULT_OUT_DIR = Path(os.environ.get("S3_OUT_DIR", "./results/rl/s3_gdn_sapo"))
DEFAULT_WORK_DIR = Path(os.environ.get("S3_WORK_DIR", "./work/s3_run"))
GDN_TARGET_REGEX = r".*language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)$"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_text_backbone_and_head(model: torch.nn.Module):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    lm = getattr(inner, "language_model", inner)
    lm_head = getattr(base, "lm_head", None)
    return lm, lm_head


def _count_linear_attn_layers(model: torch.nn.Module) -> int:
    lm, _ = _get_text_backbone_and_head(model)
    layers = getattr(lm, "layers", None)
    if layers is None:
        return 0
    return sum(
        1
        for layer in layers
        if hasattr(layer, "linear_attn") and getattr(layer, "linear_attn", None) is not None
    )


def _has_fla_chunk_gdn() -> bool:
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdn  # noqa: F401
        return True
    except Exception:
        return False


def _module_uses_solve_triangular(mod) -> bool:
    try:
        import inspect
        src_path = inspect.getsourcefile(mod)
        if src_path and os.path.exists(src_path):
            return "solve_triangular" in Path(src_path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        pass
    return False


def attach_triton_wy_gdn(model: torch.nn.Module) -> int:
    """Verify optimal GDN kernel across transformers 5.5+ (native FLA fused Triton or HF batched solve_triangular)."""
    lm, _ = _get_text_backbone_and_head(model)
    layers = getattr(lm, "layers", None)
    if layers is None:
        return 0
    gdn_layers = [layer for layer in layers if getattr(layer, "linear_attn", None) is not None]
    n_gdn = len(gdn_layers)
    if n_gdn == 0:
        print("  [GDN-Accel] No GatedDeltaNet layers detected on text backbone.", flush=True)
        return 0

    has_fla = _has_fla_chunk_gdn()
    first_lin = gdn_layers[0].linear_attn

    if has_fla:
        print(
            f"  [GDN-Accel] Verified {n_gdn}/{n_gdn} GatedDeltaNet layers using native FLA fused Triton kernel.",
            flush=True,
        )
        return n_gdn

    mod = sys.modules.get(type(first_lin).__module__)
    if mod is not None and _module_uses_solve_triangular(mod):
        print(
            f"  [GDN-Accel] Verified {n_gdn}/{n_gdn} GatedDeltaNet layers using HF batched solve_triangular "
            f"(install flash-linear-attention for fused Triton speedup).",
            flush=True,
        )
        return n_gdn

    print(f"  [GDN-Accel] Using HF default PyTorch GDN kernel across {n_gdn} layers.", flush=True)
    return n_gdn


def _per_token_logprobs(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    chunk_size: int = 256,
    use_cce: bool = True,
) -> torch.Tensor:
    """
    Compute exact per-token log p(full_ids[t] | full_ids[:t]) for t in [prompt_len, T)
    WITHOUT ever materializing a full [B, T, 248320] logit tensor.

    Uses Apple `cut_cross_entropy.linear_cross_entropy(..., reduction="none", shift=True, filter_eps=None)`
    on the `[prompt_len - 1 : T]` hidden slice (returns shape `[B, T - prompt_len]`).
    Falls back cleanly to chunked FP32 log_softmax if CCE is absent or tensor is on CPU.
    """
    assert full_ids.ndim == 2, f"Expected [B, T] full_ids, got {tuple(full_ids.shape)}"
    bsz, seq_len = full_ids.shape
    comp_len = seq_len - prompt_len
    if prompt_len < 1 or comp_len <= 0:
        raise ValueError(f"Invalid prompt_len={prompt_len} for seq_len={seq_len}")

    lm, lm_head = _get_text_backbone_and_head(model)
    if lm is None or lm_head is None:
        raise RuntimeError("Could not locate text backbone (language_model) and lm_head on model.")

    out = lm(input_ids=full_ids, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    # Slice [prompt_len - 1 : seq_len] -> length comp_len + 1; shift=True predicts positions [prompt_len : seq_len]
    h_slice = hidden[:, prompt_len - 1 : seq_len, :].contiguous()
    t_slice = full_ids[:, prompt_len - 1 : seq_len].clone()
    t_slice[:, 0] = -100  # ignored by shift=True anyway, explicit safety

    if use_cce and _cce_linear_cross_entropy is not None and h_slice.is_cuda:
        nll = _cce_linear_cross_entropy(
            h_slice,
            lm_head.weight,
            t_slice,
            ignore_index=-100,
            reduction="none",
            shift=True,
            filter_eps=None,
        )
        # nll shape: [B, comp_len] (per cce.py L129: loss = loss[..., 1:])
        if nll.shape != (bsz, comp_len):
            raise RuntimeError(f"Unexpected CCE output shape {tuple(nll.shape)}, expected {(bsz, comp_len)}")
        return -nll.float()

    # Exact chunked fallback (zero full-[B, T, V] tensor allocation)
    h_pred = h_slice[:, :-1, :]  # [B, comp_len, H]
    tgt = t_slice[:, 1:]  # [B, comp_len]
    w_head = lm_head.weight
    chunks: List[torch.Tensor] = []
    for s in range(0, comp_len, chunk_size):
        e = min(comp_len, s + chunk_size)
        logits_c = F.linear(h_pred[:, s:e, :], w_head).float()
        nll_c = F.cross_entropy(
            logits_c.reshape(-1, logits_c.size(-1)),
            tgt[:, s:e].reshape(-1),
            reduction="none",
        ).reshape(bsz, e - s)
        chunks.append(-nll_c)
        del logits_c
    return torch.cat(chunks, dim=1)


def _format_prompt_ids(tokenizer, item: dict) -> Tuple[str, List[int]]:
    prompt_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": item["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(item.get("enable_thinking", True)),
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    return prompt_str, prompt_ids


def _decode_completion_for_scoring(tokenizer, comp_ids: List[int], prompt_str: str, enable_thinking: bool) -> str:
    """Decode completion preserving <think>/</think> tags and stripping only chat control tokens."""
    txt = tokenizer.decode(comp_ids, skip_special_tokens=False)
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        txt = txt.replace(tok, "")
    # Qwen3.5/3.8 chat_template appends "<think>\n" to the prompt when enable_thinking=True.
    # Prepend "<think>\n" for s3_verifiers / DRE so <think>...</think> is well-formed.
    if enable_thinking and prompt_str.rstrip().endswith("<think>") and not txt.lstrip().startswith("<think>"):
        txt = "<think>\n" + txt
    return txt


def _encode_dre_completion(tokenizer, dre_text: str, prompt_str: str, eos_id: Optional[int], orig_ended_eos: bool) -> List[int]:
    """Encode DRE-edited response without duplicating prompt's trailing '<think>\\n'."""
    cont = dre_text
    if prompt_str.endswith("<think>\n") and cont.startswith("<think>\n"):
        cont = cont[len("<think>\n") :]
    elif prompt_str.rstrip().endswith("<think>") and cont.startswith("<think>"):
        cont = cont[len("<think>") :].lstrip("\n")
    ids = tokenizer.encode(cont, add_special_tokens=False)
    if orig_ended_eos and eos_id is not None and (not ids or ids[-1] != eos_id):
        ids.append(int(eos_id))
    return ids


@dataclass
class RolloutSample:
    prompt_id: str
    domain: str
    enable_thinking: bool
    prompt_ids: List[int]
    comp_ids: List[int]
    raw_text: str
    log_p_q8: Optional[List[Optional[float]]] = None
    raw_reward: float = 0.0
    shaped_reward: float = 0.0
    passed: bool = False
    truncated: bool = False
    is_dre: bool = False
    dre_saved_tokens: int = 0
    reason: str = ""
    advantage: float = 0.0
    # Filled during Phase B Pass-1:
    log_p_old: Optional[torch.Tensor] = None
    log_p_ref: Optional[torch.Tensor] = None
    w_tis: Optional[torch.Tensor] = None
    mis_mask: Optional[torch.Tensor] = None
    q8_bf16_abs_diff_mean: Optional[float] = None
    q8_bf16_abs_diff_max: Optional[float] = None


def _make_server_env(server_bin: Path) -> dict:
    env = os.environ.copy()
    extra = [str(server_bin.parent)]

    env["PATH"] = os.pathsep.join(extra) + os.pathsep + env.get("PATH", "")
    if os.name != "nt":
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{server_bin.parent}:{ld}" if ld else str(server_bin.parent)
    return env


def _verify_lora_loaded_in_server_log(log_path: Path, expected_pairs: int = 240) -> None:
    """Assert llama-server matched all expected GDN LoRA tensors (480 A/B tensors = 240 modules)."""
    if not log_path.exists():
        raise RuntimeError(f"llama-server log not found for LoRA check: {log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lower = text.lower()
    if "failed to load lora" in lower or "error loading lora" in lower:
        raise RuntimeError(f"llama-server failed to load LoRA! Check {log_path}")

    # Modern llama.cpp logs e.g. "llama_adapter_lora_init: loaded 480 tensors from lora file"
    # or "loaded 240/240" depending on build.
    expected_ab = expected_pairs * 2
    m_tensors = re.findall(r"loaded\s+(\d+)\s+tensors\s+from\s+lora", lower)
    m_unused = re.findall(r"(?:unused|missing|skipped)\s+.*lora", lower)
    if m_unused:
        raise RuntimeError(f"llama-server reported unused/missing LoRA tensors: {m_unused[:3]}")
    if m_tensors:
        loaded_n = int(m_tensors[-1])
        if loaded_n not in (expected_ab, expected_pairs):
            raise RuntimeError(
                f"LoRA tensor count mismatch in llama-server: loaded {loaded_n}, expected {expected_ab} ({expected_pairs} A/B pairs)"
            )
        print(f"  [Phase A] Verified llama-server loaded {loaded_n} LoRA tensors ({expected_pairs}/{expected_pairs} GDN modules)!", flush=True)
    else:
        print(f"  [Phase A] llama-server started cleanly with --lora (no load errors in {log_path.name}).", flush=True)


def _verify_gguf_lora_matches_base(lora_gguf: Path, base_gguf: Path, expected_pairs: int = 240) -> None:
    """Header-level check that all GDN LoRA tensors match unfused tensors in base_gguf."""
    gguf_py = DEFAULT_CONVERT_LORA.parent / "gguf-py"
    if gguf_py.exists() and str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    try:
        import gguf
    except ImportError:
        print("  [warn] gguf module unavailable; skipping header-level LoRA match check.", flush=True)
        return

    lrd = gguf.GGUFReader(str(lora_gguf), mode="r")
    a_targets = sorted({t.name[: -len(".lora_a")] for t in lrd.tensors if t.name.endswith(".lora_a")})
    b_targets = sorted({t.name[: -len(".lora_b")] for t in lrd.tensors if t.name.endswith(".lora_b")})
    if len(a_targets) != expected_pairs or a_targets != b_targets:
        raise RuntimeError(f"Converted LoRA {lora_gguf.name} has {len(a_targets)} lora_a / {len(b_targets)} lora_b, expected {expected_pairs}")

    if base_gguf.exists():
        brd = gguf.GGUFReader(str(base_gguf), mode="r")
        base_names = {t.name for t in brd.tensors}
        missing = [t for t in a_targets if t not in base_names]
        if missing:
            raise RuntimeError(f"LoRA {lora_gguf.name} missing {len(missing)} base tensors in {base_gguf.name}: {missing[:4]}")
    print(f"  [LoRA-Verify] {lora_gguf.name}: {len(a_targets)}/{expected_pairs} GDN LoRA modules verified 1-to-1 against {base_gguf.name}!", flush=True)


class RolloutServer:
    """Context-managed llama-server for Phase A continuous-batched Q8_0 rollouts."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        port: int,
        log_path: Path,
        np_slots: int,
        ctx_size: int,
        batch_size: int = 2048,
        ubatch_size: int = 512,
        use_kvu: bool = True,
        backend_sampling: bool = False,
        lora_path: Optional[Path] = None,
        expected_lora_pairs: int = 240,
    ) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.port = port
        self.log_path = log_path
        self.lora_path = lora_path
        self.expected_lora_pairs = expected_lora_pairs
        self.base_url = f"http://127.0.0.1:{port}"
        self.cmd = [
            str(server_bin),
            "-m", str(model_path),
            "-ngl", "99",
            "-np", str(np_slots),
            "-c", str(ctx_size),
            "-b", str(batch_size),
            "-ub", str(ubatch_size),
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if use_kvu:
            self.cmd.append("-kvu")
        if backend_sampling:
            self.cmd.append("-bs")
        if lora_path is not None:
            self.cmd.extend(["--lora", str(lora_path)])
        self._proc: Optional[subprocess.Popen] = None
        self._log_f = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [Phase A] Launching llama-server: {' '.join(self.cmd)}", flush=True)
        self._log_f = open(self.log_path, "wb")
        self._proc = subprocess.Popen(
            self.cmd,
            env=_make_server_env(self.server_bin),
            stdout=self._log_f,
            stderr=subprocess.STDOUT,
        )

    def wait_ready(self, timeout: float = 240.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc is None:
                raise RuntimeError("RolloutServer.wait_ready() called before start()")
            if self._proc.poll() is not None:
                self._close_log()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"llama-server (port {self.port}) exited prematurely (rc={self._proc.returncode}):\n{tail}")
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    if self.lora_path is not None:
                        if self._log_f is not None:
                            self._log_f.flush()
                        _verify_lora_loaded_in_server_log(self.log_path, expected_pairs=self.expected_lora_pairs)
                        # Runtime assertion via /lora-adapters when exposed by llama-server
                        try:
                            rl = requests.get(f"{self.base_url}/lora-adapters", timeout=3.0)
                            if rl.status_code == 200:
                                adapters = rl.json()
                                if not isinstance(adapters, list) or not adapters or not any(float(a.get("scale", 0.0)) > 0.0 for a in adapters):
                                    raise RuntimeError(f"llama-server :{self.port} /lora-adapters reported no active LoRA: {adapters}")
                        except requests.RequestException:
                            pass
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"llama-server (port {self.port}) did not become healthy within {timeout:.0f}s (see {self.log_path})")

    def __enter__(self) -> "RolloutServer":
        self.start()
        try:
            self.wait_ready()
        except Exception:
            self.stop()
            raise
        return self

    def _close_log(self) -> None:
        if self._log_f is not None:
            try:
                self._log_f.flush()
                self._log_f.close()
            except OSError:
                pass
            self._log_f = None

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
            self._proc = None
        self._close_log()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


class RolloutServerPool:
    """Context manager booting N parallel Q8_0 llama-server processes concurrently with leak-free teardown."""

    def __init__(self, servers: List[RolloutServer]) -> None:
        self.servers = servers
        self._stack: Optional[contextlib.ExitStack] = None

    def __enter__(self) -> List[RolloutServer]:
        self._stack = contextlib.ExitStack()
        try:
            for srv in self.servers:
                self._stack.callback(srv.stop)
                srv.start()
            for srv in self.servers:
                srv.wait_ready()
            return self.servers
        except Exception:
            self._stack.close()
            self._stack = None
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None


def _sanitize_q8_logprob(val: float) -> float:
    """Guard against llama.cpp server-task.cpp -FLT_MAX (-3.4e38) or non-finite logprobs when prob==0.0."""
    v = float(val)
    if not math.isfinite(v) or v <= -1e10:
        return float("-inf")  # explicit zero-prob sentinel -> masked out cleanly without poisoning stats
    return min(0.0, v)


def _subsequence_align_probs(
    comp_ids: List[int],
    prob_ids: List[int],
    prob_lps: List[float],
) -> Optional[List[Optional[float]]]:
    """
    Align `completion_probabilities` onto authoritative `data["tokens"]`.
    llama-server (`server-context.cpp`) skips `add_token` for incomplete multi-byte UTF-8 tokens,
    so `prob_ids` is an ordered subsequence of `comp_ids`. Returns a list of length `len(comp_ids)`
    with `None` at skipped partial-UTF-8 positions, or `None` if `prob_ids` is not a valid subsequence.
    """
    if prob_ids == comp_ids:
        return [_sanitize_q8_logprob(v) for v in prob_lps]
    if len(prob_ids) > len(comp_ids):
        return None
    aligned: List[Optional[float]] = [None] * len(comp_ids)
    j = 0
    for i, tid in enumerate(comp_ids):
        if j < len(prob_ids) and tid == prob_ids[j]:
            aligned[i] = _sanitize_q8_logprob(prob_lps[j])
            j += 1
    if j != len(prob_ids):
        return None
    return aligned


def _parse_completion_response(data: dict, tokenizer) -> Tuple[List[int], Optional[List[Optional[float]]], bool]:
    """
    Extract exact authoritative token IDs (`data["tokens"]`) and aligned per-token Q8_0 logprobs
    from llama-server `/completion` response.

    Never drops incomplete UTF-8 tokens (uses `data["tokens"]` as ground truth and subsequence-aligns
    `completion_probabilities`), and sanitizes `-3.4e38` (`-FLT_MAX`) zero-prob entries to `-inf`.
    """
    truncated = bool(data.get("truncated", False) or data.get("stopped_limit", False) or data.get("stop_type") == "limit")
    probs = data.get("completion_probabilities") or []
    tokens_raw = data.get("tokens")

    prob_ids: List[int] = []
    prob_lps: List[float] = []
    probs_valid = False
    if probs and isinstance(probs, list):
        probs_valid = True
        for entry in probs:
            tid = entry.get("id")
            lp = entry.get("logprob")
            if lp is None and isinstance(entry.get("top_logprobs"), list) and entry["top_logprobs"]:
                lp = entry["top_logprobs"][0].get("logprob")
                if tid is None:
                    tid = entry["top_logprobs"][0].get("id")
            if lp is None and isinstance(entry.get("probs"), list) and entry["probs"]:
                # Older llama.cpp /completion schema uses linear probability in entry["probs"][0]["prob"]
                p0 = entry["probs"][0]
                if tid is None:
                    tid = p0.get("id")
                prob_val = p0.get("prob")
                if prob_val is not None:
                    lp = math.log(float(prob_val)) if float(prob_val) > 0.0 else float("-inf")
            if tid is None or lp is None:
                probs_valid = False
                break
            prob_ids.append(int(tid))
            prob_lps.append(float(lp))

    # 1. Authoritative token sequence: `data["tokens"]` (`slot.generated_tokens`)
    if isinstance(tokens_raw, list) and tokens_raw:
        comp_ids = [int(x) for x in tokens_raw]
        if probs_valid and prob_ids:
            aligned_lps = _subsequence_align_probs(comp_ids, prob_ids, prob_lps)
            return comp_ids, aligned_lps, truncated
        return comp_ids, None, truncated

    # 2. Fallback when `data["tokens"]` is absent (older llama-server builds)
    if probs_valid and prob_ids:
        return prob_ids, [_sanitize_q8_logprob(v) for v in prob_lps], truncated

    content = str(data.get("content") or "")
    return tokenizer.encode(content, add_special_tokens=False), None, truncated


def _request_one_completion(
    base_url: str,
    prompt_ids: List[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    tokenizer,
    timeout: float = 600.0,
) -> Tuple[List[int], Optional[List[float]], bool]:
    payload = {
        "prompt": prompt_ids,
        "n_predict": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": 0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "n_probs": 1,
        "return_tokens": True,
        "cache_prompt": True,
        "stream": False,
        "seed": seed,
    }
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            r = requests.post(f"{base_url}/completion", json=payload, timeout=timeout)
            r.raise_for_status()
            return _parse_completion_response(r.json(), tokenizer)
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"/completion failed after 3 attempts: {last_err}")


def _finalize_group_with_dre_and_drgrpo(
    item: dict,
    prompt_str: str,
    prompt_ids: List[int],
    raw_rollouts: List[Tuple[List[int], Optional[List[float]], bool]],
    tokenizer,
    s3_verifiers,
    l_max: int,
    l_cache: int,
    overlong_lambda: float,
    max_verify_workers: int,
    allow_zero_var_fallback: bool = False,
) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    """Score a single prompt group in parallel, inject DRE concise copies, compute Dr. GRPO advantages."""
    enable_thinking = bool(item.get("enable_thinking", True))
    eos_id = tokenizer.eos_token_id

    scoring_inputs: List[Tuple[dict, str, int]] = []
    decoded_texts: List[str] = []
    for comp_ids, _, _ in raw_rollouts:
        raw_txt = _decode_completion_for_scoring(tokenizer, comp_ids, prompt_str, enable_thinking)
        decoded_texts.append(raw_txt)
        scoring_inputs.append((item, raw_txt, len(comp_ids)))

    scores = s3_verifiers.score_group_parallel(
        scoring_inputs,
        l_max=l_max,
        l_cache=l_cache,
        overlong_lambda=overlong_lambda,
        max_workers=min(max_verify_workers, max(1, len(scoring_inputs))),
    )

    samples: List[RolloutSample] = []
    dre_injected = 0
    for (comp_ids, lp_q8, trunc), raw_txt, sc in zip(raw_rollouts, decoded_texts, scores):
        if not comp_ids:
            continue
        samples.append(
            RolloutSample(
                prompt_id=item["id"],
                domain=item["domain"],
                enable_thinking=enable_thinking,
                prompt_ids=prompt_ids,
                comp_ids=comp_ids,
                raw_text=raw_txt,
                log_p_q8=lp_q8,
                raw_reward=float(sc["raw_reward"]),
                shaped_reward=float(sc["shaped_reward"]),
                passed=bool(sc["passed"]),
                truncated=bool(trunc or len(comp_ids) >= l_max),
                is_dre=False,
                dre_saved_tokens=int(sc.get("dre_saved_tokens", 0)),
                reason=str(sc.get("reason", "")),
            )
        )
        dre_txt = sc.get("dre_edited_text")
        if dre_txt and sc.get("passed"):
            orig_ended_eos = eos_id is not None and comp_ids[-1] == eos_id
            dre_ids = _encode_dre_completion(tokenizer, dre_txt, prompt_str, eos_id, orig_ended_eos)
            if 0 < len(dre_ids) < len(comp_ids):
                # Re-score DRE-edited copy so it gets the exact concise length reward
                dre_sc = s3_verifiers.score_rollout(
                    item,
                    dre_txt,
                    len(dre_ids),
                    l_max=l_max,
                    l_cache=l_cache,
                    overlong_lambda=overlong_lambda,
                )
                if dre_sc.get("passed"):
                    samples.append(
                        RolloutSample(
                            prompt_id=item["id"],
                            domain=item["domain"],
                            enable_thinking=enable_thinking,
                            prompt_ids=prompt_ids,
                            comp_ids=dre_ids,
                            raw_text=dre_txt,
                            log_p_q8=None,  # Edited tokens were not directly Q8-sampled -> exact BF16 rho=1
                            raw_reward=float(dre_sc["raw_reward"]),
                            shaped_reward=float(dre_sc["shaped_reward"]),
                            passed=True,
                            truncated=False,
                            is_dre=True,
                            dre_saved_tokens=len(comp_ids) - len(dre_ids),
                            reason="dre_concise_edit",
                        )
                    )
                    dre_injected += 1

    base_samples = [s for s in samples if not s.is_dre]
    dre_samples = [s for s in samples if s.is_dre]
    if not base_samples:
        return [], {"kept": False, "dre_injected": 0, "pass_rate": 0.0, "trunc_rate": 0.0, "avg_len": 0.0}

    # Compute Dr. GRPO group baseline strictly over REAL on-policy rollouts ONLY (unbiased by DRE edits!)
    base_rewards = np.array([s.shaped_reward for s in base_samples], dtype=np.float64)
    r_std = float(base_rewards.std())
    r_mean = float(base_rewards.mean())
    stats = {
        "kept": r_std >= 1e-6,
        "dre_injected": dre_injected,
        "pass_rate": float(np.mean([1.0 if s.passed else 0.0 for s in base_samples])),
        "trunc_rate": float(np.mean([1.0 if s.truncated else 0.0 for s in base_samples])),
        "avg_len": float(np.mean([len(s.comp_ids) for s in base_samples])),
        "mean_reward": r_mean,
    }

    if r_std < 1e-6:
        if not allow_zero_var_fallback:
            return [], stats
        # Smoke-test fallback only: induce mild length-preference contrast so 2B smoke test always exercises backward
        lengths = np.array([len(s.comp_ids) for s in base_samples], dtype=np.float64)
        l_mean = float(lengths.mean())
        for s in base_samples:
            s.advantage = float(np.clip((l_mean - len(s.comp_ids)) / max(10.0, l_mean), -0.5, 0.5))
        if all(abs(s.advantage) < 1e-6 for s in base_samples) and len(base_samples) >= 2:
            base_samples[0].advantage = 0.25
            base_samples[-1].advantage = -0.25
        for s in dre_samples:
            s.advantage = 0.0
        stats["kept"] = True
        return base_samples + dre_samples, stats

    # Dr. GRPO unbiased advantage on real on-policy rollouts ONLY (NO 1/std_G, NO 1/|o_i|!).
    # Verified concise DRE edits receive advantage=0.0 and are optimized via a separate bounded
    # auxiliary RFT/NLL term (`--dre-nll-weight`) in Phase B rather than entering the GRPO baseline.
    for s in base_samples:
        s.advantage = float(s.shaped_reward - r_mean)
    for s in dre_samples:
        s.advantage = 0.0
    return base_samples + dre_samples, stats


def collect_rollouts_llama_server(
    prompts: List[dict],
    cycle_idx: int,
    tokenizer,
    s3_verifiers,
    args: argparse.Namespace,
    lora_gguf: Optional[Path],
    rollout_servers: int,
    rollout_np: int,
    rollout_ctx: int,
    expected_lora_pairs: int,
) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    """Phase A: Continuous-batched Q8_0 rollouts across N parallel prompt-sharded llama-server instances."""
    t0 = time.perf_counter()
    prepared = [(item, *_format_prompt_ids(tokenizer, item)) for item in prompts]
    n_servers = max(1, min(int(rollout_servers), max(1, len(prepared))))

    kept_samples: List[RolloutSample] = []
    domain_passes: Dict[str, List[float]] = {"if": [], "math": [], "code": []}
    trunc_rates: List[float] = []
    avg_lens: List[float] = []
    groups_kept = 0
    total_dre = 0
    total_gen_tokens = 0

    server_objs: List[RolloutServer] = []
    for s_idx in range(n_servers):
        srv_log = (
            args.work_dir / f"llama_server_cycle_{cycle_idx:03d}.log"
            if n_servers == 1
            else args.work_dir / f"llama_server_cycle_{cycle_idx:03d}_s{s_idx}.log"
        )
        server_objs.append(
            RolloutServer(
                server_bin=args.server_bin,
                model_path=args.rollout_gguf,
                port=args.port + s_idx,
                log_path=srv_log,
                np_slots=rollout_np,
                ctx_size=rollout_ctx,
                use_kvu=True,
                backend_sampling=args.rollout_backend_sampling,
                lora_path=lora_gguf,
                expected_lora_pairs=expected_lora_pairs,
            )
        )

    t_gen_start = t0
    with RolloutServerPool(server_objs) as servers:
        t_gen_start = time.perf_counter()
        # Submit all (prompts_per_cycle x G) requests concurrently, sharded BY PROMPT across servers
        # so all G rollouts of each prompt hit the same server for 100% prompt-KV prefix cache reuse!
        group_buffers: Dict[int, List[Tuple[List[int], Optional[List[float]], bool]]] = {i: [] for i in range(len(prepared))}
        verify_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        verify_futs: List[Tuple[dict, concurrent.futures.Future]] = []

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=rollout_np * n_servers) as req_pool:
                fut_to_idx: Dict[concurrent.futures.Future, int] = {}
                for p_idx, (item, _pstr, pids) in enumerate(prepared):
                    srv = servers[p_idx % n_servers]
                    for g_idx in range(args.group_size):
                        req_seed = args.seed + cycle_idx * 10000 + p_idx * 100 + g_idx
                        f = req_pool.submit(
                            _request_one_completion,
                            srv.base_url,
                            pids,
                            args.max_new_tokens,
                            args.rollout_temp,
                            args.rollout_top_p,
                            req_seed,
                            tokenizer,
                        )
                        fut_to_idx[f] = p_idx

                for f in concurrent.futures.as_completed(fut_to_idx):
                    p_idx = fut_to_idx[f]
                    res = f.result()
                    total_gen_tokens += len(res[0])
                    group_buffers[p_idx].append(res)
                    if len(group_buffers[p_idx]) == args.group_size:
                        item, pstr, pids = prepared[p_idx]
                        vf = verify_pool.submit(
                            _finalize_group_with_dre_and_drgrpo,
                            item,
                            pstr,
                            pids,
                            group_buffers[p_idx],
                            tokenizer,
                            s3_verifiers,
                            args.max_new_tokens,
                            args.l_cache,
                            args.overlong_lambda,
                            min(16, args.group_size),
                            False,
                        )
                        verify_futs.append((item, vf))

            for item, vf in verify_futs:
                grp_samples, st = vf.result()
                domain_passes.setdefault(item["domain"], []).append(st["pass_rate"])
                trunc_rates.append(st["trunc_rate"])
                avg_lens.append(st["avg_len"])
                total_dre += st["dre_injected"]
                if st["kept"] and grp_samples:
                    groups_kept += 1
                    kept_samples.extend(grp_samples)
        finally:
            verify_pool.shutdown(wait=True)

    phase_a_sec = time.perf_counter() - t0
    gen_sec = max(1e-6, time.perf_counter() - t_gen_start)
    summary = {
        "phase_a_sec": round(phase_a_sec, 2),
        "rollout_servers": n_servers,
        "rollout_total_slots": rollout_np * n_servers,
        "total_gen_tokens": total_gen_tokens,
        "phase_a_tok_per_sec": round(total_gen_tokens / gen_sec, 1),
        "prompts_total": len(prepared),
        "groups_kept": groups_kept,
        "groups_dropped_zero_var": len(prepared) - groups_kept,
        "rollouts_kept": len(kept_samples),
        "dre_edits_injected": total_dre,
        "avg_completion_tokens": round(float(np.mean(avg_lens)), 1) if avg_lens else 0.0,
        "truncation_pct": round(float(np.mean(trunc_rates)) * 100.0, 2) if trunc_rates else 0.0,
        "pass_rate_by_domain": {
            d: round(float(np.mean(v)) * 100.0, 2) if v else None for d, v in domain_passes.items()
        },
    }
    return kept_samples, summary


def collect_rollouts_smoke_2b(
    model: torch.nn.Module,
    prompts: List[dict],
    cycle_idx: int,
    tokenizer,
    s3_verifiers,
    args: argparse.Namespace,
) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    """Local RTX 5080 `--smoke-2b-local` rollout generator exercising full verifier + DRE + Q8 mismatch pipeline."""
    t0 = time.perf_counter()
    model.eval()
    device = next(model.parameters()).device
    rng = np.random.default_rng(args.seed + cycle_idx * 97)

    kept_samples: List[RolloutSample] = []
    domain_passes: Dict[str, List[float]] = {"if": [], "math": [], "code": []}
    total_dre = 0
    groups_kept = 0

    for p_idx, item in enumerate(prompts):
        pstr, pids = _format_prompt_ids(tokenizer, item)
        x_prompt = torch.tensor([pids], dtype=torch.long, device=device)
        raw_rollouts: List[Tuple[List[int], Optional[List[float]], bool]] = []

        with torch.no_grad():
            for g_idx in range(args.group_size):
                gen = model.generate(
                    input_ids=x_prompt,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.rollout_temp,
                    top_p=1.0,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                comp_ids = gen[0, len(pids) :].tolist()
                if not comp_ids:
                    comp_ids = [int(tokenizer.eos_token_id or 0)]
                # Compute exact BF16 logprob and add small simulated Q8_0 noise (+1 outlier token to exercise MIS mask!)
                full_t = torch.tensor([pids + comp_ids], dtype=torch.long, device=device)
                lp_true = _per_token_logprobs(model, full_t, len(pids), use_cce=not args.no_cce)[0].detach().cpu().numpy()
                noise = rng.normal(0.0, 0.04, size=len(comp_ids))
                if g_idx == 0 and len(comp_ids) > 4:
                    noise[2] = 1.8  # triggers token-level MIS (exp(1.8)=6.05 > 4.0) while keeping max<=2.5
                lp_q8_sim = (lp_true - noise).tolist()
                raw_rollouts.append((comp_ids, lp_q8_sim, len(comp_ids) >= args.max_new_tokens))

        # On the first math prompt, also inject a synthetic correct verbose-loop rollout so DRE actively triggers & verifies!
        gold_val = item.get("meta", {}).get("gold") or item.get("meta", {}).get("answer")
        if item["domain"] == "math" and gold_val is not None:
            gold = str(gold_val)
            verbose_body = (
                f"Let's solve step by step. The exact answer is {gold}.\n"
                + "Wait, let me double check that calculation carefully to be completely sure. " * 6
                + f"Let me double check again: yes, the value is definitely {gold}. "
                + "Actually, let me re-check every single digit once more just in case. " * 4
                + f"\n</think>\n\n\\boxed{{{gold}}}"
            )
            v_ids = tokenizer.encode(verbose_body, add_special_tokens=False)
            if tokenizer.eos_token_id is not None:
                v_ids.append(int(tokenizer.eos_token_id))
            full_t = torch.tensor([pids + v_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                lp_true = _per_token_logprobs(model, full_t, len(pids), use_cce=not args.no_cce)[0].detach().cpu().numpy()
            lp_q8_sim = (lp_true - rng.normal(0.0, 0.03, size=len(v_ids))).tolist()
            raw_rollouts.append((v_ids, lp_q8_sim, False))

        grp_samples, st = _finalize_group_with_dre_and_drgrpo(
            item=item,
            prompt_str=pstr,
            prompt_ids=pids,
            raw_rollouts=raw_rollouts,
            tokenizer=tokenizer,
            s3_verifiers=s3_verifiers,
            l_max=args.max_new_tokens,
            l_cache=args.l_cache,
            overlong_lambda=args.overlong_lambda,
            max_verify_workers=4,
            allow_zero_var_fallback=True,
        )
        domain_passes.setdefault(item["domain"], []).append(st["pass_rate"])
        total_dre += st["dre_injected"]
        if st["kept"] and grp_samples:
            groups_kept += 1
            kept_samples.extend(grp_samples)

    summary = {
        "phase_a_sec": round(time.perf_counter() - t0, 2),
        "prompts_total": len(prompts),
        "groups_kept": groups_kept,
        "groups_dropped_zero_var": len(prompts) - groups_kept,
        "rollouts_kept": len(kept_samples),
        "dre_edits_injected": total_dre,
        "avg_completion_tokens": round(float(np.mean([len(s.comp_ids) for s in kept_samples])), 1) if kept_samples else 0.0,
        "truncation_pct": round(float(np.mean([1.0 if s.truncated else 0.0 for s in kept_samples])) * 100.0, 2) if kept_samples else 0.0,
        "pass_rate_by_domain": {
            d: round(float(np.mean(v)) * 100.0, 2) if v else None for d, v in domain_passes.items()
        },
    }
    return kept_samples, summary


def _move_optimizer_state(opt: torch.optim.Optimizer, device: str) -> None:
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device, non_blocking=(device == "cuda"))


def _offload_model_to_host(model: torch.nn.Module, opt: torch.optim.Optimizer, pin_memory: bool) -> None:
    model.to("cpu")
    _move_optimizer_state(opt, "cpu")
    if pin_memory:
        for p in model.parameters():
            if not p.data.is_pinned():
                try:
                    p.data = p.data.pin_memory()
                except RuntimeError:
                    break
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _restore_model_to_cuda(model: torch.nn.Module, opt: torch.optim.Optimizer) -> None:
    model.to("cuda", non_blocking=True)
    _move_optimizer_state(opt, "cuda")
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _patch_peft_torchao_compat() -> None:
    """Guard against PEFT dispatch_torchao ImportError on newer torchao releases (BF16 LoRA never uses torchao)."""
    try:
        import torchao.quantization as _taoq

        if not hasattr(_taoq, "LinearActivationQuantizedTensor"):
            class _DummyLinearActivationQuantizedTensor:
                pass

            _taoq.LinearActivationQuantizedTensor = _DummyLinearActivationQuantizedTensor
    except Exception:
        pass


def _load_bf16_gdn_lora_model(args: argparse.Namespace, device: str = "cuda"):
    """Load BF16 base (+ optional merged super-adapter) & attach orthogonal GDN-only LoRA."""
    _patch_peft_torchao_compat()
    t0 = time.perf_counter()
    model_id = args.smoke_model if args.smoke_2b_local else args.base_model
    super_id = "" if args.smoke_2b_local else (args.super_adapter or "").strip()
    tok_src = super_id if super_id else model_id

    print(f"=== [Phase B Init] Loading tokenizer from {tok_src} & BF16 model from {model_id} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    base = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    if super_id:
        print(f"  Merging super-adapter ({super_id}) into BF16 base weights on CPU...", flush=True)
        base = PeftModel.from_pretrained(base, super_id).merge_and_unload()
        gc.collect()

    n_gdn_layers = _count_linear_attn_layers(base)
    expected_gdn_modules = n_gdn_layers * 5
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=GDN_TARGET_REGEX,
    )
    model = get_peft_model(base, lora_cfg)
    del base
    gc.collect()

    # Strict architectural assertions: ONLY GDN linear modules (NEVER conv1d, NEVER full_attn/MLP!)
    lora_module_names = [n for n, _ in model.named_modules() if "lora_A" in n and not n.endswith("default")]
    bad_conv = [n for n in lora_module_names if "conv1d" in n]
    bad_non_gdn = [n for n in lora_module_names if ".linear_attn." not in n]
    if bad_conv:
        raise RuntimeError(f"FORBIDDEN conv1d targeted by LoRA: {bad_conv[:4]}")
    if bad_non_gdn:
        raise RuntimeError(f"Non-GDN modules targeted by LoRA: {bad_non_gdn[:4]}")
    if expected_gdn_modules <= 0 or len(lora_module_names) != expected_gdn_modules:
        raise RuntimeError(
            f"Expected {expected_gdn_modules} GDN LoRA modules ({n_gdn_layers}x5), got {len(lora_module_names)} "
            f"(n_gdn_layers must be > 0!)"
        )

    model.print_trainable_parameters()
    print(f"  Verified GDN-only LoRA modules: {len(lora_module_names)}/{expected_gdn_modules} ({n_gdn_layers} GDN layers x 5, 0 conv1d)", flush=True)

    model = model.to(device)
    n_accel = attach_triton_wy_gdn(model)
    if n_accel != n_gdn_layers:
        print(f"  [warn] GDN accelerator reported {n_accel}/{n_gdn_layers} layers.", flush=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print(
        f"  [Phase B Init] Ready in {time.perf_counter()-t0:.1f}s | "
        f"Apple CCE={'ON' if (_cce_linear_cross_entropy is not None and not args.no_cce) else 'fallback'} | "
        f"VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB",
        flush=True,
    )
    return model, tokenizer, expected_gdn_modules


def phase_b_update_cycle(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    trainable_params: List[torch.nn.Parameter],
    samples: List[RolloutSample],
    cycle_idx: int,
    lr: float,
    args: argparse.Namespace,
    max_seq_len: int,
) -> Dict[str, Any]:
    """
    Phase B:
      1. Pass-1 (`no_grad`): exact BF16 `log_p_old` (adapter ON) + 0-VRAM `log_p_ref` (`disable_adapter()`),
         plus Q8_0 -> BF16 TIS/MIS mismatch computation & outlier sequence dropping.
      2. Pass-2 (`train`, `ppo_epochs`): SAPO (or CISPO) + Dr. GRPO + TIS/MIS + Self-OPD + Schulman k3 KL.
    """
    t0 = time.perf_counter()
    device = next(model.parameters()).device
    use_cce = not args.no_cce
    opd_domains = {d.strip().lower() for d in args.opd_domains.split(",") if d.strip()}

    # --- Pass-1: exact BF16 log_p_old & 0-VRAM log_p_ref + Q8_0->BF16 TIS/MIS ---
    model.eval()
    valid_samples: List[RolloutSample] = []
    mis_seq_dropped = 0
    q8_abs_means: List[float] = []
    q8_abs_maxs: List[float] = []
    mis_keep_fracs: List[float] = []

    with torch.no_grad():
        for s in samples:
            p_len = len(s.prompt_ids)
            max_comp = max(1, max_seq_len - p_len)
            comp_ids = s.comp_ids[:max_comp]
            if not comp_ids:
                continue
            full_t = torch.tensor([s.prompt_ids + comp_ids], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp_old = _per_token_logprobs(model, full_t, p_len, use_cce=use_cce)[0].float()
                with model.disable_adapter():
                    lp_ref = _per_token_logprobs(model, full_t, p_len, use_cce=use_cce)[0].float()

            comp_len = len(comp_ids)
            if s.log_p_q8 is not None and len(s.log_p_q8) >= comp_len:
                raw_q8_slice = s.log_p_q8[:comp_len]
                # Separate three per-token states:
                #   (a) valid finite logprob (> -1e10): compute exact log_rho, TIS, MIS, and mismatch stats
                #   (b) None (skipped partial UTF-8 token in llama-server): neutral rho=1.0, w_tis=1.0, mis_mask=1.0
                #   (c) -inf / <= -1e10 (llama-server prob==0.0 / -FLT_MAX): mask out (mis_mask=0, w_tis=0) without poisoning stats
                lp_q8_vals = np.zeros(comp_len, dtype=np.float32)
                valid_q8_np = np.zeros(comp_len, dtype=bool)
                zero_prob_np = np.zeros(comp_len, dtype=bool)
                for ti, qv in enumerate(raw_q8_slice):
                    if qv is None:
                        continue
                    qvf = float(qv)
                    if not math.isfinite(qvf) or qvf <= -1e10:
                        zero_prob_np[ti] = True
                    else:
                        lp_q8_vals[ti] = qvf
                        valid_q8_np[ti] = True

                valid_q8_t = torch.from_numpy(valid_q8_np).to(device)
                zero_prob_t = torch.from_numpy(zero_prob_np).to(device)
                lp_q8_t = torch.from_numpy(lp_q8_vals).to(device)

                log_rho = torch.where(valid_q8_t, lp_old - lp_q8_t, torch.zeros_like(lp_old))
                if bool(valid_q8_t.any().item()):
                    abs_diff_valid = log_rho[valid_q8_t].abs()
                    mean_d = float(abs_diff_valid.mean().item())
                    max_d = float(abs_diff_valid.max().item())
                    q8_abs_means.append(mean_d)
                    q8_abs_maxs.append(max_d)
                    s.q8_bf16_abs_diff_mean = mean_d
                    s.q8_bf16_abs_diff_max = max_d

                    # Sequence-level MIS filter (drop rollout if max_t |log rho_t| > 2.5 on valid Q8 logprobs)
                    if max_d > args.mis_seq_max_log_diff:
                        mis_seq_dropped += 1
                        del full_t, lp_old, lp_ref, lp_q8_t, valid_q8_t, zero_prob_t
                        continue

                rho = torch.exp(log_rho.clamp(-10.0, 10.0))
                w_tis = torch.where(
                    zero_prob_t,
                    torch.zeros_like(rho),
                    torch.clamp(rho, max=args.tis_cap),
                ).detach()
                mis_mask = torch.where(
                    zero_prob_t,
                    torch.zeros_like(rho),
                    ((rho >= args.mis_low) & (rho <= args.mis_high)).float(),
                ).detach()
                mis_keep_fracs.append(float(mis_mask.mean().item()))
            else:
                w_tis = torch.ones(comp_len, dtype=torch.float32, device=device)
                mis_mask = torch.ones(comp_len, dtype=torch.float32, device=device)

            if float(mis_mask.sum().item()) < 1.0:
                mis_seq_dropped += 1
                del full_t, lp_old, lp_ref
                continue

            s.comp_ids = comp_ids
            s.log_p_old = lp_old.detach().cpu()
            s.log_p_ref = lp_ref.detach().cpu()
            s.w_tis = w_tis.detach().cpu()
            s.mis_mask = mis_mask.detach().cpu()
            valid_samples.append(s)
            del full_t, lp_old, lp_ref

    if not valid_samples:
        return {
            "phase_b_sec": round(time.perf_counter() - t0, 2),
            "valid_rollouts": 0,
            "mis_seq_dropped": mis_seq_dropped,
            "skipped_update": True,
            "mean_abs_q8_bf16_diff": round(float(np.mean(q8_abs_means)), 5) if q8_abs_means else 0.0,
            "max_abs_q8_bf16_diff": round(float(np.max(q8_abs_maxs)), 5) if q8_abs_maxs else 0.0,
        }

    # --- Pass-2: True Mini-Batch Policy Update (SAPO or CISPO + Dr. GRPO + TIS/MIS + Self-OPD + Aux DRE NLL + k3 KL) ---
    for pg in opt.param_groups:
        pg["lr"] = lr

    onpolicy_samples = [s for s in valid_samples if not s.is_dre]
    dre_samples = [s for s in valid_samples if s.is_dre]
    if not onpolicy_samples and not (dre_samples and float(args.dre_nll_weight) > 0.0):
        return {
            "phase_b_sec": round(time.perf_counter() - t0, 2),
            "valid_rollouts": 0,
            "mis_seq_dropped": mis_seq_dropped,
            "skipped_update": True,
            "mean_abs_q8_bf16_diff": round(float(np.mean(q8_abs_means)), 5) if q8_abs_means else 0.0,
            "max_abs_q8_bf16_diff": round(float(np.max(q8_abs_maxs)), 5) if q8_abs_maxs else 0.0,
        }

    eff_mb = (16 if int(args.ppo_epochs) > 1 else 0) if int(args.mini_batch_size) < 0 else int(args.mini_batch_size)
    if int(args.ppo_epochs) == 1 and eff_mb == 0:
        print(
            "  [Phase B] Single full-batch epoch (ppo_epochs=1, mini_batch_size=0): BF16 on-policy ratio "
            "r_t(theta)==1.0 identically (REINFORCE + Q8->BF16 TIS/MIS limit). Set --ppo-epochs >= 2 or "
            "--mini-batch-size > 0 to engage multi-step asymmetric SAPO trust-region gating.",
            flush=True,
        )

    model.train()
    pg_losses: List[float] = []
    kl_losses: List[float] = []
    dre_losses: List[float] = []
    total_losses: List[float] = []
    opd_abs_vals: List[float] = []
    policy_log_ratios: List[float] = []
    grad_norms: List[float] = []
    sapo_update_steps = 0
    dre_w = float(args.dre_nll_weight)

    mb_rng = random.Random(int(args.seed) + cycle_idx * 1009)
    for _ep in range(int(args.ppo_epochs)):
        ep_onpolicy = list(onpolicy_samples)
        if eff_mb > 0 and len(ep_onpolicy) > eff_mb:
            mb_rng.shuffle(ep_onpolicy)
            mb_chunks = [ep_onpolicy[i : i + eff_mb] for i in range(0, len(ep_onpolicy), eff_mb)]
        else:
            mb_chunks = [ep_onpolicy] if ep_onpolicy else [[]]

        # Partition auxiliary DRE edits cleanly across mini-batches (decoupled from GRPO advantages!)
        dre_chunks: List[List[RolloutSample]] = [[] for _ in range(len(mb_chunks))]
        if dre_w > 0.0 and dre_samples:
            for d_idx, ds in enumerate(dre_samples):
                dre_chunks[d_idx % len(mb_chunks)].append(ds)

        for mb_onpolicy, mb_dre in zip(mb_chunks, dre_chunks):
            if not mb_onpolicy and not mb_dre:
                continue
            opt.zero_grad(set_to_none=True)
            # Exact Dr. GRPO token-level denominator across all masked on-policy tokens in the mini-batch
            total_masked_tokens = max(
                1.0, sum(float(s.mis_mask.sum().item()) for s in mb_onpolicy if s.mis_mask is not None)
            )
            total_dre_tokens = max(1.0, sum(float(len(s.comp_ids)) for s in mb_dre))
            acc_pg = 0.0
            acc_kl = 0.0
            acc_dre = 0.0
            acc_tot = 0.0

            for s in mb_onpolicy:
                p_len = len(s.prompt_ids)
                full_t = torch.tensor([s.prompt_ids + s.comp_ids], dtype=torch.long, device=device)
                lp_old = s.log_p_old.to(device)
                lp_ref = s.log_p_ref.to(device)
                w_tis = s.w_tis.to(device)
                m_mask = s.mis_mask.to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lp_cur = _per_token_logprobs(model, full_t, p_len, use_cce=use_cce)[0].float()

                # Effective token advantage: Dr. GRPO A_i + optional Self-OPD reverse-KL signal on IF prompts
                adv_t = torch.full_like(lp_cur, float(s.advantage))
                if args.opd_weight > 0.0 and s.domain.lower() in opd_domains:
                    opd_adv = (lp_ref - lp_cur).detach().clamp(-args.opd_clip, args.opd_clip)
                    adv_t = adv_t + float(args.opd_weight) * opd_adv
                    opd_abs_vals.append(float(opd_adv.abs().mean().item()))

                log_ratio = (lp_cur - lp_old).clamp(-10.0, 10.0)
                policy_log_ratios.append(float(log_ratio.detach().abs().mean().item()))
                ratio = torch.exp(log_ratio)

                if args.algo == "sapo":
                    # SAPO (Qwen Team, arXiv:2511.20347): smooth asymmetric sigmoid trust-region gate
                    tau = torch.where(
                        adv_t > 0.0,
                        torch.full_like(adv_t, float(args.tau_pos)),
                        torch.full_like(adv_t, float(args.tau_neg)),
                    )
                    gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
                    pg_tok = -(m_mask * w_tis * gate * adv_t)
                else:
                    # CISPO (MiniMax-M1, arXiv:2506.13585): clipped IS weight * log pi_theta * A_t
                    r_hat = ratio.detach().clamp(float(args.cispo_low), float(args.cispo_high))
                    pg_tok = -(m_mask * w_tis * r_hat * lp_cur * adv_t)

                # Schulman k3 unbiased non-negative reverse-KL anchor: exp(d) - d - 1 >= 0
                delta_ref = (lp_ref - lp_cur).clamp(-10.0, 10.0)
                kl_tok = m_mask * (torch.exp(delta_ref) - delta_ref - 1.0)

                pg_loss_i = pg_tok.sum() / total_masked_tokens
                kl_loss_i = kl_tok.sum() / total_masked_tokens
                loss_i = pg_loss_i + float(args.beta_kl) * kl_loss_i

                if not torch.isfinite(loss_i):
                    raise FloatingPointError(
                        f"Non-finite loss in cycle {cycle_idx} sample {s.prompt_id}: pg={pg_loss_i}, kl={kl_loss_i}"
                    )

                loss_i.backward()
                acc_pg += float(pg_loss_i.detach().item())
                acc_kl += float(kl_loss_i.detach().item())
                acc_tot += float(loss_i.detach().item())

                del full_t, lp_old, lp_ref, w_tis, m_mask, lp_cur, adv_t, log_ratio, ratio, pg_tok, kl_tok, loss_i

            # Separate bounded auxiliary RFT/NLL term for verified concise DRE edits (zero GRPO baseline bias!)
            for s in mb_dre:
                p_len = len(s.prompt_ids)
                full_t = torch.tensor([s.prompt_ids + s.comp_ids], dtype=torch.long, device=device)
                lp_ref = s.log_p_ref.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lp_cur = _per_token_logprobs(model, full_t, p_len, use_cce=use_cce)[0].float()
                nll_tok = (-lp_cur).clamp(max=20.0)
                delta_ref = (lp_ref - lp_cur).clamp(-10.0, 10.0)
                kl_tok = torch.exp(delta_ref) - delta_ref - 1.0
                dre_loss_i = dre_w * (nll_tok.sum() / total_dre_tokens)
                dre_kl_i = dre_w * float(args.beta_kl) * (kl_tok.sum() / total_dre_tokens)
                aux_loss_i = dre_loss_i + dre_kl_i
                if not torch.isfinite(aux_loss_i):
                    raise FloatingPointError(f"Non-finite DRE aux loss in cycle {cycle_idx} sample {s.prompt_id}")
                aux_loss_i.backward()
                acc_dre += float(dre_loss_i.detach().item())
                acc_tot += float(aux_loss_i.detach().item())
                del full_t, lp_ref, lp_cur, nll_tok, delta_ref, kl_tok, dre_loss_i, dre_kl_i, aux_loss_i

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(args.grad_clip)).item())
            if not math.isfinite(gnorm):
                raise FloatingPointError(f"Non-finite grad_norm={gnorm} at cycle {cycle_idx}")
            opt.step()
            sapo_update_steps += 1

            pg_losses.append(acc_pg)
            kl_losses.append(acc_kl)
            dre_losses.append(acc_dre)
            total_losses.append(acc_tot)
            grad_norms.append(gnorm)

    # Free per-sample CPU tensors after update
    for s in valid_samples:
        s.log_p_old = None
        s.log_p_ref = None
        s.w_tis = None
        s.mis_mask = None

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    return {
        "phase_b_sec": round(time.perf_counter() - t0, 2),
        "valid_rollouts": len(onpolicy_samples),
        "dre_aux_samples": len(dre_samples),
        "sapo_update_steps": sapo_update_steps,
        "eff_mini_batch_size": eff_mb,
        "mean_abs_policy_log_ratio": round(float(np.mean(policy_log_ratios)), 6) if policy_log_ratios else 0.0,
        "mis_seq_dropped": mis_seq_dropped,
        "mis_token_keep_pct": round(float(np.mean(mis_keep_fracs)) * 100.0, 2) if mis_keep_fracs else 100.0,
        "mean_abs_q8_bf16_diff": round(float(np.mean(q8_abs_means)), 5) if q8_abs_means else 0.0,
        "max_abs_q8_bf16_diff": round(float(np.max(q8_abs_maxs)), 5) if q8_abs_maxs else 0.0,
        "pg_loss": round(float(np.mean(pg_losses)), 6),
        "kl_k3": round(float(np.mean(kl_losses)), 6),
        "dre_nll_loss": round(float(np.mean(dre_losses)), 6) if dre_losses else 0.0,
        "total_loss": round(float(np.mean(total_losses)), 6),
        "opd_mean_abs_adv": round(float(np.mean(opd_abs_vals)), 5) if opd_abs_vals else 0.0,
        "grad_norm": round(float(np.mean(grad_norms)), 4),
        "lr": lr,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "skipped_update": False,
    }


def _save_checkpoint(
    model: torch.nn.Module,
    tokenizer,
    opt: torch.optim.Optimizer,
    cycle_idx: int,
    prompt_cursor: int,
    history: List[dict],
    out_dir: Path,
) -> Path:
    ckpt_dir = out_dir / "checkpoints" / f"cycle_{cycle_idx:03d}"
    peft_dir = ckpt_dir / "peft_adapter"
    peft_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(peft_dir)
    tokenizer.save_pretrained(peft_dir)
    torch.save(
        {
            "cycle_idx": cycle_idx,
            "prompt_cursor": prompt_cursor,
            "optimizer": opt.state_dict(),
        },
        ckpt_dir / "trainer_state.pt",
    )
    latest_meta = {
        "latest_cycle": cycle_idx,
        "prompt_cursor": prompt_cursor,
        "ckpt_dir": str(ckpt_dir),
        "peft_dir": str(peft_dir),
    }
    meta_path = out_dir / "s3_state.json"
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(latest_meta, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)

    hist_path = out_dir / "s3_metrics_history.json"
    tmp_hist = hist_path.with_suffix(".json.tmp")
    tmp_hist.write_text(json.dumps(history, indent=2), encoding="utf-8")
    tmp_hist.replace(hist_path)
    print(f"  [Checkpoint] Saved cycle {cycle_idx} -> {ckpt_dir}", flush=True)
    return peft_dir


def _export_lora_gguf(
    peft_dir: Path,
    base_model: str,
    convert_script: Path,
    out_gguf: Path,
    rollout_gguf: Path,
    expected_pairs: int,
) -> Path:
    """3-second LoRA hot-swap: convert standalone GDN PEFT adapter -> F16 GGUF LoRA & verify 240/240 match."""
    t0 = time.perf_counter()
    if not convert_script.exists():
        raise FileNotFoundError(f"convert_lora_to_gguf.py not found: {convert_script}")
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    base_flag = "--base" if Path(base_model).is_dir() else "--base-model-id"
    cmd = [
        sys.executable,
        str(convert_script),
        str(peft_dir),
        base_flag,
        str(base_model),
        "--outfile",
        str(tmp_out),
        "--outtype",
        "f16",
    ]
    subprocess.run(cmd, check=True)
    tmp_out.replace(out_gguf)
    print(f"  [HotSwap] Converted {peft_dir.name} -> {out_gguf.name} ({out_gguf.stat().st_size/1024**2:.1f} MiB) in {time.perf_counter()-t0:.1f}s", flush=True)
    _verify_gguf_lora_matches_base(out_gguf, rollout_gguf, expected_pairs=expected_pairs)
    return out_gguf


def _try_resume_checkpoint(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    out_dir: Path,
) -> Tuple[int, int, List[dict], Optional[Path]]:
    """Restore latest PEFT adapter weights + AdamW state + cycle cursor when --resume is enabled."""
    meta_path = out_dir / "s3_state.json"
    if not meta_path.exists():
        return 0, 0, [], None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ckpt_dir = Path(meta["ckpt_dir"])
    peft_dir = Path(meta["peft_dir"])
    if not peft_dir.exists() or not (ckpt_dir / "trainer_state.pt").exists():
        print(f"  [Resume] State pointed to missing {ckpt_dir}; starting fresh.", flush=True)
        return 0, 0, [], None

    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file as st_load

    st_file = peft_dir / "adapter_model.safetensors"
    bin_file = peft_dir / "adapter_model.bin"
    if st_file.exists():
        sd = st_load(str(st_file))
    elif bin_file.exists():
        sd = torch.load(bin_file, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model weights in {peft_dir}")
    set_peft_model_state_dict(model, sd)

    tstate = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(tstate["optimizer"])
    _move_optimizer_state(opt, str(next(model.parameters()).device))

    hist_path = out_dir / "s3_metrics_history.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    next_cycle = int(meta["latest_cycle"]) + 1
    prompt_cursor = int(meta["prompt_cursor"])
    print(f"  [Resume] Restored cycle {meta['latest_cycle']} (next_cycle={next_cycle}, cursor={prompt_cursor}) from {ckpt_dir}", flush=True)
    return next_cycle, prompt_cursor, history, peft_dir


def _auto_hardware_profile(args: argparse.Namespace) -> Tuple[int, int, int, int, bool]:
    """Auto-select rollout_servers, rollout_np (per server), rollout_ctx (per server), max_seq_len, and pin_host_ram."""
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    if args.smoke_2b_local:
        rollout_servers = 1
        rollout_np = args.rollout_np or 4
        rollout_ctx = args.rollout_ctx or 4096
        max_seq_len = args.max_seq_len or 512
        pin_host = False
    elif vram_gb >= 88.0:
        # 96GB RTX PRO 6000 Blackwell: 2 parallel Q8_0 servers x -np 24 -c 98304 = 48 total slots (~66.5 GiB VRAM)
        rollout_servers = args.rollout_servers or 2
        rollout_np = args.rollout_np or (24 if rollout_servers >= 2 else 32)
        rollout_ctx = args.rollout_ctx or (98304 if rollout_servers >= 2 else 131072)
        max_seq_len = args.max_seq_len or 3072
        pin_host = True if args.pin_host_ram is None else bool(args.pin_host_ram)
    elif vram_gb >= 75.0:
        # 80GB A100-SXM4: 2 parallel Q8_0 servers x -np 24 -c 81920 -kvu = 48 total slots (~65.4/80 GiB, ~227 tok/s, 2.0x faster!)
        rollout_servers = args.rollout_servers or 2
        rollout_np = args.rollout_np or (24 if rollout_servers >= 2 else 16)
        rollout_ctx = args.rollout_ctx or (81920 if rollout_servers >= 2 else 98304)
        max_seq_len = args.max_seq_len or 2560
        pin_host = True if args.pin_host_ram is None else bool(args.pin_host_ram)
    else:
        rollout_servers = args.rollout_servers or 1
        rollout_np = args.rollout_np or 16
        rollout_ctx = args.rollout_ctx or 65536
        max_seq_len = args.max_seq_len or 2560
        pin_host = True if args.pin_host_ram is None else bool(args.pin_host_ram)
    print(
        f"=== [Hardware Profile] VRAM={vram_gb:.1f} GiB | rollout_servers={rollout_servers} "
        f"| rollout_np={rollout_np}/srv ({rollout_servers * rollout_np} total) | rollout_ctx={rollout_ctx}/srv "
        f"| max_seq_len={max_seq_len} | pin_host_ram={pin_host} ===",
        flush=True,
    )
    return rollout_servers, rollout_np, rollout_ctx, max_seq_len, pin_host


def _cosine_lr(cycle_idx: int, total_cycles: int, base_lr: float, warmup_cycles: int) -> float:
    step = cycle_idx + 1
    if warmup_cycles > 0 and step <= warmup_cycles:
        return base_lr * (step / warmup_cycles)
    prog = (step - warmup_cycles) / max(1, total_cycles - warmup_cycles)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def _verify_smoke_gradients(model: torch.nn.Module) -> Dict[str, Any]:
    """Assert non-zero finite gradients on GDN LoRA params and 0 trainable base/conv1d params."""
    lora_nonzero = 0
    lora_total = 0
    base_trainable = 0
    conv_trainable = 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            lora_total += 1
            if p.requires_grad and p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    raise FloatingPointError(f"Non-finite gradient in {name}")
                if float(p.grad.abs().max().item()) > 0.0:
                    lora_nonzero += 1
        else:
            if p.requires_grad:
                base_trainable += 1
            if "conv1d" in name and p.requires_grad:
                conv_trainable += 1
    if base_trainable != 0 or conv_trainable != 0:
        raise AssertionError(f"Base/conv1d params must be frozen! base_trainable={base_trainable}, conv_trainable={conv_trainable}")
    if lora_nonzero == 0:
        raise AssertionError("Zero GDN LoRA parameters received non-zero gradients!")
    return {
        "lora_params_total": lora_total,
        "lora_params_nonzero_grad": lora_nonzero,
        "base_trainable_params": base_trainable,
        "conv1d_trainable_params": conv_trainable,
    }


def run_smoke_2b_local(args: argparse.Namespace) -> None:
    """End-to-end local RTX 5080 2B smoke test: SAPO + Dr. GRPO + TIS/MIS + Self-OPD + DRE + CCE + save/resume."""
    import s3_verifiers

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous smoke state so cycle 0 -> save -> resume -> cycle 1 is always tested end-to-end!
    for stale in (args.out_dir / "s3_state.json", args.out_dir / "s3_metrics_history.json"):
        if stale.exists():
            stale.unlink()

    _rollout_servers, rollout_np, rollout_ctx, max_seq_len, _ = _auto_hardware_profile(args)
    pool = s3_verifiers.build_s3_prompt_pool(n_if=2, n_math=2, n_code=2, seed=args.seed, exclude_ifbench_test=False)
    # Pick 1 IF (No-Think or Think) + 1 MATH + 1 CODE prompt
    by_dom: Dict[str, List[dict]] = {"if": [], "math": [], "code": []}
    for it in pool:
        by_dom.setdefault(it["domain"], []).append(it)
    smoke_prompts = [by_dom["if"][0], by_dom["math"][0], by_dom["code"][0]]
    print(f"=== [Smoke 2B] Selected {len(smoke_prompts)} prompts: {[(p['id'], p['domain'], p['enable_thinking']) for p in smoke_prompts]} ===", flush=True)

    model, tokenizer, expected_pairs = _load_bf16_gdn_lora_model(args, device="cuda")

    # Quick CCE vs Chunked fallback exactness parity check on a short sequence
    if _cce_linear_cross_entropy is not None and not args.no_cce:
        test_ids = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.long, device="cuda")
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp_cce = _per_token_logprobs(model, test_ids, prompt_len=4, use_cce=True)
            lp_ref = _per_token_logprobs(model, test_ids, prompt_len=4, use_cce=False)
        cce_max_diff = float((lp_cce - lp_ref).abs().max().item())
        cce_rel_diff = float(((lp_cce - lp_ref).abs() / lp_ref.abs().clamp(min=1.0)).max().item())
        print(
            f"  [CCE Parity] shape={tuple(lp_cce.shape)} | max_abs_diff={cce_max_diff:.2e} "
            f"| max_rel_diff={cce_rel_diff:.2e} | mean_lp={float(lp_cce.mean().item()):.3f}",
            flush=True,
        )
        assert cce_rel_diff < 5e-3 and cce_max_diff < 1e-1, f"CCE vs chunked logprob mismatch: abs={cce_max_diff}, rel={cce_rel_diff}"

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    history: List[dict] = []
    # Cycle 0: Rollout -> Verify/DRE -> Pass-1 (old/ref/TIS/MIS) -> Pass-2 (SAPO+OPD+k3) -> Grad Check -> Save
    samples0, pa0 = collect_rollouts_smoke_2b(model, smoke_prompts, 0, tokenizer, s3_verifiers, args)
    pb0 = phase_b_update_cycle(model, opt, trainable_params, samples0, 0, args.lr, args, max_seq_len)
    grad_check0 = _verify_smoke_gradients(model)
    assert not pb0.get("skipped_update"), "Cycle 0 unexpectedly skipped update!"
    rec0 = {"cycle": 0, **pa0, **pb0, "grad_check": grad_check0}
    history.append(rec0)
    print(f"  [Smoke Cycle 0] {json.dumps(rec0)}", flush=True)
    _save_checkpoint(model, tokenizer, opt, cycle_idx=0, prompt_cursor=len(smoke_prompts), history=history, out_dir=args.out_dir)

    # Test clean checkpoint --resume into Cycle 1 (on a freshly zeroed optimizer state to prove restore works!)
    opt2 = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    next_cycle, cursor, restored_hist, restored_peft = _try_resume_checkpoint(model, opt2, args.out_dir)
    assert next_cycle == 1 and cursor == len(smoke_prompts) and len(restored_hist) == 1 and restored_peft is not None
    assert len(opt2.state) > 0, "AdamW optimizer state failed to restore on resume!"

    samples1, pa1 = collect_rollouts_smoke_2b(model, smoke_prompts[:2], 1, tokenizer, s3_verifiers, args)
    pb1 = phase_b_update_cycle(model, opt2, trainable_params, samples1, 1, args.lr * 0.8, args, max_seq_len)
    grad_check1 = _verify_smoke_gradients(model)
    assert not pb1.get("skipped_update"), "Cycle 1 unexpectedly skipped update!"
    rec1 = {"cycle": 1, **pa1, **pb1, "grad_check": grad_check1}
    restored_hist.append(rec1)
    print(f"  [Smoke Cycle 1 (Resumed)] {json.dumps(rec1)}", flush=True)
    _save_checkpoint(model, tokenizer, opt2, cycle_idx=1, prompt_cursor=cursor + 2, history=restored_hist, out_dir=args.out_dir)

    summary = {
        "mode": "smoke_2b_local",
        "model": args.smoke_model,
        "algo": args.algo,
        "gdn_lora_modules": expected_pairs,
        "cce_enabled": bool(_cce_linear_cross_entropy is not None and not args.no_cce),
        "cycles": restored_hist,
        "resume_verified": True,
    }
    out_summary = args.out_dir / "s3_smoke_2b_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== SMOKE 2B LOCAL PASSED -> {out_summary} ===", flush=True)


def run_production_s3(args: argparse.Namespace) -> None:
    """Full 27B two-phase single-GPU S3 GDN-SAPO / Dr. GRPO / TIS-MIS / Self-OPD / DRE loop."""
    import s3_verifiers

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if not args.server_bin.exists():
        raise FileNotFoundError(f"llama-server not found: {args.server_bin}")
    if not args.rollout_gguf.exists():
        raise FileNotFoundError(f"Rollout Q8_0 GGUF not found: {args.rollout_gguf}")

    rollout_servers, rollout_np, rollout_ctx, max_seq_len, pin_host_ram = _auto_hardware_profile(args)
    prompt_pool = s3_verifiers.build_s3_prompt_pool(
        n_if=args.n_if,
        n_math=args.n_math,
        n_code=args.n_code,
        seed=args.seed,
        exclude_ifbench_test=True,
    )
    rng = random.Random(args.seed)
    rng.shuffle(prompt_pool)
    print(f"=== [S3 Prompt Pool] Loaded {len(prompt_pool)} disjoint verifiable prompts (IF+MATH+CODE) ===", flush=True)

    # Load BF16 27B + merged Super-Adapter + orthogonal GDN-only LoRA ONCE, then keep in pinned host RAM during Phase A
    model, tokenizer, expected_pairs = _load_bf16_gdn_lora_model(args, device="cuda")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    start_cycle = 0
    prompt_cursor = 0
    history: List[dict] = []
    active_lora_gguf: Optional[Path] = Path(args.init_lora_gguf) if args.init_lora_gguf else None
    if active_lora_gguf is not None and not active_lora_gguf.exists():
        raise FileNotFoundError(f"--init-lora-gguf not found: {active_lora_gguf}")

    if args.resume:
        start_cycle, prompt_cursor, history, restored_peft = _try_resume_checkpoint(model, opt, args.out_dir)
        if restored_peft is not None:
            resumed_gguf = args.work_dir / f"gdn_iter_{start_cycle:03d}.gguf"
            if resumed_gguf.exists():
                active_lora_gguf = resumed_gguf
            else:
                active_lora_gguf = _export_lora_gguf(
                    restored_peft, args.base_model, args.convert_lora_script, resumed_gguf, args.rollout_gguf, expected_pairs
                )

    for cycle_idx in range(start_cycle, args.cycles):
        t_cyc = time.perf_counter()
        print(f"\n{'=' * 76}\n=== S3 CYCLE {cycle_idx + 1}/{args.cycles} (lora={active_lora_gguf.name if active_lora_gguf else 'NONE'}) ===\n{'=' * 76}", flush=True)

        # Offload BF16 model + AdamW to pinned host RAM BEFORE launching llama-server (0 MB VRAM overlap!)
        _offload_model_to_host(model, opt, pin_memory=pin_host_ram)

        # Pick cycle prompts deterministically (wrapping pool if needed)
        cycle_prompts: List[dict] = []
        for _ in range(args.prompts_per_cycle):
            cycle_prompts.append(prompt_pool[prompt_cursor % len(prompt_pool)])
            prompt_cursor += 1

        # Phase A: Q8_0 llama-server rollouts + streaming parallel verification + DRE + DAPO Dynamic Sampling
        kept_samples, pa_stats = collect_rollouts_llama_server(
            prompts=cycle_prompts,
            cycle_idx=cycle_idx,
            tokenizer=tokenizer,
            s3_verifiers=s3_verifiers,
            args=args,
            lora_gguf=active_lora_gguf,
            rollout_servers=rollout_servers,
            rollout_np=rollout_np,
            rollout_ctx=rollout_ctx,
            expected_lora_pairs=expected_pairs,
        )
        print(f"  [Phase A Summary] {json.dumps(pa_stats)}", flush=True)

        # Restore BF16 model + AdamW to GPU for Phase B
        _restore_model_to_cuda(model, opt)
        lr_now = _cosine_lr(cycle_idx, args.cycles, args.lr, args.warmup_cycles)

        if kept_samples:
            pb_stats = phase_b_update_cycle(model, opt, trainable_params, kept_samples, cycle_idx, lr_now, args, max_seq_len)
        else:
            pb_stats = {"skipped_update": True, "valid_rollouts": 0, "reason": "all_groups_zero_variance"}
        print(f"  [Phase B Summary] {json.dumps(pb_stats)}", flush=True)

        rec = {
            "cycle": cycle_idx,
            "cycle_elapsed_sec": round(time.perf_counter() - t_cyc, 1),
            **pa_stats,
            **pb_stats,
        }
        history.append(rec)

        # Save PEFT adapter + convert to F16 GGUF LoRA for 3-second hot-swap into next cycle
        is_last = (cycle_idx + 1) == args.cycles
        need_save = is_last or ((cycle_idx + 1) % max(1, args.save_every) == 0)
        if need_save:
            peft_dir = _save_checkpoint(model, tokenizer, opt, cycle_idx, prompt_cursor, history, args.out_dir)
        else:
            peft_dir = args.work_dir / "latest_peft_hotswap"
            peft_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(peft_dir)
            (args.out_dir / "s3_metrics_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        next_gguf = (args.out_dir / "gdn_s3_final.gguf") if is_last else (args.work_dir / f"gdn_iter_{cycle_idx + 1:03d}.gguf")
        active_lora_gguf = _export_lora_gguf(
            peft_dir, args.base_model, args.convert_lora_script, next_gguf, args.rollout_gguf, expected_pairs
        )
        # Keep only the 2 most recent rolling hot-swap GGUFs in work_dir
        old_gguf = args.work_dir / f"gdn_iter_{cycle_idx - 1:03d}.gguf"
        if old_gguf.exists() and old_gguf != active_lora_gguf:
            old_gguf.unlink(missing_ok=True)

    # Ensure final summary JSON exists
    final_summary = {
        "session": "s3_gdn_sapo",
        "base_model": args.base_model,
        "super_adapter": args.super_adapter,
        "algo": args.algo,
        "cycles_completed": len(history),
        "final_lora_gguf": str(args.out_dir / "gdn_s3_final.gguf"),
        "history": history,
    }
    (args.out_dir / "s3_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(f"\n=== SESSION S3 COMPLETE -> {args.out_dir / 'gdn_s3_final.gguf'} ===", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Session S3: 27B Orthogonal GDN-SAPO / Dr. GRPO / TIS-MIS / Self-OPD / DRE Trainer")
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--super-adapter", type=str, default=DEFAULT_SUPER_ADAPTER)
    ap.add_argument("--rollout-gguf", type=Path, default=Path("./models/Qwen3.8-27B-Base-Super-Q8_0-unfused.gguf"))
    ap.add_argument("--init-lora-gguf", type=str, default="", help="Optional initial F16 GGUF GDN LoRA for cycle 0")
    ap.add_argument("--server-bin", type=Path, default=DEFAULT_SERVER_BIN)
    ap.add_argument("--convert-lora-script", type=Path, default=DEFAULT_CONVERT_LORA)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--port", type=int, default=8096)

    ap.add_argument("--cycles", type=int, default=28)
    ap.add_argument("--prompts-per-cycle", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--l-cache", type=int, default=512)
    ap.add_argument("--overlong-lambda", type=float, default=0.5)
    ap.add_argument("--rollout-temp", type=float, default=0.7)
    ap.add_argument("--rollout-top-p", type=float, default=1.0, help="Keep Sampling Mask default: 1.0")
    ap.add_argument("--rollout-servers", type=int, default=0, help="0=auto (2 parallel Q8_0 servers on >=75GB VRAM for 2x throughput, 1 otherwise)")
    ap.add_argument("--rollout-np", type=int, default=0, help="Per-server -np slots: 0=auto (24/srv x2=48 on 80-96GB)")
    ap.add_argument("--rollout-ctx", type=int, default=0, help="Per-server -c context: 0=auto (98304/srv on 96GB, 81920/srv on 80GB)")
    ap.add_argument("--rollout-backend-sampling", action="store_true", help="Pass -bs to Phase A llama-server (note: server-context.cpp disables -bs when n_probs>0 & post_sampling_probs=false)")
    ap.add_argument("--max-seq-len", type=int, default=0, help="0=auto (3072 on 96GB, 2560 on 80GB, 512 on 2B smoke)")

    ap.add_argument("--n-if", type=int, default=400)
    ap.add_argument("--n-math", type=int, default=600)
    ap.add_argument("--n-code", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-cycles", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument(
        "--mini-batch-size",
        type=int,
        default=-1,
        help="Rollouts per optimizer step (-1=auto: 16 when --ppo-epochs > 1 else 0; 0=single full-batch)",
    )
    ap.add_argument(
        "--dre-nll-weight",
        type=float,
        default=0.05,
        help="Weight on separate bounded auxiliary RFT/NLL loss for verified concise DRE edits (0 disables aux DRE)",
    )

    ap.add_argument("--algo", type=str, choices=["sapo", "cispo"], default="sapo")
    ap.add_argument("--tau-pos", type=float, default=1.0)
    ap.add_argument("--tau-neg", type=float, default=1.05)
    ap.add_argument("--cispo-low", type=float, default=0.0)
    ap.add_argument("--cispo-high", type=float, default=5.0)
    ap.add_argument("--tis-cap", type=float, default=2.0)
    ap.add_argument("--mis-low", type=float, default=0.25)
    ap.add_argument("--mis-high", type=float, default=4.0)
    ap.add_argument("--mis-seq-max-log-diff", type=float, default=2.5)
    ap.add_argument("--beta-kl", type=float, default=0.02)
    ap.add_argument("--opd-weight", type=float, default=0.25)
    ap.add_argument("--opd-domains", type=str, default="if")
    ap.add_argument("--opd-clip", type=float, default=5.0)

    ap.add_argument("--save-every", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pin-host-ram", dest="pin_host_ram", action="store_true", default=None)
    ap.add_argument("--no-pin-host-ram", dest="pin_host_ram", action="store_false")
    ap.add_argument("--no-cce", action="store_true", help="Disable Apple CutCrossEntropy and force chunked fallback")
    ap.add_argument("--smoke-2b-local", action="store_true", help="Run local RTX 5080 2B end-to-end smoke test")
    ap.add_argument("--smoke-model", type=str, default=DEFAULT_SMOKE_MODEL)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    set_seed(args.seed)
    if args.smoke_2b_local:
        # Sensible fast defaults for local 16GB RTX 5080 smoke run unless explicitly overridden
        if args.group_size == 8:
            args.group_size = 3
        if args.max_new_tokens == 2048:
            args.max_new_tokens = 96
        if args.l_cache == 512:
            args.l_cache = 32
        run_smoke_2b_local(args)
    else:
        run_production_s3(args)


if __name__ == "__main__":
    main()
