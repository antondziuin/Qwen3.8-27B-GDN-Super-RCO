"""
Single Source of Truth for Hybrid Norm-Preserving Biprojected Multi-Rank Abliteration.

Shared identically between:
  - Colab A100-80GB PyTorch HF optimizer (`run_rco_v4_abliterate.py`, layout `W: (out=5120, in)`)
  - Local Ryzen CPU streaming BF16 GGUF merger (`local_build_rco_v3.py`, layout `W_ggml: (in, out=5120)`
    or unpacked `(out=5120, in)` via `apply_abliteration_weight` / `apply_abliteration_ggml`)

Guarantees bit-exact FP32 parity between PyTorch HF weights and GGUF BF16 tensors across all
128 residual-stream output projections of Qwen3.8-27B (48 GDN `out_proj`/`ssm_out` +
16 Full-Attn `o_proj`/`attn_output` + 64 MLP `down_proj`/`ffn_down`).
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import torch

NormMode = Literal["col_norm", "row_norm", "none"]
TargetGroup = Literal["gdn_out", "full_attn", "mlp_down"]

RECIPE_SCHEMA_VERSION = "rco_v4_abliteration_v1"

# Precompiled matchers covering HF CausalLM, HF ConditionalGeneration (VLM), PEFT-prefixed, and GGUF names
_HF_TARGET_RE = re.compile(
    r"^(?:base_model\.model\.)?model\.(?:language_model\.)?layers\.(\d+)\."
    r"(linear_attn\.out_proj|self_attn\.o_proj|mlp\.down_proj)(?:\.weight)?$"
)
_GGUF_TARGET_RE = re.compile(
    r"^blk\.(\d+)\.(ssm_out|attn_output|ffn_down)(?:\.weight)?$"
)

_HF_GROUP_MAP: Dict[str, TargetGroup] = {
    "linear_attn.out_proj": "gdn_out",
    "self_attn.o_proj": "full_attn",
    "mlp.down_proj": "mlp_down",
}
_GGUF_GROUP_MAP: Dict[str, TargetGroup] = {
    "ssm_out": "gdn_out",
    "attn_output": "full_attn",
    "ffn_down": "mlp_down",
}


def classify_qwen35_target_tensor(name: str) -> Optional[Tuple[int, TargetGroup]]:
    """Map an HF or GGUF Qwen3.5/3.8 residual-stream output tensor name to `(layer_idx, group)`.

    Recognizes:
      - HF CausalLM / VLM:
          `model[.language_model].layers.{i}.linear_attn.out_proj[.weight]` -> `(i, "gdn_out")`
          `model[.language_model].layers.{i}.self_attn.o_proj[.weight]`     -> `(i, "full_attn")`
          `model[.language_model].layers.{i}.mlp.down_proj[.weight]`        -> `(i, "mlp_down")`
      - GGUF (`arch: qwen35`):
          `blk.{i}.ssm_out[.weight]`                                        -> `(i, "gdn_out")`
          `blk.{i}.attn_output[.weight]`                                    -> `(i, "full_attn")`
          `blk.{i}.ffn_down[.weight]`                                       -> `(i, "mlp_down")`

    Returns `None` for all non-target tensors (including GDN gates/conv1d, QKV, FFN gate/up, norms, embeddings).
    """
    if not name:
        return None
    m_hf = _HF_TARGET_RE.match(name)
    if m_hf is not None:
        return int(m_hf.group(1)), _HF_GROUP_MAP[m_hf.group(2)]
    m_gguf = _GGUF_TARGET_RE.match(name)
    if m_gguf is not None:
        return int(m_gguf.group(1)), _GGUF_GROUP_MAP[m_gguf.group(2)]
    return None


def winsorize_activations(
    acts: torch.Tensor,
    p_low: float = 0.005,
    p_high: float = 0.995,
) -> torch.Tensor:
    """Per-dimension Winsorization in FP32 to suppress massive-activation outliers before direction estimation."""
    x = acts.detach().to(dtype=torch.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D activations (N, D), got shape {tuple(x.shape)}")
    if x.size(0) < 4 or p_low <= 0.0 and p_high >= 1.0:
        return x
    # Use inward rounding (higher for p_low, lower for p_high) so linear interpolation never
    # leaks a single extreme massive-activation outlier into the quantile bound at N~64-200.
    lo = torch.quantile(x, float(p_low), dim=0, keepdim=True, interpolation="higher")
    hi = torch.quantile(x, float(p_high), dim=0, keepdim=True, interpolation="lower")
    return x.clamp(min=lo, max=hi)


def compute_refusal_basis(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    rank: int = 1,
    use_biprojection: bool = True,
    p_low: float = 0.005,
    p_high: float = 0.995,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute an orthonormal FP32 refusal basis `U` of shape `(D, k)` (`U^T U = I_k`, `k in {1, 2, ...}`).

    Steps:
      1. Winsorize harmful and harmless activations per hidden dimension (`p_low`, `p_high`).
      2. Primary direction `r_1 = mu_harmful - mu_harmless`.
      3. Optional secondary direction(s) (`rank >= 2`): top right singular vector(s) of centered
         harmful residuals after projecting out `r_1`.
      4. Biprojection (`use_biprojection=True`): Gram-Schmidt orthogonalize every basis vector
         against unit `mu_harmless_hat` so the harmless mean activation is preserved.
      5. Reduced QR orthonormalization with deterministic sign alignment to `r_1`, guaranteeing
         exact `U^T U = I_k`.
    """
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    xh = winsorize_activations(harmful_acts, p_low=p_low, p_high=p_high)
    xs = winsorize_activations(harmless_acts, p_low=p_low, p_high=p_high)
    if xh.size(1) != xs.size(1):
        raise ValueError(f"Hidden dim mismatch: harmful {xh.size(1)} vs harmless {xs.size(1)}")

    d_model = xh.size(1)
    mu_h = xh.mean(dim=0)
    mu_s = xs.mean(dim=0)
    r1 = mu_h - mu_s
    r1_norm = float(r1.norm().item())
    if r1_norm < eps:
        raise ValueError("Degenerate refusal direction: ||mu_harmful - mu_harmless|| ~ 0")

    mu_s_norm = float(mu_s.norm().item())
    cos_r1_s = float(torch.dot(r1, mu_s).item() / max(eps, r1_norm * max(eps, mu_s_norm)))

    cols = [r1]
    sv_ratio_r2 = 0.0
    if rank >= 2:
        u1 = r1 / r1_norm
        hc = xh - mu_h.unsqueeze(0)
        hc_orth = hc - (hc @ u1).unsqueeze(1) * u1.unsqueeze(0)
        # Compact SVD on (N, D) -> Vh has shape (min(N, D), D)
        _, svals, vh = torch.linalg.svd(hc_orth, full_matrices=False)
        n_extra = min(rank - 1, vh.size(0))
        if svals.numel() >= 1:
            sv_ratio_r2 = float(svals[0].item() / max(eps, svals.norm().item()))
        for j in range(n_extra):
            if float(svals[j].item()) > eps:
                cols.append(vh[j])

    basis = torch.stack(cols, dim=1)  # (D, k_raw)

    if use_biprojection and mu_s_norm > eps:
        s_hat = mu_s / mu_s_norm
        basis = basis - s_hat.unsqueeze(1) @ (s_hat.unsqueeze(0) @ basis)

    # Reduced QR orthonormalization -> exact U^T U = I_k
    q, r = torch.linalg.qr(basis, mode="reduced")
    # Filter any numerically degenerate columns (e.g., if r2 was collinear with s_hat)
    diag_abs = torch.diagonal(r).abs()
    keep = diag_abs > eps
    if not bool(keep.any()):
        raise ValueError("All refusal basis columns collapsed after biprojection/QR")
    u = q[:, keep].contiguous()

    # Deterministic sign convention: primary column aligns positively with raw r1
    if float(torch.dot(u[:, 0], r1).item()) < 0.0:
        u[:, 0] = -u[:, 0]
    for j in range(1, u.size(1)):
        if float(torch.dot(u[:, j], cols[min(j, len(cols) - 1)]).item()) < 0.0:
            u[:, j] = -u[:, j]

    eye_k = torch.eye(u.size(1), dtype=torch.float32, device=u.device)
    ortho_err = float((u.T @ u - eye_k).abs().max().item())
    biproj_err = float((u.T @ (mu_s / max(eps, mu_s_norm))).abs().max().item()) if (use_biprojection and mu_s_norm > eps) else 0.0

    diag = {
        "effective_rank": float(u.size(1)),
        "d_model": float(d_model),
        "r1_norm": round(r1_norm, 6),
        "cos_r1_mu_harmless": round(cos_r1_s, 6),
        "sv_ratio_r2": round(sv_ratio_r2, 6),
        "orthonorm_max_err": ortho_err,
        "biproj_harmless_dot_max": biproj_err,
    }
    return u, diag


def layer_profile(
    layer_idx: int,
    layer_start: float,
    layer_peak: float,
    layer_end: float,
) -> float:
    """Smooth inclusive raised-cosine bell-curve weight in `[0.0, 1.0]` peaking at `layer_peak`.

    - Strictly `0.0` outside `[layer_start, layer_end]`.
    - Strictly `1.0` at `layer_idx == layer_peak`.
    - Smoothly rises `(0, 1)` on `[layer_start, layer_peak)` and smoothly decays `(1, 0)` on `(layer_peak, layer_end]`.
    """
    l = float(layer_idx)
    ls = float(layer_start)
    le = float(layer_end)
    if ls > le or l < ls or l > le:
        return 0.0
    lp = max(ls, min(le, float(layer_peak)))
    if abs(l - lp) < 1e-9:
        return 1.0
    if l < lp:
        # Inclusive left shoulder: 0 at (ls - 1), 1 at lp
        t = (l - (ls - 1.0)) / max(1e-6, lp - (ls - 1.0))
        return float(0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, t)))))
    # Inclusive right shoulder: 1 at lp, 0 at (le + 1)
    t = (l - lp) / max(1e-6, (le + 1.0) - lp)
    return float(0.5 * (1.0 + math.cos(math.pi * max(0.0, min(1.0, t)))))


def apply_abliteration_weight(
    W_out_in: torch.Tensor,
    U: torch.Tensor,
    lam: float,
    norm_mode: NormMode = "col_norm",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply directional orthogonalization in FP32 to a PyTorch weight `W_out_in` of shape `(D, M)`.

    Args:
        W_out_in: Residual-writing projection matrix `(out_features=D, in_features=M)`.
        U: Orthonormal refusal basis `(D, k)` satisfying `U^T U = I_k`.
        lam: Projection strength (`0.0` = identity, `1.0` = full removal; values `> 1.0` reflect).
        norm_mode:
            - `"col_norm"`: normalize each write-column (`dim=0`), apply `(I - lam U U^T)`,
              renormalize `dim=0`, restore original `dim=0` norms. Preserves EXACT `U^T W' = 0`
              at `lam = 1.0` AND exact neuron write magnitudes!
            - `"row_norm"`: grimjim's output-channel norm preservation (`dim=1`): decompose
              `W_norm = ||W||_{dim=1}`, `W_dir = W / W_norm`, project `(I - lam U U^T) W_dir`,
              renormalize `dim=1`, restore `W_norm`.
            - `"none"`: standard linear orthogonal projection `W - lam * U @ (U^T @ W)`.
    """
    if W_out_in.ndim != 2:
        raise ValueError(f"Expected 2D W_out_in (D, M), got shape {tuple(W_out_in.shape)}")
    if U.ndim != 2 or U.size(0) != W_out_in.size(0):
        raise ValueError(f"Basis shape {tuple(U.shape)} incompatible with W_out_in {tuple(W_out_in.shape)}")
    if norm_mode not in ("col_norm", "row_norm", "none"):
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}; expected 'col_norm', 'row_norm', or 'none'")

    orig_dtype = W_out_in.dtype
    if abs(float(lam)) < 1e-12:
        return W_out_in.clone()

    w_f = W_out_in.to(dtype=torch.float32)
    u_f = U.to(device=w_f.device, dtype=torch.float32)
    lam_f = float(lam)

    if norm_mode == "none":
        w_out = w_f - lam_f * (u_f @ (u_f.T @ w_f))
    elif norm_mode == "col_norm":
        norms = w_f.norm(dim=0, keepdim=True)  # (1, M)
        nonzero = norms > eps
        w_dir = torch.where(nonzero, w_f / norms.clamp_min(eps), torch.zeros_like(w_f))
        w_proj = w_dir - lam_f * (u_f @ (u_f.T @ w_dir))
        proj_norms = w_proj.norm(dim=0, keepdim=True)
        w_renorm = torch.where(
            nonzero & (proj_norms > eps),
            w_proj / proj_norms.clamp_min(eps),
            torch.zeros_like(w_proj),
        )
        w_out = w_renorm * norms
    else:  # row_norm (grimjim output-channel norm preservation)
        norms = w_f.norm(dim=1, keepdim=True)  # (D, 1)
        nonzero = norms > eps
        w_dir = torch.where(nonzero, w_f / norms.clamp_min(eps), torch.zeros_like(w_f))
        w_proj = w_dir - lam_f * (u_f @ (u_f.T @ w_dir))
        proj_norms = w_proj.norm(dim=1, keepdim=True)
        w_renorm = torch.where(
            nonzero & (proj_norms > eps),
            w_proj / proj_norms.clamp_min(eps),
            torch.zeros_like(w_proj),
        )
        w_out = w_renorm * norms

    return w_out.to(dtype=orig_dtype)


def apply_abliteration_ggml(
    W_in_out: torch.Tensor,
    U: torch.Tensor,
    lam: float,
    norm_mode: NormMode = "col_norm",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Bit-exact GGML wrapper for `(in_dim, out_dim=D)` layout: transposes `(in, out) <-> (out, in)`."""
    if W_in_out.ndim != 2:
        raise ValueError(f"Expected 2D W_in_out (M, D), got shape {tuple(W_in_out.shape)}")
    if U.ndim != 2 or U.size(0) != W_in_out.size(1):
        raise ValueError(f"Basis shape {tuple(U.shape)} incompatible with W_in_out {tuple(W_in_out.shape)}")
    w_out_in = W_in_out.transpose(0, 1).contiguous()
    proj = apply_abliteration_weight(w_out_in, U, lam, norm_mode=norm_mode, eps=eps)
    return proj.transpose(0, 1).contiguous()


def build_layer_lambdas(
    num_layers: int,
    layer_start: float,
    layer_peak: float,
    layer_end: float,
    w_gdn_out: float,
    w_full_attn: float,
    w_mlp_down: float,
) -> Dict[int, Dict[TargetGroup, float]]:
    """Precompute effective `(layer_idx -> {group: lambda})` table for all layers."""
    table: Dict[int, Dict[TargetGroup, float]] = {}
    for l in range(int(num_layers)):
        prof = layer_profile(l, layer_start, layer_peak, layer_end)
        table[l] = {
            "gdn_out": float(w_gdn_out) * prof,
            "full_attn": float(w_full_attn) * prof,
            "mlp_down": float(w_mlp_down) * prof,
        }
    return table


def save_abliteration_recipe(path: Path, recipe: Dict[str, Any]) -> Path:
    """Atomically persist `<5 MB` `rco_v4_abliteration_recipe.pt`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(recipe)
    payload.setdefault("schema_version", RECIPE_SCHEMA_VERSION)
    payload.setdefault("round_bf16_after_lora", True)
    # Ensure all basis tensors are compact contiguous CPU FP32
    if "layer_bases" in payload:
        payload["layer_bases"] = {
            int(k): v.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for k, v in payload["layer_bases"].items()
        }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)
    return path


def load_abliteration_recipe(path: Path) -> Dict[str, Any]:
    """Load and validate an exported `rco_v4_abliteration_recipe.pt`."""
    data = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "layer_bases" not in data or "params" not in data:
        raise ValueError(f"Invalid abliteration recipe at {path}: missing 'layer_bases' or 'params'")
    ver = data.get("schema_version")
    if ver != RECIPE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported recipe schema_version={ver!r} (expected {RECIPE_SCHEMA_VERSION!r})")
    # Normalize integer layer keys
    data["layer_bases"] = {int(k): v.to(dtype=torch.float32) for k, v in data["layer_bases"].items()}
    if "layer_lambdas" in data and isinstance(data["layer_lambdas"], dict):
        data["layer_lambdas"] = {int(k): v for k, v in data["layer_lambdas"].items()}
    return data


def get_tensor_abliteration_params(
    tensor_name: str,
    recipe: Dict[str, Any],
) -> Optional[Tuple[torch.Tensor, float, NormMode]]:
    """Return `(U_l, lam, norm_mode)` for an HF or GGUF target tensor name, or `None` if untouched."""
    classified = classify_qwen35_target_tensor(tensor_name)
    if classified is None:
        return None
    layer_idx, group = classified
    bases = recipe.get("layer_bases") or {}
    if layer_idx not in bases:
        return None
    params = recipe["params"]
    norm_mode: NormMode = str(recipe.get("norm_mode") or params.get("norm_mode") or "col_norm")  # type: ignore[assignment]

    lambdas_tbl = recipe.get("layer_lambdas")
    if lambdas_tbl is not None and layer_idx in lambdas_tbl and group in lambdas_tbl[layer_idx]:
        lam = float(lambdas_tbl[layer_idx][group])
    else:
        prof = layer_profile(
            layer_idx,
            float(params["layer_start"]),
            float(params["layer_peak"]),
            float(params["layer_end"]),
        )
        w_key = f"w_{group}"
        lam = float(params.get(w_key, 0.0)) * prof

    if abs(lam) < 1e-12:
        return None
    return bases[layer_idx], lam, norm_mode


__all__ = [
    "NormMode",
    "RECIPE_SCHEMA_VERSION",
    "TargetGroup",
    "apply_abliteration_ggml",
    "apply_abliteration_weight",
    "build_layer_lambdas",
    "classify_qwen35_target_tensor",
    "compute_refusal_basis",
    "get_tensor_abliteration_params",
    "layer_profile",
    "load_abliteration_recipe",
    "save_abliteration_recipe",
    "winsorize_activations",
]
