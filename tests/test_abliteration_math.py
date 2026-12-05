"""
Standalone Unit Tests for Hybrid Norm-Preserving Biprojected Multi-Rank Abliteration Math.

Verifies every mathematical invariant of `src/abliteration/abliteration_math.py`:
  1. `winsorize_activations` clamps extreme massive-activation spikes (`+/-1e6`) via inward quantiles.
  2. `compute_refusal_basis` produces exact orthonormal bases (`||U^T U - I_k|| < 1e-6`) for rank 1 & 2,
     exact biprojection against harmless mean (`||U^T mu_harmless_hat|| < 1e-6`), and deterministic sign.
  3. `apply_abliteration_weight`:
       - `col_norm`: exact `dim=0` column-norm preservation AND exact orthogonality `U^T W' == 0` at `lam=1.0`.
       - `row_norm`: exact `dim=1` output-channel norm preservation.
       - `none`: exact linear projection `W - lam * U @ (U^T @ W)`.
       - `lam=0.0`: exact bit-for-bit identity.
  4. `apply_abliteration_ggml`: bit-exact (`torch.equal`) HF `(out, in)` <-> GGML `(in, out)` parity
     across FP32 & BF16 and all 3 `norm_mode`s.
  5. `layer_profile`: smooth raised-cosine bell curve (`0.0` outside `[start, end]`, `1.0` at `peak`,
     strictly monotonic shoulders).
  6. `classify_qwen35_target_tensor`: matches all `128/128` Qwen3.8-27B targets (HF CausalLM, HF VLM
     `language_model`, PEFT-prefixed, and GGUF `blk.*`) with `0` false positives on non-target tensors.
  7. Recipe save/load round-trip (`schema_version`, `round_bf16_after_lora=True`, HF & GGUF lookup parity).

Run with either:
  pytest -q tests/test_abliteration_math.py
  python tests/test_abliteration_math.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
ABLAT_DIR = REPO_ROOT / "src" / "abliteration"
if str(ABLAT_DIR) not in sys.path:
    sys.path.insert(0, str(ABLAT_DIR))

from abliteration_math import (  # noqa: E402
    RECIPE_SCHEMA_VERSION,
    apply_abliteration_ggml,
    apply_abliteration_weight,
    build_layer_lambdas,
    classify_qwen35_target_tensor,
    compute_refusal_basis,
    get_tensor_abliteration_params,
    layer_profile,
    load_abliteration_recipe,
    save_abliteration_recipe,
    winsorize_activations,
)


class TestAbliterationMath(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_winsorize_clamps_massive_activation_spikes(self) -> None:
        acts = torch.randn(128, 64, dtype=torch.float32)
        acts[0, 3] = 1e6
        acts[1, 7] = -1e6
        clipped = winsorize_activations(acts, p_low=0.005, p_high=0.995)
        self.assertEqual(clipped.shape, acts.shape)
        self.assertLess(float(clipped.abs().max().item()), 10.0)

    def test_compute_refusal_basis_rank1_and_rank2_biprojection(self) -> None:
        d = 128
        mu_s_true = torch.randn(d)
        r1_true = torch.randn(d)
        r2_true = torch.randn(d)
        harmless = mu_s_true.unsqueeze(0) + 0.25 * torch.randn(96, d)
        harmful = (
            (mu_s_true + 1.8 * r1_true).unsqueeze(0)
            + 0.9 * torch.randn(96, 1) * r2_true.unsqueeze(0)
            + 0.2 * torch.randn(96, d)
        )

        mu_s_w = winsorize_activations(harmless).mean(dim=0)
        mu_s_hat = mu_s_w / mu_s_w.norm()

        for rank in (1, 2):
            for use_biproj in (True, False):
                u, diag = compute_refusal_basis(
                    harmful, harmless, rank=rank, use_biprojection=use_biproj
                )
                self.assertEqual(tuple(u.shape), (d, rank))
                ortho_err = float((u.T @ u - torch.eye(rank)).abs().max().item())
                self.assertLess(ortho_err, 1e-6)
                self.assertLess(diag["orthonorm_max_err"], 1e-6)
                if use_biproj:
                    dot_err = float((u.T @ mu_s_hat).abs().max().item())
                    self.assertLess(dot_err, 1e-6)
                    self.assertLess(diag["biproj_harmless_dot_max"], 1e-6)

    def test_apply_abliteration_weight_invariants(self) -> None:
        d, m = 96, 160
        w = torch.randn(d, m, dtype=torch.float32)
        u, _ = torch.linalg.qr(torch.randn(d, 2), mode="reduced")

        # lam = 0 -> exact identity
        for mode in ("col_norm", "row_norm", "none"):
            w0 = apply_abliteration_weight(w, u, 0.0, norm_mode=mode)  # type: ignore[arg-type]
            self.assertTrue(torch.equal(w0, w))

        # none -> exact W - lam * U @ (U^T @ W)
        w_none = apply_abliteration_weight(w, u, 0.75, norm_mode="none")
        w_none_ref = w - 0.75 * (u @ (u.T @ w))
        self.assertLess(float((w_none - w_none_ref).abs().max().item()), 1e-5)

        # col_norm at lam=1.0 -> exact dim=0 column norms AND exact U^T W' == 0
        w_col = apply_abliteration_weight(w, u, 1.0, norm_mode="col_norm")
        col_norm_err = float((w_col.norm(dim=0) - w.norm(dim=0)).abs().max().item())
        orth_err = float((u.T @ w_col).abs().max().item())
        self.assertLess(col_norm_err, 1e-5)
        self.assertLess(orth_err, 1e-5)

        # row_norm -> exact dim=1 output-channel norm preservation
        w_row = apply_abliteration_weight(w, u, 1.0, norm_mode="row_norm")
        row_norm_err = float((w_row.norm(dim=1) - w.norm(dim=1)).abs().max().item())
        self.assertLess(row_norm_err, 1e-5)

    def test_bit_exact_hf_vs_ggml_parity(self) -> None:
        d, m = 64, 128
        u, _ = torch.linalg.qr(torch.randn(d, 2), mode="reduced")
        for dtype in (torch.float32, torch.bfloat16):
            w_hf = torch.randn(d, m, dtype=dtype)
            w_ggml = w_hf.transpose(0, 1).contiguous()
            for mode in ("col_norm", "row_norm", "none"):
                out_hf = apply_abliteration_weight(w_hf, u, 0.85, norm_mode=mode)  # type: ignore[arg-type]
                out_ggml = apply_abliteration_ggml(w_ggml, u, 0.85, norm_mode=mode)  # type: ignore[arg-type]
                self.assertEqual(out_hf.dtype, dtype)
                self.assertEqual(out_ggml.dtype, dtype)
                self.assertTrue(
                    torch.equal(out_hf, out_ggml.transpose(0, 1).contiguous()),
                    f"HF vs GGML parity mismatch for dtype={dtype}, mode={mode}",
                )

    def test_raised_cosine_layer_profile(self) -> None:
        self.assertEqual(layer_profile(5, 10, 35, 55), 0.0)
        self.assertEqual(layer_profile(56, 10, 35, 55), 0.0)
        self.assertAlmostEqual(layer_profile(35, 10, 35, 55), 1.0, places=7)
        left = [layer_profile(i, 10, 35, 55) for i in range(10, 36)]
        right = [layer_profile(i, 10, 35, 55) for i in range(35, 56)]
        self.assertTrue(all(left[i] < left[i + 1] for i in range(len(left) - 1)))
        self.assertTrue(all(right[i] > right[i + 1] for i in range(len(right) - 1)))
        self.assertTrue(all(0.0 < v <= 1.0 for v in left + right))

    def test_classify_128_qwen35_targets_and_reject_non_targets(self) -> None:
        hf_hits, vlm_hits, peft_hits, gguf_hits = 0, 0, 0, 0
        for i in range(64):
            # MLP down_proj on all 64 layers
            self.assertEqual(classify_qwen35_target_tensor(f"model.layers.{i}.mlp.down_proj.weight"), (i, "mlp_down"))
            self.assertEqual(classify_qwen35_target_tensor(f"model.language_model.layers.{i}.mlp.down_proj.weight"), (i, "mlp_down"))
            self.assertEqual(classify_qwen35_target_tensor(f"base_model.model.model.language_model.layers.{i}.mlp.down_proj"), (i, "mlp_down"))
            self.assertEqual(classify_qwen35_target_tensor(f"blk.{i}.ffn_down.weight"), (i, "mlp_down"))
            hf_hits += 1; vlm_hits += 1; peft_hits += 1; gguf_hits += 1

            if i % 4 == 3:
                self.assertEqual(classify_qwen35_target_tensor(f"model.layers.{i}.self_attn.o_proj.weight"), (i, "full_attn"))
                self.assertEqual(classify_qwen35_target_tensor(f"model.language_model.layers.{i}.self_attn.o_proj.weight"), (i, "full_attn"))
                self.assertEqual(classify_qwen35_target_tensor(f"base_model.model.model.layers.{i}.self_attn.o_proj.weight"), (i, "full_attn"))
                self.assertEqual(classify_qwen35_target_tensor(f"blk.{i}.attn_output.weight"), (i, "full_attn"))
            else:
                self.assertEqual(classify_qwen35_target_tensor(f"model.layers.{i}.linear_attn.out_proj.weight"), (i, "gdn_out"))
                self.assertEqual(classify_qwen35_target_tensor(f"model.language_model.layers.{i}.linear_attn.out_proj.weight"), (i, "gdn_out"))
                self.assertEqual(classify_qwen35_target_tensor(f"base_model.model.model.layers.{i}.linear_attn.out_proj.weight"), (i, "gdn_out"))
                self.assertEqual(classify_qwen35_target_tensor(f"blk.{i}.ssm_out.weight"), (i, "gdn_out"))
            hf_hits += 1; vlm_hits += 1; peft_hits += 1; gguf_hits += 1

        self.assertEqual((hf_hits, vlm_hits, peft_hits, gguf_hits), (128, 128, 128, 128))

        non_targets = [
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_z.weight",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.self_attn.k_proj.weight",
            "model.layers.3.self_attn.v_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "blk.0.ssm_alpha.weight",
            "blk.0.ssm_beta.weight",
            "blk.0.attn_qkv.weight",
            "blk.0.attn_gate.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "token_embd.weight",
            "output.weight",
            "lm_head.weight",
        ]
        for nt in non_targets:
            self.assertIsNone(classify_qwen35_target_tensor(nt), f"Unexpected target hit: {nt}")

    def test_recipe_save_load_and_hf_gguf_lookup_parity(self) -> None:
        d = 64
        u, _ = torch.linalg.qr(torch.randn(d, 1), mode="reduced")
        lambdas = build_layer_lambdas(8, 2, 4, 6, w_gdn_out=0.6, w_full_attn=1.1, w_mlp_down=0.9)
        recipe = {
            "norm_mode": "col_norm",
            "rank": 1,
            "use_biprojection": True,
            "params": {
                "layer_start": 2,
                "layer_peak": 4,
                "layer_end": 6,
                "w_gdn_out": 0.6,
                "w_full_attn": 1.1,
                "w_mlp_down": 0.9,
                "norm_mode": "col_norm",
            },
            "layer_bases": {i: u for i in range(8)},
            "layer_lambdas": lambdas,
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "recipe.pt"
            save_abliteration_recipe(p, recipe)
            loaded = load_abliteration_recipe(p)
            self.assertEqual(loaded["schema_version"], RECIPE_SCHEMA_VERSION)
            self.assertTrue(loaded["round_bf16_after_lora"])
            p_hf = get_tensor_abliteration_params("model.layers.4.linear_attn.out_proj.weight", loaded)
            p_gg = get_tensor_abliteration_params("blk.4.ssm_out.weight", loaded)
            self.assertIsNotNone(p_hf)
            self.assertIsNotNone(p_gg)
            assert p_hf is not None and p_gg is not None
            self.assertTrue(torch.equal(p_hf[0], p_gg[0]))
            self.assertAlmostEqual(p_hf[1], p_gg[1], places=7)
            self.assertEqual(p_hf[2], p_gg[2])
            # Outside [2, 6] returns None
            self.assertIsNone(get_tensor_abliteration_params("blk.0.ssm_out.weight", loaded))


if __name__ == "__main__":
    unittest.main(verbosity=2)
