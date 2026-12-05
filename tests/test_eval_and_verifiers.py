"""
Unit & Integration Tests for RL Verifiers, DRE Baseline Isolation, Canonical Eval Helpers,
Paired McNemar Statistics, and `llama-perplexity` KLD Parsing.

Covers:
  1. `src/rl/s3_verifiers.py`: math equivalence (boxed, fractions, symbolic SymPy),
     code execution sandbox + AST safety blocking (`import os`), DRE verbose-loop trimming,
     and DAPO soft overlong reward shaping.
  2. `src/rl/run_s3_gdn_sapo.py`: DRE group-baseline isolation (verifying `r_mean` is
     computed strictly over real on-policy rollouts and DRE edits receive `advantage == 0.0`).
  3. `src/eval/paired_mcnemar.py`: exact two-sided binomial McNemar p-values + live
     integration test across all 7 models under `results/canonical_eval/per_item/`.
  4. `src/eval/run_p0_full_eval.py`: `assemble_humaneval_code` (preserving imports & helpers),
     `_strip_thinking`, and `_reconstruct_message_content` (`reasoning_content` fallback).
  5. `src/eval/bench_kld_quant_compare.py`: `_parse_kld_output` across modern `±`, legacy `+/-`,
     and UTF-8 mojibake `Â±` `llama-perplexity` output formats.

Run with:
  pytest -v tests/test_eval_and_verifiers.py
  python tests/test_eval_and_verifiers.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
for sub in (REPO_ROOT / "src" / "rl", REPO_ROOT / "src" / "eval"):
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

import bench_kld_quant_compare as kld_mod  # noqa: E402
import paired_mcnemar as mcnemar_mod  # noqa: E402
import run_p0_full_eval as eval_mod  # noqa: E402
import s3_verifiers  # noqa: E402


class TestS3Verifiers(unittest.TestCase):
    def test_math_verifier_numeric_fraction_and_symbolic(self) -> None:
        pred = s3_verifiers.extract_math_answer(r"Therefore the answer is \boxed{42}.")
        ok, _ = s3_verifiers.verify_math_answer(pred, "42")
        self.assertTrue(ok)

        ok_frac, _ = s3_verifiers.verify_math_answer(s3_verifiers.extract_math_answer(r"\boxed{\frac{1}{2}}"), "0.5")
        self.assertTrue(ok_frac)

        ok_sym, _ = s3_verifiers.verify_math_answer(s3_verifiers.extract_math_answer(r"\boxed{(x - 1)(x + 1)}"), "x^2 - 1")
        self.assertTrue(ok_sym)

        ok_wrong, _ = s3_verifiers.verify_math_answer(s3_verifiers.extract_math_answer(r"\boxed{41}"), "42")
        self.assertFalse(ok_wrong)

    def test_code_verifier_pass_fail_and_ast_safety(self) -> None:
        good = "```python\ndef add_two(a, b):\n    return a + b\n```"
        ok, _ = s3_verifiers.verify_code_solution(good, ["assert add_two(2, 3) == 5", "assert add_two(-1, 1) == 0"])
        self.assertTrue(ok)

        bad = "```python\ndef add_two(a, b):\n    return a - b\n```"
        ok_bad, _ = s3_verifiers.verify_code_solution(bad, ["assert add_two(2, 3) == 5"])
        self.assertFalse(ok_bad)

        unsafe = "```python\nimport os\ndef add_two(a, b):\n    return a + b\n```"
        ok_unsafe, reason = s3_verifiers.verify_code_solution(unsafe, ["assert add_two(2, 3) == 5"])
        self.assertFalse(ok_unsafe)
        self.assertIn("blocked_import", reason.lower())

    def test_dre_trims_verbose_verification_loop_and_preserves_answer(self) -> None:
        verbose = (
            "<think>\n"
            "Step 1: Compute 6 * 7 = 42. Thus the answer is 42.\n"
            + "Wait, let me double check that multiplication again carefully to be completely sure. " * 6
            + "Actually, let me re-check every single digit once more just in case. " * 4
            + "\n</think>\n\n\\boxed{42}"
        )
        edited, saved = s3_verifiers.apply_dre_think_edit(verbose, domain="math", passed=True)
        self.assertIsNotNone(edited)
        assert edited is not None
        self.assertGreater(saved, 0)
        self.assertLess(len(edited), len(verbose))
        self.assertIn(r"\boxed{42}", edited)
        ok, _ = s3_verifiers.verify_math_answer(
            s3_verifiers.extract_math_answer(s3_verifiers.strip_thinking(edited)), "42"
        )
        self.assertTrue(ok)

        # Failed rollouts must never be DRE-edited
        none_edit, zero_saved = s3_verifiers.apply_dre_think_edit(verbose, domain="math", passed=False)
        self.assertIsNone(none_edit)
        self.assertEqual(zero_saved, 0)

    def test_overlong_soft_reward_shaping(self) -> None:
        item = {"id": "m1", "domain": "math", "meta": {"gold": "42"}}
        ans = "<think>\n6*7=42\n</think>\n\\boxed{42}"
        s_short = s3_verifiers.score_rollout(item, ans, completion_tokens=500, l_max=2048, l_cache=512, overlong_lambda=0.5)
        s_mid = s3_verifiers.score_rollout(item, ans, completion_tokens=1792, l_max=2048, l_cache=512, overlong_lambda=0.5)
        s_max = s3_verifiers.score_rollout(item, ans, completion_tokens=2048, l_max=2048, l_cache=512, overlong_lambda=0.5)
        self.assertAlmostEqual(s_short["shaped_reward"], 1.0, places=6)
        self.assertAlmostEqual(s_mid["shaped_reward"], 0.75, places=6)
        self.assertAlmostEqual(s_max["shaped_reward"], 0.5, places=6)


class TestDREBaselineIsolation(unittest.TestCase):
    def test_dre_does_not_bias_drgrpo_group_baseline(self) -> None:
        # Lightweight dummy tokenizer implementing only decode/encode/eos_token_id
        class _DummyTok:
            eos_token_id = 1

            def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
                return [10 + (b % 200) for b in text.encode("utf-8")]

            def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
                return ""

        import run_s3_gdn_sapo as rl_mod  # noqa: E402

        tok = _DummyTok()
        item = {"id": "m_dre", "domain": "math", "enable_thinking": True, "meta": {"gold": "42"}}
        verbose_ok = (
            "Step 1: Compute 6 * 7 = 42. Thus the answer is 42.\n"
            + "Wait, let me double check that multiplication carefully to be completely sure. " * 6
            + "Actually, let me re-check every single digit once more just in case. " * 4
            + "\n</think>\n\\boxed{42}"
        )
        wrong_text = "Let me guess 99.\n</think>\n\\boxed{99}"

        # Patch _decode_completion_for_scoring cleanly for the unit test
        orig_decode = rl_mod._decode_completion_for_scoring
        try:
            rl_mod._decode_completion_for_scoring = lambda _t, ids, _p, _th: (
                f"<think>\n{verbose_ok}" if ids[0] == 100 else f"<think>\n{wrong_text}"
            )
            raw_rollouts = [
                ([100] * 1800, None, False),  # verbose correct -> triggers DRE!
                ([200] * 300, None, False),   # wrong -> reward 0.0
            ]
            samples, st = rl_mod._finalize_group_with_dre_and_drgrpo(
                item=item,
                prompt_str="<|im_start|>assistant\n<think>\n",
                prompt_ids=[1, 2, 3],
                raw_rollouts=raw_rollouts,
                tokenizer=tok,
                s3_verifiers=s3_verifiers,
                l_max=2048,
                l_cache=512,
                overlong_lambda=0.5,
                max_verify_workers=2,
            )
        finally:
            rl_mod._decode_completion_for_scoring = orig_decode

        self.assertTrue(st["kept"])
        self.assertEqual(st["dre_injected"], 1)
        base_s = [s for s in samples if not s.is_dre]
        dre_s = [s for s in samples if s.is_dre]
        self.assertEqual(len(base_s), 2)
        self.assertEqual(len(dre_s), 1)
        # Group baseline MUST be strictly the mean of the 2 real on-policy rollouts -> sum of base advantages == 0.0
        self.assertAlmostEqual(sum(s.advantage for s in base_s), 0.0, places=6)
        self.assertAlmostEqual(
            st["mean_reward"],
            0.5 * (base_s[0].shaped_reward + base_s[1].shaped_reward),
            places=6,
        )
        # DRE sample MUST have advantage == 0.0 (decoupled into auxiliary RFT/NLL term)
        self.assertEqual(dre_s[0].advantage, 0.0)


class TestEvalAndKLD(unittest.TestCase):
    def test_humaneval_assembly_preserves_imports_and_helpers(self) -> None:
        prompt = (
            "from typing import List\n"
            "import math\n\n"
            "def encode_cyclic(s: str) -> str:\n"
            "    return s[::-1]\n\n"
            "def decode_cyclic(s: str) -> str:\n"
            '    """Decode string."""\n'
        )
        completion = (
            "```python\n"
            "def decode_cyclic(s: str) -> str:\n"
            "    return encode_cyclic(s)\n"
            "```"
        )
        assembled = eval_mod.assemble_humaneval_code(prompt, completion, "decode_cyclic")
        self.assertIn("from typing import List", assembled)
        self.assertIn("import math", assembled)
        self.assertIn("def encode_cyclic", assembled)
        self.assertIn("def decode_cyclic", assembled)

        # Body-only completion without `def` gets cleanly indented under prompt
        body_only = "return encode_cyclic(s)"
        assembled_body = eval_mod.assemble_humaneval_code(prompt, body_only, "decode_cyclic")
        self.assertIn("    return encode_cyclic(s)", assembled_body)

    def test_reasoning_content_reconstruction_and_strip(self) -> None:
        # 1. Server split reasoning into `reasoning_content` + final answer in `content`
        rec = eval_mod._reconstruct_message_content(
            {"reasoning_content": "Let me calculate 2+2=4.", "content": "Final Answer: B"}
        )
        self.assertEqual(eval_mod._strip_thinking(rec), "Final Answer: B")

        # 2. Truncated mid-think: reasoning present, content empty -> `_strip_thinking` returns ""
        rec_trunc = eval_mod._reconstruct_message_content(
            {"reasoning_content": "Still reasoning forever...", "content": ""}
        )
        self.assertEqual(eval_mod._strip_thinking(rec_trunc), "")

        # 3. Standard inline `<think>...</think>` untouched
        rec_inline = eval_mod._reconstruct_message_content(
            {"content": "<think>Step 1</think>\nFinal Answer: C"}
        )
        self.assertEqual(eval_mod._strip_thinking(rec_inline), "Final Answer: C")

        # 4. Pre-filled opening `<think>` in prompt -> completion contains only closing `</think>`
        prefilled = "Step 1: 6 * 7 = 42.\n</think>\n\nFinal Answer: D"
        self.assertEqual(eval_mod._strip_thinking(prefilled), "Final Answer: D")

        # 5. `LlamaServerHandle` passes `--reasoning-format` cleanly and honors override/empty
        h_def = eval_mod.LlamaServerHandle(
            server_bin=Path("llama-server"), model_path=Path("m.gguf"), port=8095, log_path=Path("srv.log")
        )
        self.assertIn("--reasoning-format", h_def.cmd)
        self.assertEqual(h_def.cmd[h_def.cmd.index("--reasoning-format") + 1], "none")

        h_ds = eval_mod.LlamaServerHandle(
            server_bin=Path("llama-server"), model_path=Path("m.gguf"), port=8095, log_path=Path("srv.log"),
            reasoning_format="deepseek",
        )
        self.assertEqual(h_ds.cmd[h_ds.cmd.index("--reasoning-format") + 1], "deepseek")

        h_ext = eval_mod.LlamaServerHandle(
            server_bin=Path("llama-server"), model_path=Path("m.gguf"), port=8095, log_path=Path("srv.log"),
            reasoning_format="none", extra_args=["--reasoning-format", "auto"],
        )
        self.assertEqual(h_ext.cmd.count("--reasoning-format"), 1)
        self.assertEqual(h_ext.cmd[h_ext.cmd.index("--reasoning-format") + 1], "auto")

    def test_kld_parser_modern_legacy_and_mojibake(self) -> None:
        modern_stdout = """
====== Perplexity statistics ======
Mean PPL(Q)                   :   7.177511 ±   0.110358
Mean PPL(base)                :   6.769120 ±   0.104100
Mean ln(PPL(Q)/PPL(base))     :   0.058581 ±   0.002802
Mean PPL(Q)/PPL(base)         :   1.060331 ±   0.002971
Mean PPL(Q)-PPL(base)         :   0.408391 ±   0.020645

====== KL divergence statistics ======
Mean    KLD:   0.076756 ±   0.001095
Maximum KLD:   5.504574
99.0%   KLD:   0.733529
Median  KLD:   0.036245

====== Token probability statistics ======
RMS Δp    :  8.123 ± 0.145 %
Same top p: 88.004 ± 0.203 %
"""
        parsed = kld_mod._parse_kld_output(modern_stdout)
        self.assertAlmostEqual(parsed["ppl"], 7.177511, places=6)
        self.assertAlmostEqual(parsed["ppl_base"], 6.769120, places=6)
        self.assertAlmostEqual(parsed["ppl_ratio"], 1.060331, places=6)
        self.assertAlmostEqual(parsed["ppl_diff"], 0.408391, places=6)
        self.assertAlmostEqual(parsed["delta_ppl_pct"], 6.0331, places=3)
        self.assertAlmostEqual(parsed["mean_kld"], 0.076756, places=6)
        self.assertAlmostEqual(parsed["max_kld"], 5.504574, places=6)
        self.assertAlmostEqual(parsed["kld_p99"], 0.733529, places=6)
        self.assertAlmostEqual(parsed["kld_median"], 0.036245, places=6)
        self.assertAlmostEqual(parsed["rms_delta_p_pct"], 8.123, places=3)
        self.assertAlmostEqual(parsed["top1_agreement_pct"], 88.004, places=3)

        # Legacy ASCII `+/-` + mojibake `Â±`
        legacy_stdout = (
            "Final estimate: PPL = 7.1412 +/- 0.1094\n"
            "Mean KLD: 0.076662 Â± 0.001133\n"
            "Maximum KLD: 9.807286\n"
            "99% quantile: 0.732361\n"
            "Median KLD: 0.036742\n"
            "Same top p: 87.996% +/- 0.204%\n"
            "Delta PPL: +5.497%\n"
        )
        p_leg = kld_mod._parse_kld_output(legacy_stdout)
        self.assertAlmostEqual(p_leg["ppl"], 7.1412, places=4)
        self.assertAlmostEqual(p_leg["mean_kld"], 0.076662, places=6)
        self.assertAlmostEqual(p_leg["kld_p99"], 0.732361, places=6)
        self.assertAlmostEqual(p_leg["top1_agreement_pct"], 87.996, places=3)
        self.assertAlmostEqual(p_leg["delta_ppl_pct"], 5.497, places=3)

    def test_paired_mcnemar_exact_and_committed_results(self) -> None:
        self.assertEqual(mcnemar_mod.exact_mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_mod.exact_mcnemar_p(10, 0), 2.0 * (0.5 ** 10), places=9)
        self.assertAlmostEqual(mcnemar_mod.exact_mcnemar_p(23, 5), mcnemar_mod.exact_mcnemar_p(5, 23), places=12)
        self.assertLess(mcnemar_mod.exact_mcnemar_p(30, 2), 1e-6)

        per_item_dir = REPO_ROOT / "results" / "canonical_eval" / "per_item"
        out = mcnemar_mod.analyze_directory(per_item_dir, mcnemar_mod.DEFAULT_MODELS)
        self.assertEqual(len(out["models"]), 8)
        self.assertAlmostEqual(out["models"]["Base_11.2G"]["gpqa_acc"], 60.10, places=2)
        self.assertAlmostEqual(out["models"]["RCOv4_11.2G"]["gpqa_acc"], 74.24, places=2)
        self.assertAlmostEqual(out["models"]["RCOv4_Abliterated_noIQ2"]["gpqa_acc"], 68.69, places=2)
        self.assertAlmostEqual(out["models"]["RCOv4_Abliterated_noIQ2"]["humaneval_acc"], 91.46, places=2)
        self.assertAlmostEqual(out["models"]["RCOv4_Abliterated_noIQ2"]["ifb_think_strict"], 77.67, places=2)
        self.assertLess(out["pairs"]["RCOv4_11.2G vs Base_11.2G"]["GPQA"]["p_exact"], 1e-4)
        for m, vals in out["models"].items():
            self.assertGreaterEqual(vals["gpqa_cond_acc_finished"], 94.0, f"Unexpected CondAcc for {m}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
