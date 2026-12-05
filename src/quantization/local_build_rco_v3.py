r"""
Local CPU BF16 LoRA Merge + RCO-v3 Quantization Pipeline (Zero A100 Required!)
Runs on Ryzen 9 9950X3D (32 threads) + 64 GB RAM using < 2 GB peak RAM:
1. Streams Qwen3.8-27B-BF16.gguf (via --bf16-src or RCO_WORK_DIR) tensor-by-tensor.
2. Merges super-adapter-lora-F16.gguf (scale=1.0) + GDN-delta-lora-F16.gguf (configurable --gdn-scale)
   in float32 precision -> BF16 (bit-exact with peft.merge_and_unload()).
3. Quantizes with llama-quantize + --imatrix using RCO-v3/v4 rules:
   - ssm_alpha.weight / ssm_beta.weight -> F32 (zero GDN gate noise, matching Ternary-Bonsai-2.5!)
   - attn_k / attn_v / output -> Q6_K
   - ssm_out / attn_q / attn_output / token_embd -> Q5_K
   - attn_qkv / attn_gate -> Q4_K
   - FFN bulk -> IQ3_XXS (Compact DFlash-16GB build ~11.2 GiB) or IQ3_M/IQ3_S (MaxQuality ~13.0 GiB)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

_LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "./llama.cpp"))
_GGUF_PY_DIR = _LLAMA_CPP_DIR / "gguf-py"
if _GGUF_PY_DIR.is_dir() and str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))
import gguf
import numpy as np
import torch


def _default_quant_exe() -> Tuple[Path, str]:
    bin_dir = _LLAMA_CPP_DIR / "build" / "bin"
    if os.name == "nt":
        rel = bin_dir / "Release"
        if rel.is_dir():
            bin_dir = rel
        return bin_dir, str(bin_dir / "llama-quantize.exe")
    return bin_dir, str(bin_dir / "llama-quantize")


SRV_DIR, QUANT_EXE = _default_quant_exe()
BASE_DIR = Path(os.environ.get("RCO_MODELS_DIR", "./models"))
SUPER_LORA = BASE_DIR / "Qwen3.8-27B-super-adapter-lora-F16.gguf"
GDN_LORA = BASE_DIR / "gdn_s3_final.gguf"
IMATRIX = (
    BASE_DIR / "imatrix_unsloth.gguf"
    if (BASE_DIR / "imatrix_unsloth.gguf").exists() or not (BASE_DIR / "imatrix.gguf").exists()
    else BASE_DIR / "imatrix.gguf"
)
DEFAULT_TARGET_EXCLUDE = "IQ1_S,IQ1_M,Q1_0,IQ2_XXS,IQ2_XS,IQ2_S,Q2_K"
DEFAULT_NVME_WORK_DIR = Path(os.environ.get("RCO_WORK_DIR") or "./work")
BF16_SRC = DEFAULT_NVME_WORK_DIR / "Qwen3.8-27B-BF16.gguf"


def resolve_bf16_src(cli_bf16_src: Optional[Path], work_dir: Optional[Path] = None) -> Path:
    """Resolve source BF16 GGUF path from CLI `--bf16-src` or `--work-dir`."""
    if cli_bf16_src is not None:
        return cli_bf16_src
    if work_dir is not None and (work_dir / "Qwen3.8-27B-BF16.gguf").exists():
        return work_dir / "Qwen3.8-27B-BF16.gguf"
    return BF16_SRC


def _copy_all_kv(reader: gguf.GGUFReader, writer: gguf.GGUFWriter) -> None:
    for key, field in reader.fields.items():
        if key in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"):
            continue
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            elem_type = field.types[1]
            if elem_type == gguf.GGUFValueType.STRING:
                vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
            else:
                vals = [field.parts[idx][0].item() for idx in field.data]
            writer.add_array(key, vals)
        elif vtype == gguf.GGUFValueType.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8")
            writer.add_string(key, val)
        elif vtype == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT64:
            writer.add_int64(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, float(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT16:
            writer.add_uint16(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT16:
            writer.add_int16(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.UINT8:
            writer.add_uint8(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT8:
            writer.add_int8(key, int(field.parts[field.data[0]][0]))
        else:
            raise ValueError(f"Unsupported GGUF field type {vtype} for key {key}")


def _load_lora_map(path: Path, user_scale: float) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    if abs(user_scale) < 1e-9:
        return {}
    rd = gguf.GGUFReader(str(path), mode="r")
    alpha = float(rd.fields["adapter.lora.alpha"].contents())
    tmap = {t.name: t for t in rd.tensors}
    out: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for name, ta in tmap.items():
        if not name.endswith(".lora_a"):
            continue
        base_name = name[: -len(".lora_a")]
        tb = tmap[f"{base_name}.lora_b"]
        a = ta.data  # (r, in)
        b = tb.data  # (out, r)
        r = a.shape[0]
        eff_scale = (alpha / float(r)) * user_scale
        out[base_name] = (a, b, eff_scale)
    print(f"Loaded LoRA {path.name}: {len(out)} modules | alpha={alpha} | user_scale={user_scale}", flush=True)
    return out


def merge_bf16_gguf(
    src: Path,
    dst: Path,
    super_scale: float,
    gdn_scale: float,
    super_lora_path: Path = SUPER_LORA,
    gdn_lora_path: Path = GDN_LORA,
    abliterate_recipe_path: Optional[Path] = None,
) -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(16)
    super_map = _load_lora_map(super_lora_path, super_scale)
    gdn_map = _load_lora_map(gdn_lora_path, gdn_scale)

    overlap = set(super_map.keys()) & set(gdn_map.keys())
    assert not overlap, f"Unexpected LoRA overlap: {overlap}"

    merged_loras: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    merged_loras.update(super_map)
    merged_loras.update(gdn_map)

    ablit_recipe = None
    round_bf16_after_lora = True
    if abliterate_recipe_path is not None:
        for cand in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "abliteration"):
            s = str(cand)
            if cand.is_dir() and s not in sys.path:
                sys.path.insert(0, s)
        from abliteration_math import (
            apply_abliteration_weight,
            classify_qwen35_target_tensor,
            get_tensor_abliteration_params,
            load_abliteration_recipe,
        )

        ablit_recipe = load_abliteration_recipe(abliterate_recipe_path)
        round_bf16_after_lora = bool(ablit_recipe.get("round_bf16_after_lora", True))
        print(
            f"Loaded abliteration recipe {abliterate_recipe_path.name}: "
            f"schema={ablit_recipe.get('schema_version')} | norm_mode={ablit_recipe.get('norm_mode')} "
            f"| rank={ablit_recipe.get('rank')} | biproj={ablit_recipe.get('use_biprojection')} "
            f"| layers_with_basis={len(ablit_recipe.get('layer_bases', {}))}",
            flush=True,
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    reader = gguf.GGUFReader(str(src), mode="r")
    arch = bytes(reader.fields["general.architecture"].parts[reader.fields["general.architecture"].data[0]]).decode("utf-8")
    writer = gguf.GGUFWriter(str(dst), arch=arch)
    _copy_all_kv(reader, writer)

    for t in reader.tensors:
        ggml_shape = tuple(int(x) for x in t.shape)
        np_shape = tuple(reversed(ggml_shape))
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            writer.add_tensor_info(t.name, np_shape, np.dtype(np.uint16), t.data.nbytes, raw_dtype=t.tensor_type)
        else:
            writer.add_tensor_info(t.name, np_shape, t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    n_merged = 0
    n_abliterated = 0
    ablit_group_counts: Dict[str, int] = {"gdn_out": 0, "full_attn": 0, "mlp_down": 0}
    for idx, t in enumerate(reader.tensors, 1):
        name = t.name
        has_lora = name in merged_loras
        ablit_spec = get_tensor_abliteration_params(name, ablit_recipe) if ablit_recipe is not None else None
        if has_lora or ablit_spec is not None:
            ggml_shape = tuple(int(x) for x in t.shape)
            out_dim, in_dim = ggml_shape[1], ggml_shape[0]
            assert t.tensor_type == gguf.GGMLQuantizationType.BF16, f"Expected BF16 for {name}, got {t.tensor_type}"
            w_u16 = np.frombuffer(t.data.view(np.uint8).tobytes(), dtype=np.int16).reshape(out_dim, in_dim)
            w_f32 = torch.from_numpy(w_u16).view(torch.bfloat16).float()
            if has_lora:
                a_np, b_np, eff_scale = merged_loras[name]
                a_t = torch.from_numpy(a_np.astype(np.float32, copy=False))
                b_t = torch.from_numpy(b_np.astype(np.float32, copy=False))
                w_f32.addmm_(b_t, a_t, beta=1.0, alpha=eff_scale)
                n_merged += 1
            if ablit_spec is not None:
                if has_lora and round_bf16_after_lora:
                    # Bit-exact parity with PyTorch BF16 merge_and_unload() -> FP32 abliteration
                    w_f32 = w_f32.to(torch.bfloat16).float()
                u_l, lam, norm_mode = ablit_spec
                w_f32 = apply_abliteration_weight(w_f32, u_l, lam, norm_mode=norm_mode)
                n_abliterated += 1
                cls = classify_qwen35_target_tensor(name)
                if cls is not None:
                    ablit_group_counts[cls[1]] = ablit_group_counts.get(cls[1], 0) + 1
            out_bytes = w_f32.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint8)
            writer.write_tensor_data(out_bytes)
        else:
            writer.write_tensor_data(t.data.view(np.uint8))

        if idx % 100 == 0 or idx == len(reader.tensors):
            ab_str = f", {n_abliterated} abliterated" if ablit_recipe is not None else ""
            print(f"  merged {idx}/{len(reader.tensors)} tensors ({n_merged} LoRA-updated{ab_str}, {time.perf_counter()-t0:.1f}s)...", flush=True)

    writer.close()
    assert n_merged == len(merged_loras), f"Merged {n_merged} != expected {len(merged_loras)}"
    if ablit_recipe is not None:
        assert n_abliterated > 0, (
            f"Abliteration recipe {abliterate_recipe_path} matched 0 tensors in {src}! "
            "Check tensor names / layer_lambdas."
        )
        print(
            f"Abliteration applied to {n_abliterated} tensors: "
            f"gdn_out={ablit_group_counts['gdn_out']}, full_attn={ablit_group_counts['full_attn']}, "
            f"mlp_down={ablit_group_counts['mlp_down']}",
            flush=True,
        )
    print(f"BF16 merge DONE in {time.perf_counter()-t0:.1f}s -> {dst} ({dst.stat().st_size/1024**3:.2f} GiB)", flush=True)


def quantize_rco_v3(
    bf16_path: Path,
    out_gguf: Path,
    base_qtype: str,
    ssm_gate_type: str = "F32",
    target_size: str = "",
    state_file: str = "",
    output_type: str = "Q6_K",
    embd_type: str = "Q5_K",
    target_exclude: str = DEFAULT_TARGET_EXCLUDE,
    threads: int = 24,
    pure_qtype: bool = False,
    imatrix_path: Path = IMATRIX,
) -> None:
    env = os.environ.copy()
    env["PATH"] = str(SRV_DIR) + os.pathsep + env.get("PATH", "")

    if target_size:
        if not imatrix_path.exists():
            raise FileNotFoundError(f"Imatrix file not found: {imatrix_path}")
        # Exact imatrix-weighted DP knapsack bit allocation with pinned F32 GDN gates!
        flags = [
            "--imatrix", str(imatrix_path),
            "--tensor-type", f"ssm_alpha\\.weight={ssm_gate_type}",
            "--tensor-type", f"ssm_beta\\.weight={ssm_gate_type}",
            "--output-tensor-type", output_type,
            "--token-embedding-type", embd_type,
            "--target-size", target_size,
        ]
        if target_exclude:
            flags.extend(["--target-exclude", target_exclude])
        if state_file:
            flags.extend(["--state-file", state_file])
        cmd = [QUANT_EXE, *flags, str(bf16_path), str(out_gguf), "AUTO", str(threads)]
    elif pure_qtype:
        # Clean base_qtype (e.g. Q8_0 for GRPO rollouts) with optional pinned F32 GDN recurrence gates
        flags = []
        if ssm_gate_type and ssm_gate_type.upper() != base_qtype.upper():
            flags.extend([
                "--tensor-type", f"ssm_alpha\\.weight={ssm_gate_type}",
                "--tensor-type", f"ssm_beta\\.weight={ssm_gate_type}",
            ])
        cmd = [QUANT_EXE, *flags, str(bf16_path), str(out_gguf), base_qtype, str(threads)]
    else:
        if not imatrix_path.exists():
            raise FileNotFoundError(f"Imatrix file not found: {imatrix_path}")
        rules = [
            ("ssm_alpha\\.weight", ssm_gate_type),
            ("ssm_beta\\.weight", ssm_gate_type),
            ("attn_qkv\\.weight", "Q4_K"),
            ("attn_gate\\.weight", "Q4_K"),
            ("ssm_out\\.weight", "Q5_K"),
            ("attn_q\\.weight", "Q5_K"),
            ("attn_k\\.weight", "Q6_K"),
            ("attn_v\\.weight", "Q6_K"),
            ("attn_output\\.weight", "Q5_K"),
            ("token_embd\\.weight", embd_type),
            ("output\\.weight", output_type),
        ]
        flags = ["--imatrix", str(imatrix_path)]
        for pat, qt in rules:
            flags.extend(["--tensor-type", f"{pat}={qt}"])
        cmd = [QUANT_EXE, *flags, str(bf16_path), str(out_gguf), base_qtype, str(threads)]

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    print(f"Quantized {out_gguf.name} ({out_gguf.stat().st_size/1024**3:.3f} GiB) in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


def verify_gguf_header(gguf_path: Path, gdn_lora_path: Path = GDN_LORA) -> Dict[str, object]:
    """Verify GGUF tensor count, type histogram, zero fused GDN tensors, and 240/240 GDN LoRA name match."""
    from collections import Counter

    rd = gguf.GGUFReader(str(gguf_path), mode="r")
    names = [t.name for t in rd.tensors]
    name_set = set(names)
    type_counts = dict(Counter(t.tensor_type.name for t in rd.tensors))
    fused = [n for n in names if "attn_qkv_gate" in n or "ssm_beta_alpha" in n]

    lora_matched, lora_total, lora_missing = 0, 0, []
    if gdn_lora_path.exists():
        lrd = gguf.GGUFReader(str(gdn_lora_path), mode="r")
        base_targets = sorted({t.name[: -len(".lora_a")] for t in lrd.tensors if t.name.endswith(".lora_a")})
        lora_total = len(base_targets)
        lora_missing = [b for b in base_targets if b not in name_set]
        lora_matched = lora_total - len(lora_missing)

    size_gib = round(gguf_path.stat().st_size / (1024 ** 3), 3)
    info = {
        "file": str(gguf_path),
        "size_gib": size_gib,
        "tensor_count": len(names),
        "tensor_types": type_counts,
        "fused_gdn_tensors": len(fused),
        "gdn_lora_matched": f"{lora_matched}/{lora_total}",
        "gdn_lora_missing": lora_missing[:5],
    }
    print(
        f"[VERIFY] {gguf_path.name}: {size_gib:.3f} GiB | tensors={len(names)} | fused_gdn={len(fused)} "
        f"| gdn_lora_match={lora_matched}/{lora_total} | types={type_counts}",
        flush=True,
    )
    if fused:
        raise RuntimeError(f"Found {len(fused)} fused GDN tensors in {gguf_path.name}: {fused[:4]}")
    if lora_total and lora_missing:
        raise RuntimeError(f"GDN LoRA mismatch in {gguf_path.name}: missing {len(lora_missing)} tensors e.g. {lora_missing[:4]}")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bf16-src",
        type=Path,
        default=None,
        help=f"Source BF16 GGUF (default: {BF16_SRC})",
    )
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR)
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_NVME_WORK_DIR,
        help=f"Fast local scratch dir for temp merged BF16 & DP state files (default: {DEFAULT_NVME_WORK_DIR}; env RCO_WORK_DIR)",
    )
    ap.add_argument("--super-lora", type=Path, default=SUPER_LORA, help=f"Super-adapter LoRA GGUF (default: {SUPER_LORA})")
    ap.add_argument("--gdn-lora", type=Path, default=GDN_LORA, help=f"GDN LoRA GGUF (default: {GDN_LORA})")
    ap.add_argument("--super-scale", type=float, default=1.0)
    ap.add_argument("--gdn-scale", type=float, default=1.0)
    ap.add_argument(
        "--abliterate-recipe",
        type=Path,
        default=None,
        help="Optional rco_v4_abliteration_recipe.pt to apply in FP32 during streaming BF16 merge",
    )
    ap.add_argument(
        "--imatrix",
        type=Path,
        default=IMATRIX,
        help=f"Importance matrix GGUF for DP/RCO quantization (default: {IMATRIX})",
    )
    ap.add_argument("--base-qtype", type=str, default="IQ3_XXS", help="Used when --target-size is empty")
    ap.add_argument("--pure-qtype", action="store_true", help="Quantize with base_qtype + ssm_gate_type only (no heuristic RCO rules)")
    ap.add_argument("--target-size", type=str, default="", help="e.g. 11.2g / 9.2g / 6.4g")
    ap.add_argument("--state-file", type=str, default="", help="Cache DP per-tensor error scores across target sizes")
    ap.add_argument("--ssm-gate-type", type=str, default="F32", help="F32 or F16 or Q8_0")
    ap.add_argument("--output-type", type=str, default="Q6_K")
    ap.add_argument("--embd-type", type=str, default="Q5_K")
    ap.add_argument(
        "--target-exclude",
        type=str,
        default=DEFAULT_TARGET_EXCLUDE,
        help=(
            f"Comma-separated qtypes excluded from DP knapsack allocation (default: {DEFAULT_TARGET_EXCLUDE} "
            "to prevent 1-bit/2-bit degradation on sensitive GDN ssm_out tensors; pass '' to allow all)"
        ),
    )
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out-name", type=str, default="")
    ap.add_argument("--out-path", type=Path, default=None, help="Explicit output GGUF path (overrides --out-dir/--out-name)")
    ap.add_argument("--keep-bf16", action="store_true")
    ap.add_argument(
        "--keep-bf16-path",
        type=Path,
        default=None,
        help="Write merged(+abliterated) BF16 GGUF to this explicit path and preserve it after quantization",
    )
    ap.add_argument(
        "--bf16-only",
        action="store_true",
        help="Stop after writing merged(+abliterated) BF16 GGUF (skip llama-quantize; implies --keep-bf16)",
    )
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    bf16_src = resolve_bf16_src(args.bf16_src, work_dir=args.work_dir)
    suffix = f"DP-{args.target_size}" if args.target_size else args.base_qtype
    ablit_name_tag = f"-{args.abliterate_recipe.stem}" if args.abliterate_recipe is not None else ""
    tag = args.out_name or f"Qwen3.8-27B-super{args.super_scale:g}-gdn{args.gdn_scale:g}{ablit_name_tag}-RCOv3-{suffix}.gguf"
    out_gguf = args.out_path if args.out_path is not None else (args.out_dir / tag)

    needs_merge = (
        abs(args.super_scale) >= 1e-9
        or abs(args.gdn_scale) >= 1e-9
        or args.abliterate_recipe is not None
    )
    keep_bf16 = args.keep_bf16 or args.bf16_only or (args.keep_bf16_path is not None)
    if needs_merge:
        if args.keep_bf16_path is not None:
            merged_bf16 = args.keep_bf16_path
            merged_bf16.parent.mkdir(parents=True, exist_ok=True)
        else:
            args.work_dir.mkdir(parents=True, exist_ok=True)
            gdn_tag = f"-{args.gdn_lora.stem}" if abs(args.gdn_scale) >= 1e-9 and args.gdn_lora.resolve() != GDN_LORA.resolve() else ""
            ablit_tag = f"-ablit-{args.abliterate_recipe.stem}" if args.abliterate_recipe is not None else ""
            merged_bf16 = args.work_dir / f"Qwen3.8-27B-Merged-super{args.super_scale:g}-gdn{args.gdn_scale:g}{gdn_tag}{ablit_tag}-BF16.gguf"
        if not merged_bf16.exists():
            merge_bf16_gguf(
                bf16_src,
                merged_bf16,
                args.super_scale,
                args.gdn_scale,
                super_lora_path=args.super_lora,
                gdn_lora_path=args.gdn_lora,
                abliterate_recipe_path=args.abliterate_recipe,
            )
        else:
            print(f"Reusing existing merged BF16: {merged_bf16}", flush=True)
        quant_src = merged_bf16
    else:
        print(f"Zero LoRA scales and no abliteration recipe -> quantizing directly from {bf16_src}", flush=True)
        quant_src = bf16_src

    if args.bf16_only:
        print(f"[bf16-only] Skipping quantization; BF16 GGUF ready at {quant_src}", flush=True)
        if not args.skip_verify:
            verify_gguf_header(quant_src, gdn_lora_path=args.gdn_lora)
        return

    quantize_rco_v3(
        quant_src,
        out_gguf,
        args.base_qtype,
        args.ssm_gate_type,
        args.target_size,
        args.state_file,
        args.output_type,
        args.embd_type,
        args.target_exclude,
        threads=args.threads,
        pure_qtype=args.pure_qtype,
        imatrix_path=args.imatrix,
    )

    if not args.skip_verify:
        verify_gguf_header(out_gguf, gdn_lora_path=args.gdn_lora)

    if needs_merge and not keep_bf16 and quant_src != bf16_src and quant_src.exists():
        quant_src.unlink()
        print(f"Cleaned temporary {quant_src.name}", flush=True)


if __name__ == "__main__":
    main()
