#!/usr/bin/env python3
"""Build a qwengine checkpoint whose routed experts are the Q8_0 tensors of a llama.cpp GGUF,
copied bit for bit (int8 codes and F16 block scales; nothing is requantized).

The engine's Q8 expert kernels (kernels::Nvfp4Experts::q8) compute value = code * scale with one
scale per 32 consecutive columns, exactly as GGUF Q8_0 defines it, so the experts match what
llama.cpp runs from the same file. Everything else comes from the matching BF16 fine-tune (dense
weights, embeddings, quantized by the engine at load) and the NVFP4 base checkpoint (FP8 n-gram
table and MTP head, which the fine-tune leaves untouched).

Output directory (the three sources are not modified):
  experts-q8-LL.safetensors       new, 4 tensors per layer (about 0.82 GB each, 32.6 GB total)
  finetune-*.safetensors          symlinks to the BF16 fine-tune shards
  base-*.safetensors              symlinks to the NVFP4 base shards
  model.safetensors.index.json, config.json, generation_config.json, tokenizer-compat/, dflash2

Needs only numpy. Peak memory is about 4 GB.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_fp8_experts import (EXPERTS, HIDDEN, INTER, LAYERS, PFX, Checkpoint, Shard,  # noqa: E402
                                 bf16_to_f32, link, write_safetensors)
from gguf_lite import GGUF  # noqa: E402

BLOCK = 32          # Q8_0 values per block
BLOCK_BYTES = 34    # F16 scale + 32 int8


def read_q8(gguf: GGUF, name: str, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Q8_0 tensor [256, rows, cols] -> (codes int8 [256, rows, cols], scales F16 bits
    [256, rows, cols/32])."""
    info = gguf.tensors[name]
    if info["type"] != "Q8_0" or info["shape"] != (EXPERTS, rows, cols):
        raise RuntimeError(f"{name}: expected Q8_0 {(EXPERTS, rows, cols)}, got {info['type']} {info['shape']}")
    n_blocks = EXPERTS * rows * cols // BLOCK
    raw = np.frombuffer(gguf.read(name, 0, n_blocks * BLOCK_BYTES), dtype=np.uint8).reshape(n_blocks, BLOCK_BYTES)
    scales = np.ascontiguousarray(raw[:, :2]).view("<u2").reshape(EXPERTS, rows, cols // BLOCK)
    codes = np.ascontiguousarray(raw[:, 2:]).view(np.int8).reshape(EXPERTS, rows, cols)
    return codes, scales


def dequant(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return codes.astype(np.float32) * np.repeat(scales.view(np.float16).astype(np.float32), BLOCK, axis=-1)


def check_against_finetune(ft: Checkpoint, layer: int, expert: int, gate, up, down) -> None:
    """The GGUF experts must be the Q8_0 quantization of the fine-tune's BF16 experts, in the same
    orientation: compares one expert and refuses to continue otherwise."""
    lp = f"{PFX}layers.{layer}.mlp.experts."
    per = 2 * INTER * HIDDEN * 2
    gu = bf16_to_f32(ft.read(lp + "gate_up_proj", expert * per, (expert + 1) * per)).reshape(2 * INTER, HIDDEN)
    per = HIDDEN * INTER * 2
    dn = bf16_to_f32(ft.read(lp + "down_proj", expert * per, (expert + 1) * per)).reshape(HIDDEN, INTER)

    def rel(q, ref):
        return float(np.linalg.norm(q - ref) / np.linalg.norm(ref))

    errs = (rel(dequant(*gate), gu[:INTER]), rel(dequant(*up), gu[INTER:]), rel(dequant(*down), dn))
    control = rel(dequant(*gate), gu[INTER:])
    print(f"layer {layer:2d} expert {expert}: GGUF vs BF16 rel err gate {100 * errs[0]:.3f}%, "
          f"up {100 * errs[1]:.3f}%, down {100 * errs[2]:.3f}% (gate-vs-up control {100 * control:.0f}%)",
          flush=True)
    if max(errs) > 0.03:
        raise RuntimeError("the GGUF experts do not match the BF16 fine-tune; refusing to convert")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, type=Path, help="llama.cpp GGUF with Q8_0 experts")
    ap.add_argument("--finetune", required=True, type=Path, help="matching BF16 fine-tune directory")
    ap.add_argument("--base", required=True, type=Path, help="NVFP4 base checkpoint directory")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    gguf = GGUF(args.gguf)
    ft, base = Checkpoint(args.finetune), Checkpoint(args.base)
    args.out.mkdir(parents=True, exist_ok=True)

    weight_map: dict[str, str] = {}
    used_ft, used_base = set(), set()
    for name, file_name in base.weight_map.items():
        if name.startswith("mtp.") or ".ple.ple_embedding." in name:
            weight_map[name] = "base-" + file_name
            used_base.add(file_name)
    for name, file_name in ft.weight_map.items():
        if ".mlp.experts." in name or ".ple.ple_embedding." in name or name.startswith("mtp."):
            continue
        weight_map[name] = "finetune-" + file_name
        used_ft.add(file_name)
    for file_name in sorted(used_ft):
        link(args.finetune / file_name, args.out / ("finetune-" + file_name))
    for file_name in sorted(used_base):
        link(args.base / file_name, args.out / ("base-" + file_name))

    t0 = time.time()
    check_layers = {0, 6, 20, 39}
    for layer in range(LAYERS):
        lp = f"{PFX}layers.{layer}.mlp.experts."
        out_name = f"experts-q8-{layer:02d}.safetensors"
        names = [lp + s for s in ("w13_q8", "w13_q8_scale", "w2_q8", "w2_q8_scale")]
        for n in names:
            weight_map[n] = out_name
        out_path = args.out / out_name
        if out_path.exists() and all(n in Shard(out_path).header for n in names) and layer not in check_layers:
            print(f"layer {layer:2d}: already converted", flush=True)
            continue
        gate_c, gate_s = read_q8(gguf, f"blk.{layer}.ffn_gate_exps.weight", INTER, HIDDEN)
        up_c, up_s = read_q8(gguf, f"blk.{layer}.ffn_up_exps.weight", INTER, HIDDEN)
        down_c, down_s = read_q8(gguf, f"blk.{layer}.ffn_down_exps.weight", HIDDEN, INTER)
        if layer in check_layers:
            e = 3
            check_against_finetune(ft, layer, e, (gate_c[e], gate_s[e]), (up_c[e], up_s[e]), (down_c[e], down_s[e]))
        # Row 2i = gate i, row 2i + 1 = up i.
        w13 = np.empty((EXPERTS, 2 * INTER, HIDDEN), dtype=np.int8)
        w13[:, 0::2], w13[:, 1::2] = gate_c, up_c
        s13 = np.empty((EXPERTS, 2 * INTER, HIDDEN // BLOCK), dtype="<u2")
        s13[:, 0::2], s13[:, 1::2] = gate_s, up_s
        write_safetensors(out_path, [
            (names[0], "I8", w13.shape, w13),
            (names[1], "F16", s13.shape, s13),
            (names[2], "I8", down_c.shape, down_c),
            (names[3], "F16", down_s.shape, down_s),
        ], experts_format="gguf_q8_0")
        print(f"layer {layer:2d}: copied ({time.time() - t0:.0f}s)", flush=True)

    with open(args.out / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {"format": "pt", "qwengine_experts": "gguf_q8_0", "gguf": args.gguf.name},
                   "weight_map": dict(sorted(weight_map.items()))}, f, indent=1)
    for name in ("config.json", "generation_config.json"):
        shutil.copyfile(args.base / name, args.out / name)
    if (args.out / "tokenizer-compat").exists():
        shutil.rmtree(args.out / "tokenizer-compat")
    shutil.copytree(args.base / "tokenizer-compat", args.out / "tokenizer-compat")
    if (args.base / "dflash2").is_dir():
        link(args.base / "dflash2", args.out / "dflash2")
    print(f"done: {args.out} ({len(weight_map)} tensors)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
