#!/usr/bin/env python3
"""Build a qwengine checkpoint with row-scaled FP8 (E4M3) routed experts from a BF16 Qwen4-35B-A3B
fine-tune (for example OBLITERATUS/Qwen4-35B-A3B-OBLITERATED).

The stock engine runs the 10,240 routed experts in 4-bit NVFP4. This tool keeps them at 8 bits:
every expert weight row is stored as E4M3 codes plus one FP32 multiplier, which the engine's FP8
expert kernels read directly (see kernels::Nvfp4Experts::fp8 and model/weights.cpp).

Output directory (nothing in the two source directories is modified):
  experts-fp8-LL.safetensors      new, 4 tensors per layer (about 0.77 GB each, 30.8 GB total)
  finetune-*.safetensors          symlinks to the BF16 fine-tune shards (dense weights, embeddings)
  base-*.safetensors              symlinks to the NVFP4 base shards (FP8 n-gram table and MTP head,
                                  which a fine-tune of the main model leaves untouched)
  model.safetensors.index.json    weight map tying the three together
  config.json, generation_config.json, tokenizer-compat/   copied from the base checkpoint
  dflash2 -> base dflash2 (when present)

Needs only numpy. Peak memory is about 12 GB.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

LAYERS, EXPERTS, HIDDEN, INTER = 40, 256, 2048, 512
PFX = "model.language_model."


# ---------------------------------------------------------------------------------- safetensors

class Shard:
    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n))
        self.data_start = 8 + n
        self.header.pop("__metadata__", None)

    def read(self, name: str, lo: int = 0, hi: int | None = None) -> bytes:
        """Raw bytes [lo, hi) of a tensor."""
        b, e = self.header[name]["data_offsets"]
        hi = e - b if hi is None else hi
        with open(self.path, "rb") as f:
            f.seek(self.data_start + b + lo)
            out = f.read(hi - lo)
        if len(out) != hi - lo:
            raise RuntimeError(f"short read of {name} in {self.path}")
        return out


class Checkpoint:
    def __init__(self, directory: Path):
        self.dir = directory
        with open(directory / "model.safetensors.index.json", encoding="utf-8") as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._shards: dict[str, Shard] = {}

    def shard(self, file_name: str) -> Shard:
        if file_name not in self._shards:
            self._shards[file_name] = Shard(self.dir / file_name)
        return self._shards[file_name]

    def info(self, name: str) -> dict:
        return self.shard(self.weight_map[name]).header[name]

    def read(self, name: str, lo: int = 0, hi: int | None = None) -> bytes:
        return self.shard(self.weight_map[name]).read(name, lo, hi)


def write_safetensors(path: Path, tensors: list[tuple[str, str, tuple[int, ...], np.ndarray]],
                      experts_format: str = "fp8_e4m3_row_f32") -> None:
    header, offset = {}, 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + data.nbytes]}
        offset += data.nbytes
    header["__metadata__"] = {"format": "pt", "qwengine_experts": experts_format}
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-(8 + len(blob)) % 256)  # tensor data starts 256-byte aligned
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for _, _, _, data in tensors:
            f.write(memoryview(np.ascontiguousarray(data)).cast("B"))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------- number formats

def bf16_to_f32(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def e4m3_decode_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp, man = (code >> 3) & 0xF, code & 0x7
        if exp == 15 and man == 7:
            value = np.nan
        elif exp == 0:
            value = man / 8.0 * 2.0 ** -6
        else:
            value = (1.0 + man / 8.0) * 2.0 ** (exp - 7)
        table[code] = sign * value
    return table


E4M3 = e4m3_decode_table()
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def quantize_rows_e4m3(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """w: float32 [rows, k] -> (codes uint8 [rows, k], scale float32 [rows]) with
    w ~= E4M3[codes] * scale[:, None]; each row is scaled so its largest magnitude maps to 448."""
    amax = np.abs(w).max(axis=1)
    scale = np.where(amax > 0, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
    v = w / scale[:, None]
    a = np.minimum(np.abs(v), np.float32(448.0))
    _, exp2 = np.frexp(a)                       # a = f * 2**exp2, f in [0.5, 1)
    e = np.maximum(exp2 - 1, -6).astype(np.int32)  # exponent of the leading bit, clamped to subnormal
    q = np.rint(np.ldexp(a, 3 - e)).astype(np.int32)  # mantissa in units of 2**(e-3), ties to even
    carry = q == 16
    e = np.where(carry, e + 1, e)
    q = np.where(carry, 8, q)
    normal = q >= 8
    code = np.where(normal, ((e + 7) << 3) | (q - 8), q).astype(np.uint8)
    code |= (np.signbit(v).astype(np.uint8) << 7)
    return code, scale


def self_test() -> None:
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((64, 2048)) * 0.03).astype(np.float32)
    w[3] = 0.0
    w[5, :16] = [448, 447, 0.001, -0.002, 1e-9, -1e-9, 0.0016, 0.0017, 15.5, 16.5, 17.5, -448, 30, 31, 31.9, 0]
    codes, scale = quantize_rows_e4m3(w)
    assert not np.isnan(E4M3[codes]).any(), "produced a NaN code"
    rec = E4M3[codes] * scale[:, None]
    # Every element must be the nearest representable value: compare with a brute-force search.
    levels = np.unique(E4M3[~np.isnan(E4M3)])
    for r in (0, 3, 5, 17):
        target = w[r].astype(np.float64) / np.float64(scale[r])
        best = levels[np.abs(target[:, None] - levels[None, :].astype(np.float64)).argmin(axis=1)]
        got = E4M3[codes[r]].astype(np.float64)
        assert np.all(np.abs(got - target) <= np.abs(best - target) + 1e-12), f"row {r} is not nearest"
    rel = np.linalg.norm(rec - w) / np.linalg.norm(w)
    assert rel < 0.03, rel


# ---------------------------------------------------------------------------------- conversion

def quantize_tensor(ck: Checkpoint, name: str, rows: int, cols: int, interleave: bool, pool: ThreadPoolExecutor):
    """Reads a BF16 [256, rows, cols] expert tensor and returns (codes [256, rows, cols] u8,
    scale [256, rows] f32, relative RMS error). interleave: rows [0, rows/2) are gate and
    [rows/2, rows) are up; they are stored as row 2i = gate i, row 2i+1 = up i."""
    info = ck.info(name)
    if info["dtype"] != "BF16" or info["shape"] != [EXPERTS, rows, cols]:
        raise RuntimeError(f"{name}: expected BF16 {[EXPERTS, rows, cols]}, got {info['dtype']} {info['shape']}")
    codes = np.empty((EXPERTS, rows, cols), dtype=np.uint8)
    scale = np.empty((EXPERTS, rows), dtype=np.float32)
    per_expert = rows * cols * 2
    batch = 8

    def work(e0: int):
        w = bf16_to_f32(ck.read(name, e0 * per_expert, (e0 + batch) * per_expert)).reshape(batch, rows, cols)
        if interleave:
            w = w.reshape(batch, 2, rows // 2, cols).transpose(0, 2, 1, 3).reshape(batch, rows, cols)
        c, s = quantize_rows_e4m3(w.reshape(batch * rows, cols))
        codes[e0:e0 + batch] = c.reshape(batch, rows, cols)
        scale[e0:e0 + batch] = s.reshape(batch, rows)
        rec = E4M3[c] * s[:, None]
        diff = rec - w.reshape(batch * rows, cols)
        return float(np.sum(diff.astype(np.float64) ** 2)), float(np.sum(w.astype(np.float64) ** 2))

    err = ref = 0.0
    for d, r in pool.map(work, range(0, EXPERTS, batch)):
        err, ref = err + d, ref + r
    return codes, scale, (err / ref) ** 0.5 if ref > 0 else 0.0


def nvfp4_dequant(base: Checkpoint, prefix: str, rows: int, cols: int) -> np.ndarray:
    """Base NVFP4 per-expert matrix -> float32 [rows, cols]."""
    packed = np.frombuffer(base.read(prefix + ".weight"), dtype=np.uint8).reshape(rows, cols // 2)
    w = np.empty((rows, cols), dtype=np.float32)
    w[:, 0::2] = E2M1[packed & 0xF]
    w[:, 1::2] = E2M1[packed >> 4]
    block = E4M3[np.frombuffer(base.read(prefix + ".weight_scale"), dtype=np.uint8)].reshape(rows, cols // 16)
    (factor,) = struct.unpack("<f", base.read(prefix + ".weight_scale_2"))
    return w * np.repeat(block, 16, axis=1) * np.float32(factor)


def check_layout(ft: Checkpoint, base: Checkpoint, layer: int = 0, expert: int = 3) -> None:
    """Confirms the fused BF16 layout (gate rows first, then up rows; [out, in] per expert) by
    correlating one expert with the base NVFP4 per-expert tensors."""
    lp = f"{PFX}layers.{layer}.mlp.experts."
    per = 2 * INTER * HIDDEN * 2
    gu = bf16_to_f32(ft.read(lp + "gate_up_proj", expert * per, (expert + 1) * per)).reshape(2 * INTER, HIDDEN)
    per = HIDDEN * INTER * 2
    dn = bf16_to_f32(ft.read(lp + "down_proj", expert * per, (expert + 1) * per)).reshape(HIDDEN, INTER)
    ep = f"{lp}{expert}."

    def corr(a, b):
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    c_gate = corr(gu[:INTER], nvfp4_dequant(base, ep + "gate_proj", INTER, HIDDEN))
    c_up = corr(gu[INTER:], nvfp4_dequant(base, ep + "up_proj", INTER, HIDDEN))
    c_swap = corr(gu[:INTER], nvfp4_dequant(base, ep + "up_proj", INTER, HIDDEN))
    c_down = corr(dn, nvfp4_dequant(base, ep + "down_proj", HIDDEN, INTER))
    print(f"layout check (layer {layer}, expert {expert}): gate {c_gate:.4f}, up {c_up:.4f}, "
          f"down {c_down:.4f}, gate-vs-up control {c_swap:.4f}", flush=True)
    if min(c_gate, c_up, c_down) < 0.9 or abs(c_swap) > 0.5:
        raise RuntimeError("fused expert layout does not match the base checkpoint; refusing to convert")


def link(target: Path, link_path: Path) -> None:
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    link_path.symlink_to(target.resolve())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finetune", required=True, type=Path, help="BF16 fine-tune directory (fused experts)")
    ap.add_argument("--base", required=True, type=Path, help="NVFP4 base checkpoint directory")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--skip-layout-check", action="store_true")
    args = ap.parse_args()

    self_test()
    ft, base = Checkpoint(args.finetune), Checkpoint(args.base)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.skip_layout_check:
        check_layout(ft, base)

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
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for layer in range(LAYERS):
            lp = f"{PFX}layers.{layer}.mlp.experts."
            out_name = f"experts-fp8-{layer:02d}.safetensors"
            names = [lp + s for s in ("w13_fp8", "w13_fp8_scale", "w2_fp8", "w2_fp8_scale")]
            for n in names:
                weight_map[n] = out_name
            out_path = args.out / out_name
            if out_path.exists() and all(n in Shard(out_path).header for n in names):
                print(f"layer {layer:2d}: already converted", flush=True)
                continue
            t1 = time.time()
            c13, s13, e13 = quantize_tensor(ft, lp + "gate_up_proj", 2 * INTER, HIDDEN, True, pool)
            c2, s2, e2 = quantize_tensor(ft, lp + "down_proj", HIDDEN, INTER, False, pool)
            write_safetensors(out_path, [
                (names[0], "U8", c13.shape, c13),
                (names[1], "F32", s13.shape, s13),
                (names[2], "U8", c2.shape, c2),
                (names[3], "F32", s2.shape, s2),
            ])
            print(f"layer {layer:2d}: gate/up rel err {100 * e13:.2f}%, down rel err {100 * e2:.2f}% "
                  f"({time.time() - t1:.0f}s, total {time.time() - t0:.0f}s)", flush=True)

    with open(args.out / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {"format": "pt", "qwengine_experts": "fp8_e4m3_row_f32"},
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
