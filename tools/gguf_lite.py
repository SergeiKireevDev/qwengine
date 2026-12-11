"""Minimal GGUF (v2/v3) reader: metadata and tensor directory, no dependencies."""
from __future__ import annotations

import struct
from pathlib import Path

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              12: "Q4_K", 14: "Q6_K", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 30: "BF16"}


class GGUF:
    def __init__(self, path: Path, keep_arrays_up_to: int = 64):
        self.path = Path(path)
        self.meta: dict[str, object] = {}
        self.tensors: dict[str, dict] = {}
        with open(self.path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{path}: not a GGUF file")
            (self.version,) = struct.unpack("<I", f.read(4))
            n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

            def string():
                (n,) = struct.unpack("<Q", f.read(8))
                return f.read(n).decode("utf-8", "replace")

            def value(t):
                if t in _SCALAR:
                    fmt = _SCALAR[t]
                    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                if t == 8:
                    return string()
                if t == 9:
                    (et,) = struct.unpack("<I", f.read(4))
                    (n,) = struct.unpack("<Q", f.read(8))
                    if et in _SCALAR and n > keep_arrays_up_to:
                        f.seek(n * struct.calcsize(_SCALAR[et]), 1)
                        return f"<array of {n}>"
                    items = [value(et) for _ in range(n)]
                    return items if n <= keep_arrays_up_to else f"<array of {n}>"
                raise ValueError(f"unknown GGUF value type {t}")

            for _ in range(n_kv):
                key = string()
                (t,) = struct.unpack("<I", f.read(4))
                self.meta[key] = value(t)
            for _ in range(n_tensors):
                name = string()
                (nd,) = struct.unpack("<I", f.read(4))
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                t, off = struct.unpack("<IQ", f.read(12))
                # GGUF lists dimensions innermost first; shape is outermost first (PyTorch order).
                self.tensors[name] = {"shape": tuple(reversed(dims)), "type": TYPE_NAMES.get(t, str(t)), "offset": off}
            align = int(self.meta.get("general.alignment", 32))
            self.data_start = (f.tell() + align - 1) // align * align

    def read(self, name: str, lo: int, n: int) -> bytes:
        """n raw bytes of a tensor's data starting at byte lo."""
        with open(self.path, "rb") as f:
            f.seek(self.data_start + self.tensors[name]["offset"] + lo)
            out = f.read(n)
        if len(out) != n:
            raise RuntimeError(f"short read of {name}")
        return out
