# Copyright © 2026 Apple Inc.

import gc
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

__all__ = [
    "SSDEmbedding",
    "offload_ple_to_ssd",
]


def _mlx_dtype(orig_dtype: str) -> mx.Dtype:
    return getattr(mx, orig_dtype)


def _to_np(arr: mx.array) -> tuple[np.ndarray, str]:
    dtype_str = str(arr.dtype).split(".")[-1]
    if arr.dtype == mx.bfloat16:
        arr = arr.view(mx.uint16)
    mx.eval(arr)
    return np.array(arr, copy=False), dtype_str


def _from_np(arr_np: np.ndarray, orig_dtype: str) -> mx.array:
    arr = mx.array(np.ascontiguousarray(arr_np))
    if orig_dtype == "bfloat16":
        arr = arr.view(mx.bfloat16)
    return arr


class SSDEmbedding(nn.Module):
    """Read-only `np.memmap`-backed embedding table (quantized or dense)."""

    def __init__(
        self,
        w_map: np.memmap,
        s_map: np.memmap | None,
        b_map: np.memmap | None,
        w_dt: str,
        s_dt: str | None,
        b_dt: str | None,
        *,
        dims: int,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
    ):
        super().__init__()
        self.num_embeddings = int(w_map.shape[0])
        self.dims = int(dims)
        self._w_map = w_map
        self._s_map = s_map
        self._b_map = b_map
        self._w_dt = w_dt
        self._s_dt = s_dt
        self._b_dt = b_dt
        self._group_size = group_size
        self._bits = bits
        self._mode = mode
        self.freeze()

    def _extra_repr(self) -> str:
        if self._s_map is None:
            return f"{self.num_embeddings}, {self.dims}, ssd=True"
        return (
            f"{self.num_embeddings}, {self.dims}, "
            f"group_size={self._group_size}, bits={self._bits}, "
            f"mode={self._mode}, ssd=True"
        )

    def __call__(self, x: mx.array) -> mx.array:
        orig_shape = x.shape
        if x.size == 0:
            if self._s_map is None:
                out_dt = self._w_dt
            elif self._s_dt and self._s_dt != "uint8":
                out_dt = self._s_dt
            else:
                out_dt = "bfloat16"
            return mx.zeros((*orig_shape, self.dims), dtype=_mlx_dtype(out_dt))
        idx_np = np.asarray(x.reshape(-1))
        w_sub = _from_np(self._w_map[idx_np], self._w_dt)
        if self._s_map is None:
            return w_sub.reshape(*orig_shape, self.dims)
        s_sub = _from_np(self._s_map[idx_np], self._s_dt)
        b_sub = (
            _from_np(self._b_map[idx_np], self._b_dt)
            if self._b_map is not None and self._b_dt is not None
            else None
        )
        out = mx.dequantize(
            w_sub,
            s_sub,
            b_sub,
            group_size=self._group_size,
            bits=self._bits,
            mode=self._mode,
        )
        return out.reshape(*orig_shape, self.dims)


def _cache_is_valid(model: nn.Module, cache_dir: Path, meta: dict[str, Any]) -> bool:
    expected_keys: set[str] = set()
    for layer_idx, layer in enumerate(model.model.layers):
        if getattr(layer, "ple", None) is None:
            continue
        emb_list = layer.ple.ple_embedding.ngram_embedding
        for h, emb in enumerate(emb_list):
            if isinstance(emb, SSDEmbedding):
                continue
            key = f"l{layer_idx}_h{h}"
            expected_keys.add(key)
            info = meta.get(key)
            if not isinstance(info, dict):
                return False
            if info.get("w_shape") != list(emb.weight.shape):
                return False
            if not (cache_dir / f"{key}_w.bin").is_file():
                return False
            has_scales = hasattr(emb, "scales") and emb.scales is not None
            if has_scales != (info.get("s_shape") is not None):
                return False
            if has_scales:
                if info.get("s_shape") != list(emb.scales.shape):
                    return False
                if not (cache_dir / f"{key}_s.bin").is_file():
                    return False
            has_biases = hasattr(emb, "biases") and emb.biases is not None
            if has_biases != (info.get("b_shape") is not None):
                return False
            if has_biases and not (cache_dir / f"{key}_b.bin").is_file():
                return False
    return bool(expected_keys)


def offload_ple_to_ssd(
    model: nn.Module,
    model_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> None:
    """Offload Qwen4 PLE n-gram embedding tables to SSD via `np.memmap`."""
    target_dir = (
        Path(cache_dir) if cache_dir is not None else Path(model_dir) / "ple_mmap"
    )
    meta_path = target_dir / "meta.json"
    meta: dict[str, Any] = {}
    rebuild = True
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and _cache_is_valid(model, target_dir, loaded):
                meta = loaded
                rebuild = False
        except (OSError, ValueError):
            rebuild = True

    if rebuild:
        target_dir.mkdir(parents=True, exist_ok=True)
        meta = {}

    for layer_idx, layer in enumerate(model.model.layers):
        if getattr(layer, "ple", None) is None:
            continue
        emb_list = layer.ple.ple_embedding.ngram_embedding
        for h in range(len(emb_list)):
            emb = emb_list[h]
            if isinstance(emb, SSDEmbedding):
                continue
            key = f"l{layer_idx}_h{h}"
            w_path = target_dir / f"{key}_w.bin"
            s_path = target_dir / f"{key}_s.bin"
            b_path = target_dir / f"{key}_b.bin"

            if rebuild:
                w_np, w_orig = _to_np(emb.weight)
                w_np.tofile(w_path)
                has_scales = hasattr(emb, "scales") and emb.scales is not None
                has_biases = hasattr(emb, "biases") and emb.biases is not None
                if has_scales:
                    s_np, s_orig = _to_np(emb.scales)
                    s_np.tofile(s_path)
                    dims = int(
                        emb.dims
                        if hasattr(emb, "dims")
                        else w_np.shape[-1] * (32 // emb.bits)
                    )
                else:
                    s_np, s_orig = None, None
                    dims = int(w_np.shape[-1])
                if has_biases:
                    b_np, b_orig = _to_np(emb.biases)
                    b_np.tofile(b_path)
                else:
                    b_np, b_orig = None, None
                meta[key] = {
                    "dims": dims,
                    "w_shape": list(w_np.shape),
                    "w_np_dtype": str(w_np.dtype),
                    "w_orig_dtype": w_orig,
                    "s_shape": list(s_np.shape) if s_np is not None else None,
                    "s_np_dtype": str(s_np.dtype) if s_np is not None else None,
                    "s_orig_dtype": s_orig,
                    "b_shape": list(b_np.shape) if b_np is not None else None,
                    "b_np_dtype": str(b_np.dtype) if b_np is not None else None,
                    "b_orig_dtype": b_orig,
                    "group_size": getattr(emb, "group_size", None),
                    "bits": getattr(emb, "bits", None),
                    "mode": getattr(emb, "mode", "affine"),
                }
                del w_np, s_np, b_np

            info = meta[key]
            w_mm = np.memmap(
                w_path,
                dtype=info["w_np_dtype"],
                mode="r",
                shape=tuple(info["w_shape"]),
            )
            s_mm = (
                np.memmap(
                    s_path,
                    dtype=info["s_np_dtype"],
                    mode="r",
                    shape=tuple(info["s_shape"]),
                )
                if info["s_shape"] is not None
                else None
            )
            b_mm = (
                np.memmap(
                    b_path,
                    dtype=info["b_np_dtype"],
                    mode="r",
                    shape=tuple(info["b_shape"]),
                )
                if info["b_shape"] is not None
                else None
            )
            emb_list[h] = SSDEmbedding(
                w_mm,
                s_mm,
                b_mm,
                info["w_orig_dtype"],
                info["s_orig_dtype"],
                info["b_orig_dtype"],
                dims=int(info["dims"]),
                group_size=info["group_size"],
                bits=info["bits"],
                mode=info["mode"],
            )
            del emb

        if rebuild:
            gc.collect()
            mx.clear_cache()

    if rebuild and meta:
        tmp_meta = target_dir / "meta.json.tmp"
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        tmp_meta.replace(meta_path)
    gc.collect()
    mx.clear_cache()
