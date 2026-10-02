# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Host-side and PyTorch helpers of the real-time path after the detector (no Triton needed): mask windows, the PBR
cell subsampling, pixel-identity groups, run-length transitions, and Pillow's BICUBIC coefficients."""
from __future__ import annotations

import numpy as np
import torch

from ..post_training import pbr as PBR

CELL, PS = PBR.CELL, PBR.PATCH                       # 16-px cells, 32-px patches
MARGIN = 2 * CELL                                    # window growth around a mask's support, in pixels
INV255 = float(np.float32(1.0) / np.float32(255.0))  # PyTorch's reciprocal of a CPU scalar divisor (float32)
PRECISION_BITS = 32 - 8 - 2                          # Pillow's Resample.c, 8 bits per channel


def dev_i64(a: np.ndarray, dev) -> torch.Tensor:
    """A small int64 host array on the device. On CUDA it goes through pinned memory, so the copy does not synchronise
    the stream (PyTorch's caching host allocator keeps the block until the copy has run)."""
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))
    if torch.device(dev).type == "cuda":
        return t.pin_memory().to(dev, non_blocking=True)
    return t.to(dev)


def scale_factor(n_in: int, n_out: int) -> float:
    """area_pixel_compute_scale: (float) in / out, as PyTorch's bilinear kernels compute it."""
    return float(torch.tensor(n_in, dtype=torch.float32) / torch.tensor(n_out, dtype=torch.float32))


def span(lo: int, hi: int, n_in: int, n_out: int) -> tuple[int, int]:
    """Full-resolution index range [a, b] whose bilinear sources include low-resolution indices in [lo, hi] (the
    sources of output o are floor(src) and floor(src) + 1, src = s (o + 0.5) - 0.5 clamped at 0), widened by 2 px."""
    s = n_in / n_out
    a = 0 if lo <= 1 else int(np.floor((lo - 0.5) / s - 0.5)) - 2
    b = int(np.ceil((hi + 1.5) / s - 0.5)) + 2
    return max(0, a), min(n_out - 1, b)


def support_boxes(lowres: torch.Tensor) -> torch.Tensor:
    """[n, 4] int64: first / last row, first / last column of each mask's positive low-resolution pixels
    (Hin / -1 / Win / -1 when there is none)."""
    n, Hin, Win = lowres.shape
    pos = lowres > 0
    rows, cols = pos.any(2), pos.any(1)
    ar_h = torch.arange(Hin, device=lowres.device)
    ar_w = torch.arange(Win, device=lowres.device)
    return torch.stack([torch.where(rows, ar_h, Hin).min(1).values, torch.where(rows, ar_h, -1).max(1).values,
                        torch.where(cols, ar_w, Win).min(1).values, torch.where(cols, ar_w, -1).max(1).values], 1)


def windows_host(st: np.ndarray, Hin: int, Win: int, H: int, W: int) -> np.ndarray:
    """[n, 4] int64 (y0, x0, h, w) per mask from its support box (``support_boxes``): the box mapped to full
    resolution (``span``), grown by MARGIN and aligned to the 16-px cell grid; h = w = 0 for a mask with no positive
    pixel."""
    st = np.asarray(st, np.int64).reshape(-1, 4)
    out = np.zeros((len(st), 4), np.int64)
    ok = st[:, 1] >= 0
    if not ok.any():
        return out

    def spans(lo, hi, n_in, n_out):
        sc = n_in / n_out
        a = np.where(lo <= 1, 0, np.floor((lo - 0.5) / sc - 0.5).astype(np.int64) - 2)
        b = np.ceil((hi + 1.5) / sc - 0.5).astype(np.int64) + 2
        return np.maximum(0, a), np.minimum(n_out - 1, b)
    a, b = spans(st[ok, 0], st[ok, 1], Hin, H)
    c, d = spans(st[ok, 2], st[ok, 3], Win, W)
    y0 = np.maximum(0, (a - MARGIN) // CELL * CELL)
    x0 = np.maximum(0, (c - MARGIN) // CELL * CELL)
    y1 = np.minimum(H, (b + MARGIN) // CELL * CELL + CELL)
    x1 = np.minimum(W, (d + MARGIN) // CELL * CELL + CELL)
    out[ok] = np.stack([y0, x0, y1 - y0, x1 - x0], 1)
    return out


def maxp_keep(counts: np.ndarray, maxp: int) -> np.ndarray:
    """PBR's per-mask cell subsampling, vectorised: every cell of a mask with <= maxp cells, else
    np.linspace(0, c - 1, maxp).astype(int) of its cells, in mask order (indices into the concatenated cells)."""
    counts = np.asarray(counts, np.int64)
    off = np.concatenate([[0], np.cumsum(counts)[:-1]])
    small = (counts > 0) & (counts <= maxp)
    big = counts > maxp
    parts = []
    if small.any():
        rep = np.repeat(off[small], counts[small])
        rank = np.arange(int(counts[small].sum())) - np.repeat(np.cumsum(counts[small]) - counts[small], counts[small])
        parts.append((np.nonzero(small)[0].repeat(counts[small]), rep + rank))
    if big.any():
        cb = counts[big].astype(np.float64)
        step = (cb - 1.0) / (maxp - 1)
        y = np.arange(maxp, dtype=np.float64)[None, :] * step[:, None]
        y[:, -1] = cb - 1.0
        idx = off[big][:, None] + y.astype(np.int64)
        parts.append((np.nonzero(big)[0].repeat(maxp), idx.ravel()))
    if not parts:
        return np.zeros(0, np.int64)
    m = np.concatenate([p[0] for p in parts])
    v = np.concatenate([p[1] for p in parts])
    return v[np.argsort(m, kind="stable")]


def first_occurrence_ids(keys: np.ndarray) -> list:
    """Ids of equal rows, numbered in first-occurrence order (what a dict.setdefault loop gives)."""
    if len(keys) == 0:
        return []
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    rank = np.empty(len(first), np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    return rank[inv.ravel()].tolist()


def flags_to_transitions(fl: torch.Tensor, moff: np.ndarray, Y0, X0, WWt, n: int, H: int, W: int) -> list:
    """Per-mask column-major transition positions from the kernels' two-slot flag buffer (slot 0: the pixel, slot 1:
    its successor), sorted, on the host."""
    trans = [np.zeros(0, np.int64) for _ in range(n)]
    idx = torch.nonzero(fl).flatten()
    if idx.numel():
        slot, li = idx & 1, idx >> 1
        mo = dev_i64(moff[:n], fl.device)
        var = torch.searchsorted(mo, li, right=True) - 1
        loc = li - mo[var]
        r = Y0[var] + loc // WWt[var]
        c = X0[var] + loc % WWt[var]
        key, _ = torch.sort(var * (H * W + 1) + c * H + r + slot)
        kh = key.cpu().numpy()
        vh, gh = kh // (H * W + 1), kh % (H * W + 1)
        cuts = np.searchsorted(vh, np.arange(n + 1))
        trans = [gh[cuts[k]:cuts[k + 1]] for k in range(n)]
    return trans


def mask_transitions(mask: np.ndarray) -> np.ndarray:
    """The column-major transition positions of one boolean [H, W] mask (positions where the mask changes, the
    first pixel compared with 0)."""
    m = np.asarray(mask, np.int8).ravel(order="F")
    return np.flatnonzero(np.diff(np.concatenate([[0], m]))).astype(np.int64)


def rle_counts(trans: np.ndarray, H: int, W: int) -> list[int]:
    """COCO uncompressed run-length counts (column-major, starting with zeros) from transition positions."""
    return np.diff(np.concatenate([[0], trans, [H * W]])).astype(np.int64).tolist()


def rle_compressed(trans: np.ndarray, H: int, W: int) -> dict:
    """The COCO compressed RLE ({"size", "counts"} with a str) of a mask given by its transitions."""
    from pycocotools import mask as mu
    r = mu.frPyObjects({"counts": rle_counts(trans, H, W), "size": [H, W]}, H, W)
    r["counts"] = r["counts"].decode() if isinstance(r["counts"], bytes) else r["counts"]
    return r


# ---------------------------------------------------------------------------------------- Pillow's BICUBIC resampling
def _bicubic(x: np.ndarray) -> np.ndarray:
    a = -0.5
    x = np.abs(x)
    return np.where(x < 1.0, ((a + 2.0) * x - (a + 3.0)) * x * x + 1,
                    np.where(x < 2.0, (((x - 5) * x + 8) * x - 4) * a, 0.0))


def pil_coeffs(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Pillow's precompute_coeffs (BICUBIC, support 2, box = the whole input) and normalize_coeffs_8bpc, vectorised with
    C's semantics (truncation toward zero, weights scaled by 1 / filterscale, left-to-right sums): per output index, the
    first input index and ksize int64 fixed-point weights (zero beyond each window)."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 2.0 * filterscale
    ksize = int(np.ceil(support)) * 2 + 1
    center = (np.arange(out_size) + 0.5) * scale
    xmin = np.maximum(np.trunc(center - support + 0.5), 0).astype(np.int64)
    xmax = np.minimum(np.trunc(center + support + 0.5).astype(np.int64), in_size) - xmin
    x = np.arange(ksize)[None]
    w = _bicubic((x + xmin[:, None] - center[:, None] + 0.5) * (1.0 / filterscale))
    w = np.where(x < xmax[:, None], w, 0.0)
    ww = np.cumsum(w, axis=1)[:, -1:]                                   # sequential, as the C loop
    w = np.where(ww != 0.0, w / np.where(ww != 0.0, ww, 1.0), w)
    k = np.where(w < 0, np.trunc(-0.5 + w * (1 << PRECISION_BITS)), np.trunc(0.5 + w * (1 << PRECISION_BITS)))
    return xmin, np.where(x < xmax[:, None], k, 0).astype(np.int64)


def _clip8(ss):
    return torch.where(ss >= (1 << PRECISION_BITS << 8), torch.full_like(ss, 255),
                       torch.where(ss <= 0, torch.zeros_like(ss), ss >> PRECISION_BITS))


def pil_crop_resize(img_u8: torch.Tensor, box: tuple[int, int, int, int], out: int) -> torch.Tensor:
    """PIL's Image.crop(box).resize((out, out), BICUBIC) of an RGB uint8 image [H, W, 3] in PyTorch, bit for bit: the
    crop pads outside the image with zeros; the resample is Pillow's two passes (the intermediate rounded and clipped
    to uint8), in int64 fixed point with Pillow's rounding. Pillow resizes an image more than 100 x taller than wide
    vertically first; so does this function."""
    H, W = int(img_u8.shape[0]), int(img_u8.shape[1])
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    crop = torch.zeros((ch, cw, 3), dtype=torch.uint8, device=img_u8.device)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img_u8[sy0:sy1, sx0:sx1]
    dev = img_u8.device
    xmin, kx = pil_coeffs(cw, out)
    ymin, ky = pil_coeffs(ch, out)
    if ch > cw * 100 and out < ch:
        idy = torch.from_numpy(np.minimum(ymin[:, None] + np.arange(ky.shape[1])[None], ch - 1)).to(dev)
        wy = torch.from_numpy(ky).to(dev)
        ss = (crop.long()[idy, :, :] * wy[:, :, None, None]).sum(1) + (1 << (PRECISION_BITS - 1))   # [out, cw, 3]
        ver = _clip8(ss)
        idx = torch.from_numpy(np.minimum(xmin[:, None] + np.arange(kx.shape[1])[None], cw - 1)).to(dev)
        wx = torch.from_numpy(kx).to(dev)
        ss = (ver[:, idx, :] * wx[None, :, :, None]).sum(2) + (1 << (PRECISION_BITS - 1))            # [out, out, 3]
        return _clip8(ss).to(torch.uint8)
    idx = torch.from_numpy(np.minimum(xmin[:, None] + np.arange(kx.shape[1])[None], cw - 1)).to(dev)
    wx = torch.from_numpy(kx).to(dev)
    rows = max(1, (1 << 25) // max(1, out * kx.shape[1] * 3))              # ~256 MB of int64 per chunk
    hor = torch.empty((ch, out, 3), dtype=torch.long, device=dev)
    for r0 in range(0, ch, rows):
        tmp = crop[r0:r0 + rows].long()[:, idx, :]                        # [rows, out, kx, 3]
        ss = (tmp * wx[None, :, :, None]).sum(2) + (1 << (PRECISION_BITS - 1))
        hor[r0:r0 + rows] = _clip8(ss)
    idy = torch.from_numpy(np.minimum(ymin[:, None] + np.arange(ky.shape[1])[None], ch - 1)).to(dev)
    wy = torch.from_numpy(ky).to(dev)
    tmp = hor[idy, :, :]                                                   # [out, ky, out, 3]
    ss = (tmp * wy[:, :, None, None]).sum(1) + (1 << (PRECISION_BITS - 1))
    return _clip8(ss).to(torch.uint8)                                      # [out, out, 3]
