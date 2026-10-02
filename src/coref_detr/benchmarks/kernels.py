# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""GPU kernels (Triton) of the real-time pipeline after the detector, and their host-side helpers.

The bilinear upsample of the mask logits is a convex combination, so a full-resolution pixel can be positive only if one
of its four low-resolution source pixels is. Each mask's positives therefore lie inside the box of its positive
low-resolution pixels mapped to full resolution; that box, grown by two 16-pixel PBR cells (patches reach 8 px past a
cell, border-clamped patches up to 24 px) and aligned to the cell grid, is the mask's window. PBR and the run-length
output work inside the windows; Q needs every pixel and reads the whole image once per mask, in one fused pass.

Each kernel computes what the reference operation computes:

    _up_kernel            the bilinear upsample (PyTorch's upsample_bilinear2d, align_corners=False), bit for bit
    _cells_kernel         PBR's boundary cells (a positive pixel with a non-positive 3 x 3 neighbour; outside the
                          image ignored)
    _pbr_gather_kernel    the refiner input (normalised RGB, clipped logit / 8, uncertainty band) with the reference's
                          element-wise arithmetic (no fused multiply-add)
    _pbr_average_kernel   the overlap average of the corrected patches (atomic adds, as index_add_)
    _final_kernel         final logits, Q's sums, mask bits, bounding box and an order-independent pixel hash
    _rle_kernel           COCO column-major run-length transitions of a mask, inside its window
    _crop_h/_crop_v       Pillow's crop + BICUBIC resize to 224 x 224 (8-bit fixed point), bit for bit

Only Q's sums and the overlap average change their order of summation. ``gpu_rle`` is the shared output step for masks
held at full resolution (the competing methods' masks in the latency comparison).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .postprocess import (CELL, INV255, PS, dev_i64, flags_to_transitions, maxp_keep, pil_coeffs, pil_crop_resize,
                          scale_factor)

BLOCK = 1024


# ---------------------------------------------------------------------------------------------------- Triton kernels
@triton.jit
def _bil(L, r, c, Hin, Win, sh, sw, m):
    """PyTorch's upsample_bilinear2d_out_frame (align_corners=False), float32, at full-resolution pixel (r, c)."""
    hr = tl.fma(sh, r.to(tl.float32) + 0.5, -0.5)
    wr = tl.fma(sw, c.to(tl.float32) + 0.5, -0.5)
    hr = tl.where(hr < 0.0, 0.0, hr)
    wr = tl.where(wr < 0.0, 0.0, wr)
    h1 = hr.to(tl.int32)
    w1 = wr.to(tl.int32)
    h1p = tl.where(h1 < Hin - 1, 1, 0)
    w1p = tl.where(w1 < Win - 1, 1, 0)
    h1l = hr - h1.to(tl.float32)
    h0l = 1.0 - h1l
    w1l = wr - w1.to(tl.float32)
    w0l = 1.0 - w1l
    a = tl.load(L + h1 * Win + w1, mask=m, other=0.0)
    b = tl.load(L + h1 * Win + w1 + w1p, mask=m, other=0.0)
    c2 = tl.load(L + (h1 + h1p) * Win + w1, mask=m, other=0.0)
    d = tl.load(L + (h1 + h1p) * Win + w1 + w1p, mask=m, other=0.0)
    return tl.fma(h0l, tl.fma(w0l, a, w1l * b), h1l * tl.fma(w0l, c2, w1l * d))


@triton.jit(do_not_specialize=["Hin", "Win"])
def _up_kernel(L, VIDX, Y0, X0, HW, WW, OFF, BUF, Hin, Win, sh, sw, BLOCK: tl.constexpr):
    """Upsampled logits of the refined masks inside their windows, into one ragged buffer (row-major per window)."""
    t = tl.program_id(0)
    k = tl.program_id(1)
    hw = tl.load(HW + k)
    ww = tl.load(WW + k)
    n = hw * ww
    if t * BLOCK >= n:
        return
    offs = t * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    r = offs // ww + tl.load(Y0 + k)
    c = offs % ww + tl.load(X0 + k)
    v = tl.load(VIDX + k).to(tl.int64)
    z = _bil(L + v * Hin * Win, r, c, Hin, Win, sh, sw, m)
    tl.store(BUF + tl.load(OFF + k) + offs, z, mask=m)


@triton.jit(do_not_specialize=["H", "W", "Hc", "Wc"])
def _cells_kernel(BUF, Y0, X0, HW, WW, OFF, CM, H, W, Hc, Wc, CELL: tl.constexpr):
    """PBR's boundary cells of one window cell: a pixel is boundary if positive with a non-positive neighbour in its
    3 x 3 neighbourhood (neighbours outside the image are ignored, as max_pool's -inf padding does); CM[k, cy, cx] = 1
    if the 16 x 16 cell holds one."""
    t = tl.program_id(0)
    k = tl.program_id(1)
    hw = tl.load(HW + k)
    ww = tl.load(WW + k)
    ncx = (ww + CELL - 1) // CELL
    ncy = (hw + CELL - 1) // CELL
    if t >= ncy * ncx:
        return
    y0 = tl.load(Y0 + k)
    x0 = tl.load(X0 + k)
    off = tl.load(OFF + k)
    cy = t // ncx
    cx = t % ncx
    i = tl.arange(0, CELL)
    rr = y0 + cy * CELL + i[:, None]
    cc = x0 + cx * CELL + i[None, :]
    inimg = (rr < H) & (cc < W)
    inwin = (rr < y0 + hw) & (cc < x0 + ww)
    zc = tl.load(BUF + off + (rr - y0) * ww + (cc - x0), mask=inimg & inwin, other=-1.0)
    mpos = zc > 0.0
    er = mpos
    for dy in tl.static_range(3):
        for dx in tl.static_range(3):
            ry = rr + (dy - 1)
            rx = cc + (dx - 1)
            nin = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
            nwin = (ry >= y0) & (ry < y0 + hw) & (rx >= x0) & (rx < x0 + ww)
            zn = tl.load(BUF + off + (ry - y0) * ww + (rx - x0), mask=nin & nwin, other=-1.0)
            er = er & ((zn > 0.0) | ~nin)
    bd = mpos & ~er & inimg & inwin
    anyb = tl.max(tl.max(bd.to(tl.int32), axis=1), axis=0)
    gcy = y0 // CELL + cy
    gcx = x0 // CELL + cx
    tl.store(CM + k * Hc * Wc + gcy * Wc + gcx, anyb.to(tl.int8))


@triton.jit
def _fmix32(h):
    """MurmurHash3's 32-bit finaliser (uint32 arithmetic)."""
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    return h


@triton.jit(do_not_specialize=["H", "W", "Hin", "Win", "NT"])
def _final_kernel(L, VIDX, REF, ROFF, Y0, X0, HW, WW, MOFF, BUF, MB, PIN, POUT, PN, BB, ERR, PH1, PH2,
                  H, W, Hin, Win, sh, sw, NT, BLOCK: tl.constexpr):
    """One full-image tile of one mask: final logits (refined window values, else bilinear), Q's sums (inside = sum of
    sigmoid over positives, outside = over the rest, count), the mask bits inside the window, the bounding box of the
    positives, and a count of positives outside the window (must be 0)."""
    t = tl.program_id(0)
    k = tl.program_id(1)
    offs = t * BLOCK + tl.arange(0, BLOCK)
    m = offs < H * W
    r = offs // W
    c = offs % W
    v = tl.load(VIDX + k).to(tl.int64)
    z = _bil(L + v * Hin * Win, r, c, Hin, Win, sh, sw, m)
    y0 = tl.load(Y0 + k)
    x0 = tl.load(X0 + k)
    hw = tl.load(HW + k)
    ww = tl.load(WW + k)
    inw = (r >= y0) & (r < y0 + hw) & (c >= x0) & (c < x0 + ww) & m
    loc = (r - y0) * ww + (c - x0)
    ref = tl.load(REF + k)
    zb = tl.load(BUF + tl.load(ROFF + k) + loc, mask=inw & (ref != 0), other=0.0)
    val = tl.where(inw & (ref != 0), zb, z)
    pos = (val > 0.0) & m
    s = 1.0 / (1.0 + tl.exp(-val))
    tl.store(PIN + k * NT + t, tl.sum(tl.where(pos, s, 0.0), axis=0))
    tl.store(POUT + k * NT + t, tl.sum(tl.where(m & ~pos, s, 0.0), axis=0))
    npos = tl.sum(pos.to(tl.int32), axis=0)
    tl.store(PN + k * NT + t, npos)
    tl.store(MB + tl.load(MOFF + k) + loc, pos.to(tl.int8), mask=inw)
    g = (c * H + r).to(tl.uint32)                               # column-major index (< 2^32 for any image here)
    h1 = _fmix32(g ^ 0x2545F491).to(tl.int64)
    h2 = _fmix32(g ^ 0x9E3779B9).to(tl.int64)
    tl.store(PH1 + k * NT + t, tl.sum(tl.where(pos, h1, 0), axis=0))
    tl.store(PH2 + k * NT + t, tl.sum(tl.where(pos, h2, 0), axis=0))
    if npos > 0:
        tl.atomic_min(BB + 4 * k + 0, tl.min(tl.where(pos, c, W), axis=0))
        tl.atomic_min(BB + 4 * k + 1, tl.min(tl.where(pos, r, H), axis=0))
        tl.atomic_max(BB + 4 * k + 2, tl.max(tl.where(pos, c, -1), axis=0))
        tl.atomic_max(BB + 4 * k + 3, tl.max(tl.where(pos, r, -1), axis=0))
        nerr = tl.sum((pos & ~inw).to(tl.int32), axis=0)
        if nerr > 0:
            tl.atomic_add(ERR, nerr)


@triton.jit(do_not_specialize=["H", "W"])
def _rle_kernel(MB, Y0, X0, HW, WW, MOFF, FL, H, W, BLOCK: tl.constexpr):
    """Column-major run-length transitions of one window tile: slot 0 flags the pixel itself when it differs from its
    column-major predecessor; slot 1 flags its successor when that lies outside the window and the pixel is set."""
    t = tl.program_id(0)
    k = tl.program_id(1)
    hw = tl.load(HW + k)
    ww = tl.load(WW + k)
    n = hw * ww
    if t * BLOCK >= n:
        return
    offs = t * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    y0 = tl.load(Y0 + k)
    x0 = tl.load(X0 + k)
    moff = tl.load(MOFF + k)
    r = y0 + offs // ww
    c = x0 + offs % ww
    V = tl.load(MB + moff + offs, mask=m, other=0)
    pr = tl.where(r > 0, r - 1, H - 1)
    pc = tl.where(r > 0, c, c - 1)
    pin = (pc >= x0) & (pc < x0 + ww) & (pr >= y0) & (pr < y0 + hw)
    P = tl.load(MB + moff + (pr - y0) * ww + (pc - x0), mask=m & pin, other=0)
    sr = tl.where(r < H - 1, r + 1, 0)
    sc = tl.where(r < H - 1, c, c + 1)
    sin = (sc >= x0) & (sc < x0 + ww) & (sr >= y0) & (sr < y0 + hw)
    f1 = (V != P) & m
    f2 = (V != 0) & ~sin & (sc < W) & m
    base = 2 * (moff + offs.to(tl.int64))
    tl.store(FL + base, f1.to(tl.int8), mask=m)
    tl.store(FL + base + 1, f2.to(tl.int8), mask=m)


@triton.jit(do_not_specialize=["W"])
def _pbr_gather_kernel(IMG, PATCH, BUF, RY0, RX0, RW, ROFF, X, CNT, FLAT, W, inv255, m0, m1, m2, s0, s1, s2,
                       PS: tl.constexpr):
    """One PBR patch: the refiner input x [5, PS, PS] - the normalised image ((u8 * fl(1/255) - mean) / std: PyTorch's
    CUDA division by a CPU scalar multiplies by its reciprocal), the logit / 8 clamped to [-2, 2], the band
    (0.1 < sigmoid(logit) < 0.9) - plus the window-buffer index of each pixel (FLAT) and the overlap count
    (CNT += 1)."""
    j = tl.program_id(0)
    k = tl.load(PATCH + 3 * j + 0)
    y0 = tl.load(PATCH + 3 * j + 1)
    x0 = tl.load(PATCH + 3 * j + 2)
    i = tl.arange(0, PS * PS)
    r = y0 + i // PS
    c = x0 + i % PS
    flat = tl.load(ROFF + k) + (r - tl.load(RY0 + k)) * tl.load(RW + k) + (c - tl.load(RX0 + k))
    lg = tl.load(BUF + flat)
    pix = (r.to(tl.int64) * W + c) * 3
    base = X + j.to(tl.int64) * 5 * PS * PS + i
    for ch in tl.static_range(3):
        u = tl.load(IMG + pix + ch).to(tl.float32)
        mean = m0 if ch == 0 else (m1 if ch == 1 else m2)
        std = s0 if ch == 0 else (s1 if ch == 1 else s2)
        tl.store(base + ch * PS * PS, tl.div_rn(libdevice.sub_rn(libdevice.mul_rn(u, inv255), mean), std))
    tl.store(base + 3 * PS * PS, tl.minimum(tl.maximum(lg * 0.125, -2.0), 2.0))
    pi = tl.div_rn(1.0, 1.0 + libdevice.exp(-lg))
    tl.store(base + 4 * PS * PS, ((pi > 0.1) & (pi < 0.9)).to(tl.float32))
    tl.store(FLAT + j.to(tl.int64) * PS * PS + i, flat)
    tl.atomic_add(CNT + flat, 1.0)


@triton.jit
def _pbr_average_kernel(BUF, DELTA, FLAT, ACC, PS: tl.constexpr):
    """ACC[pixel] += logit + delta for one patch (the refiner's output, logit + head(body(x)), summed by index_add_ in
    the reference; atomic adds here, in the same nondeterministic order class)."""
    j = tl.program_id(0)
    i = tl.arange(0, PS * PS)
    flat = tl.load(FLAT + j.to(tl.int64) * PS * PS + i)
    o = tl.load(BUF + flat) + tl.load(DELTA + j.to(tl.int64) * PS * PS + i)
    tl.atomic_add(ACC + flat, o)


@triton.jit(do_not_specialize=["H", "W"])
def _rle_full_kernel(M, Y0, X0, HW, WW, FOFF, FL, H, W, BLOCK: tl.constexpr):
    """_rle_kernel for masks stored at full resolution (M [n, H, W] uint8), read through per-mask windows."""
    t = tl.program_id(0)
    k = tl.program_id(1)
    hw = tl.load(HW + k)
    ww = tl.load(WW + k)
    n = hw * ww
    if t * BLOCK >= n:
        return
    offs = t * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    y0 = tl.load(Y0 + k)
    x0 = tl.load(X0 + k)
    r = y0 + offs // ww
    c = x0 + offs % ww
    base = k.to(tl.int64) * H * W
    V = tl.load(M + base + r * W + c, mask=m, other=0)
    pr = tl.where(r > 0, r - 1, H - 1)
    pc = tl.where(r > 0, c, c - 1)
    pin = (pc >= x0) & (pc < x0 + ww) & (pr >= y0) & (pr < y0 + hw)
    P = tl.load(M + base + pr * W + pc, mask=m & pin, other=0)
    sr = tl.where(r < H - 1, r + 1, 0)
    sc = tl.where(r < H - 1, c, c + 1)
    sin = (sc >= x0) & (sc < x0 + ww) & (sr >= y0) & (sr < y0 + hw)
    f1 = (V != P) & m
    f2 = (V != 0) & ~sin & (sc < W) & m
    fb = 2 * (tl.load(FOFF + k) + offs.to(tl.int64))
    tl.store(FL + fb, f1.to(tl.int8), mask=m)
    tl.store(FL + fb + 1, f2.to(tl.int8), mask=m)


@triton.jit(do_not_specialize=["H", "W", "CHM", "KX"])
def _crop_h_kernel(IMG, BOX, IDX, WX, HOR, H, W, CHM, KX, OUT: tl.constexpr, OUTP: tl.constexpr, ROWS: tl.constexpr):
    """Pillow's horizontal BICUBIC pass of a zero-padded crop (rows of the crop box), int32 fixed point, clipped to
    uint8 as ImagingResampleHorizontal_8bpc does. IMG [H, W, 3] uint8; BOX [n, 4] (x0, y0, x1, y1);
    IDX / WX [n, OUT, KX] clamped source columns / weights (0 beyond each window); HOR [n, CHM, OUT, 3] uint8."""
    t = tl.program_id(0)
    k = tl.program_id(1)
    x0 = tl.load(BOX + 4 * k + 0)
    y0 = tl.load(BOX + 4 * k + 1)
    y1 = tl.load(BOX + 4 * k + 3)
    ch = y1 - y0
    if t * ROWS >= ch:
        return
    rr = t * ROWS + tl.arange(0, ROWS)                     # crop rows
    oc = tl.arange(0, OUTP)                                # output columns
    rm = rr < ch
    om = oc < OUT
    gy = y0 + rr
    rin = rm & (gy >= 0) & (gy < H)
    a0 = tl.zeros((ROWS, OUTP), dtype=tl.int32)
    a1 = tl.zeros((ROWS, OUTP), dtype=tl.int32)
    a2 = tl.zeros((ROWS, OUTP), dtype=tl.int32)
    for j in range(KX):
        src = tl.load(IDX + (k * OUT + oc) * KX + j, mask=om, other=0)
        wgt = tl.load(WX + (k * OUT + oc) * KX + j, mask=om, other=0)
        gx = x0 + src
        cin = om & (gx >= 0) & (gx < W)
        mm = rin[:, None] & cin[None, :]
        base = (gy[:, None] * W + gx[None, :]) * 3
        p0 = tl.load(IMG + base + 0, mask=mm, other=0).to(tl.int32)
        p1 = tl.load(IMG + base + 1, mask=mm, other=0).to(tl.int32)
        p2 = tl.load(IMG + base + 2, mask=mm, other=0).to(tl.int32)
        a0 += p0 * wgt[None, :]
        a1 += p1 * wgt[None, :]
        a2 += p2 * wgt[None, :]
    half = 1 << (22 - 1)
    top = 1 << 30
    o = ((k * CHM + rr[:, None]) * OUT + oc[None, :]) * 3
    mo = rm[:, None] & om[None, :]
    for cidx in tl.static_range(3):
        acc = a0 if cidx == 0 else (a1 if cidx == 1 else a2)
        ss = acc + half
        v = tl.where(ss >= top, 255, tl.where(ss <= 0, 0, ss >> 22))
        tl.store(HOR + o + cidx, v.to(tl.uint8), mask=mo)


@triton.jit(do_not_specialize=["CHM", "KY"])
def _crop_v_kernel(HOR, IDY, WY, OUTB, CHM, KY, OUT: tl.constexpr, OUTP: tl.constexpr, ROWS: tl.constexpr):
    """Pillow's vertical BICUBIC pass over HOR; OUTB [n, OUT, OUT, 3] uint8."""
    t = tl.program_id(0)
    k = tl.program_id(1)
    orow = t * ROWS + tl.arange(0, ROWS)
    oc = tl.arange(0, OUTP)
    rm = orow < OUT
    om = oc < OUT
    mm = rm[:, None] & om[None, :]
    a0 = tl.zeros((ROWS, OUTP), dtype=tl.int32)
    a1 = tl.zeros((ROWS, OUTP), dtype=tl.int32)
    a2 = tl.zeros((ROWS, OUTP), dtype=tl.int32)
    for j in range(KY):
        src = tl.load(IDY + (k * OUT + orow) * KY + j, mask=rm, other=0)
        wgt = tl.load(WY + (k * OUT + orow) * KY + j, mask=rm, other=0)
        base = ((k * CHM + src[:, None]) * OUT + oc[None, :]) * 3
        p0 = tl.load(HOR + base + 0, mask=mm, other=0).to(tl.int32)
        p1 = tl.load(HOR + base + 1, mask=mm, other=0).to(tl.int32)
        p2 = tl.load(HOR + base + 2, mask=mm, other=0).to(tl.int32)
        a0 += p0 * wgt[:, None]
        a1 += p1 * wgt[:, None]
        a2 += p2 * wgt[:, None]
    half = 1 << (22 - 1)
    top = 1 << 30
    o = ((k * OUT + orow[:, None]) * OUT + oc[None, :]) * 3
    for cidx in tl.static_range(3):
        acc = a0 if cidx == 0 else (a1 if cidx == 1 else a2)
        ss = acc + half
        v = tl.where(ss >= top, 255, tl.where(ss <= 0, 0, ss >> 22))
        tl.store(OUTB + o + cidx, v.to(tl.uint8), mask=mm)


# ---------------------------------------------------------------------------------------------------- host side
_SIDE: dict = {}


def _side_stream(dev):
    if dev not in _SIDE:
        _SIDE[dev] = torch.cuda.Stream(device=dev)
    return _SIDE[dev]


def _ensure_libcuda() -> None:
    """Triton 2.1 finds the CUDA driver only through `ldconfig -p` entries named libcuda.so, which some container
    images lack. If neither TRITON_LIBCUDA_PATH nor such an entry exists, point Triton at a directory holding a
    libcuda.so link to the driver library this process has already loaded. A no-op where Triton finds the driver."""
    import os
    import subprocess
    import tempfile
    if getattr(_ensure_libcuda, "done", False):
        return
    _ensure_libcuda.done = True
    if os.environ.get("TRITON_LIBCUDA_PATH") or not torch.cuda.is_available():
        return
    try:
        listed = subprocess.check_output(["/sbin/ldconfig", "-p"], stderr=subprocess.DEVNULL).decode()
        if any(ln.strip().startswith("libcuda.so ") for ln in listed.splitlines()):
            return
    except Exception:
        pass
    torch.cuda.init()
    real = None
    with open("/proc/self/maps") as f:
        for ln in f:
            path = ln.split()[-1] if ln.split() else ""
            if "/libcuda.so" in path and os.path.exists(path):
                real = os.path.realpath(path)
                break
    if real:
        d = tempfile.mkdtemp(prefix="libcuda_")
        os.symlink(real, os.path.join(d, "libcuda.so"))
        os.environ["TRITON_LIBCUDA_PATH"] = d                    # read by newer Triton versions
        try:                                                     # Triton 2.1.0 reads only ldconfig
            import triton.common.build as _tb
            _tb.libcuda_dirs = lambda: [d]
        except Exception:
            pass


def gpu_rle(masks: torch.Tensor) -> list:
    """The shared output step for masks held at full resolution ([n, H, W] on the device): each mask's COCO
    column-major run-length transitions, computed inside its bounding box, then copied to the host."""
    n = int(masks.shape[0])
    if n == 0:
        return []
    _ensure_libcuda()
    H, W = int(masks.shape[1]), int(masks.shape[2])
    dev = masks.device
    m = masks if masks.dtype == torch.uint8 else masks.to(torch.uint8)
    m = m.contiguous()
    rows, cols = m.amax(2) > 0, m.amax(1) > 0
    ar_h, ar_w = torch.arange(H, device=dev), torch.arange(W, device=dev)
    st = torch.stack([torch.where(rows, ar_h, H).min(1).values, torch.where(rows, ar_h, -1).max(1).values,
                      torch.where(cols, ar_w, W).min(1).values, torch.where(cols, ar_w, -1).max(1).values], 1)
    st = st.cpu().numpy()
    win = np.zeros((n, 4), np.int64)
    for k, (y0, y1, x0, x1) in enumerate(st):
        if y1 >= 0:
            win[k] = (y0, x0, y1 - y0 + 1, x1 - x0 + 1)
    area = win[:, 2] * win[:, 3]
    foff = np.concatenate([[0], np.cumsum(area)])
    if int(foff[-1]) == 0:
        return [np.zeros(0, np.int64) for _ in range(n)]
    pr = dev_i64(np.concatenate([win[:, 0], win[:, 1], win[:, 2], win[:, 3], foff[:n]]), dev).view(5, n)
    Y0, X0, HWt, WWt, FOFF = pr.unbind(0)
    fl = torch.empty(2 * int(foff[-1]), dtype=torch.int8, device=dev)
    _rle_full_kernel[(int((area.max() + BLOCK - 1) // BLOCK), n)](m, Y0, X0, HWt, WWt, FOFF, fl, H, W, BLOCK=BLOCK)
    return flags_to_transitions(fl, foff, Y0, X0, WWt, n, H, W)


# ------------------------------------------------------------------------------------------ masks after the detector
def window_masks(lowres: torch.Tensor, H: int, W: int, u8: torch.Tensor, refiner, mean_std: tuple, max_patches: int,
                 stats: dict, pre: tuple, clock=None, check: bool = False, net_batch: int = 1024) -> dict:
    """The final masks of n distinct (query, refined) variants.

    lowres [n, Hin, Win] float32 mask logits; u8 [3, H, W] uint8 image (on the device); refiner: ``run(x=...)`` ->
    {"delta": head(body(x))} for the refiner input x [N, 5, 32, 32]; mean_std: the normalisation constants as two
    lists; pre = (windows, refined flags) from windows_host. Returns per variant: q (Q, on the device), count / bbox
    (x0, y0, x1, y1) / two order-independent hashes of the positive pixels (host), and ``finish(clock)``, which returns
    the run-length transitions (host). With ``check`` the windowed upsample is compared with F.interpolate and the
    fused patch gather with the reference arithmetic (both must be bit-identical on CUDA)."""
    dev = lowres.device
    cuda = dev.type == "cuda"
    n, Hin, Win = (int(s) for s in lowres.shape)
    if n == 0:
        return {"q": torch.zeros(0, device=dev), "count": np.zeros(0, np.int64), "bbox": np.zeros((0, 4), np.int64),
                "hash": np.zeros((0, 2), np.int64), "finish": lambda clock_=None: [],
                "windows": np.zeros((0, 4), np.int64), "patches": 0, "refined_window_px": 0, "window_px": 0}
    t = time.perf_counter()
    mark = (lambda key, t0: clock.mark(key, t0)) if clock is not None else (lambda key, t0: time.perf_counter())
    lowres = lowres.contiguous()
    win, selh = pre
    sh, sw = scale_factor(Hin, H), scale_factor(Win, W)
    area = win[:, 2] * win[:, 3]
    moff = np.concatenate([[0], np.cumsum(area)])
    ref_k = [k for k in range(n) if selh[k] and area[k] > 0 and H >= PS and W >= PS]
    refset = set(ref_k)
    roff_all = np.zeros(n, np.int64)
    rsizes = np.array([area[k] for k in ref_k], np.int64)
    roff = np.concatenate([[0], np.cumsum(rsizes)]) if ref_k else np.zeros(1, np.int64)
    for j, k in enumerate(ref_k):
        roff_all[k] = roff[j]
    params = dev_i64(np.concatenate([win[:, 0], win[:, 1], win[:, 2], win[:, 3], moff[:n], roff_all,
                                     np.array([1 if k in refset else 0 for k in range(n)], np.int64),
                                     np.arange(n, dtype=np.int64)]), dev)
    Y0, X0, HWt, WWt, MOFF, ROFF, REF, VIDX = params.view(8, n).unbind(0)
    buf = torch.empty(max(1, int(roff[-1])), device=dev)
    t = mark("rt_windows", t)
    patches = 0
    if ref_k:
        kk = len(ref_k)
        rp = dev_i64(np.concatenate([np.array(ref_k), win[ref_k, 0], win[ref_k, 1], win[ref_k, 2], win[ref_k, 3],
                                     roff[:kk]]), dev).view(6, kk)
        rV, rY0, rX0, rH, rW, rOFF = rp.unbind(0)
        tiles = int((rsizes.max() + BLOCK - 1) // BLOCK)
        _up_kernel[(tiles, kk)](lowres, rV, rY0, rX0, rH, rW, rOFF, buf, Hin, Win, sh, sw, BLOCK=BLOCK)
        if check:                                                     # bit-identity with F.interpolate
            import torch.nn.functional as F
            for j, k in enumerate(ref_k[:4]):
                y0, x0, h, w = (int(v) for v in win[k])
                full = F.interpolate(lowres[k:k + 1, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                got = buf[int(roff[j]):int(roff[j]) + h * w].view(h, w)
                if not torch.equal(got, full[y0:y0 + h, x0:x0 + w]):
                    raise RuntimeError("window_masks: the windowed upsample differs from F.interpolate")
        t = mark("rt_upsample", t)
        Hc, Wc = (H + CELL - 1) // CELL, (W + CELL - 1) // CELL
        cm = torch.zeros((kk, Hc, Wc), dtype=torch.int8, device=dev)
        ncell = int(max(((win[k, 2] + CELL - 1) // CELL) * ((win[k, 3] + CELL - 1) // CELL) for k in ref_k))
        _cells_kernel[(ncell, kk)](buf, rY0, rX0, rH, rW, rOFF, cm, H, W, Hc, Wc, CELL=CELL)
        nz = cm.nonzero()                              # (refined mask, cy, cx), row-major: the reference order
        t = mark("rt_boundary", t)
        if nz.shape[0]:
            counts = torch.bincount(nz[:, 0], minlength=kk).cpu().numpy()
            nz = nz[dev_i64(maxp_keep(counts, max_patches), dev)]
            mi = nz[:, 0]
            y0p = (nz[:, 1] * CELL + CELL // 2 - PS // 2).clamp(0, H - PS)
            x0p = (nz[:, 2] * CELL + CELL // 2 - PS // 2).clamp(0, W - PS)
            N = int(nz.shape[0])
            patch = torch.stack([mi, y0p, x0p], 1).contiguous()
            X = torch.empty((N, 5, PS, PS), device=dev)
            flat = torch.empty((N, PS * PS), dtype=torch.int64, device=dev)
            cnt = torch.zeros_like(buf)
            mf, sf = mean_std
            img = u8.permute(1, 2, 0)
            if not img.is_contiguous():
                img = img.contiguous()
            _pbr_gather_kernel[(N,)](img, patch, buf, rY0, rX0, rW, rOFF, X, cnt, flat, W, INV255, *mf, *sf, PS=PS)
            if check:                                  # the fused gather against the reference arithmetic
                mean = torch.tensor(mf, device=dev)[:, None, None, None]
                std = torch.tensor(sf, device=dev)[:, None, None, None]
                ar = torch.arange(PS, device=dev)
                rows, cols = (y0p[:, None] + ar)[:, :, None], (x0p[:, None] + ar)[:, None, :]
                rgb = ((u8[:, rows, cols].float() / 255 - mean) / std).permute(1, 0, 2, 3)
                fl_ = (rOFF[mi][:, None, None] + (rows - rY0[mi][:, None, None]) * rW[mi][:, None, None]
                       + (cols - rX0[mi][:, None, None])).reshape(N, -1)
                lg = buf[fl_].view(-1, 1, PS, PS)
                pi = lg.sigmoid()
                xr = torch.cat([rgb, (lg / 8).clamp(-2, 2), ((pi > 0.1) & (pi < 0.9)).float()], 1)
                inside = ((rows >= rY0[mi][:, None, None]) & (rows < (rY0 + rH)[mi][:, None, None])
                          & (cols >= rX0[mi][:, None, None]) & (cols < (rX0 + rW)[mi][:, None, None]))
                if not (bool(inside.all()) and torch.equal(fl_, flat) and torch.equal(xr, X)):
                    raise RuntimeError("window_masks: the fused PBR gather differs from the reference arithmetic")
            delta = torch.empty((N, PS * PS), device=dev)
            for s0 in range(0, N, net_batch):
                delta[s0:s0 + net_batch].copy_(refiner.run(x=X[s0:s0 + net_batch])["delta"].reshape(-1, PS * PS))
            acc = torch.zeros_like(buf)
            _pbr_average_kernel[(N,)](buf, delta, flat, acc, PS=PS)
            buf = torch.where(cnt > 0, acc / cnt, buf)
            patches = N
            stats["patches"] += patches
            stats["masks"] += int((counts > 0).sum())
        t = mark("rt_pbr", t)
    NT = (H * W + BLOCK - 1) // BLOCK
    pin = torch.empty((n, NT), device=dev)
    pout = torch.empty((n, NT), device=dev)
    pn = torch.empty((n, NT), dtype=torch.int32, device=dev)
    bb = torch.empty((n, 4), dtype=torch.int32, device=dev)              # [W, H, -1, -1] per mask, no host copy
    bb[:, 0], bb[:, 1], bb[:, 2:] = W, H, -1
    bb = bb.view(-1)
    err = torch.zeros(1, dtype=torch.int32, device=dev)
    mb = torch.empty(max(1, int(moff[-1])), dtype=torch.int8, device=dev)
    ph1 = torch.empty((n, NT), dtype=torch.int64, device=dev)
    ph2 = torch.empty((n, NT), dtype=torch.int64, device=dev)
    _final_kernel[(NT, n)](lowres, VIDX, REF, ROFF, Y0, X0, HWt, WWt, MOFF, buf, mb, pin, pout, pn, bb, err, ph1, ph2,
                           H, W, Hin, Win, sh, sw, NT, BLOCK=BLOCK)
    cnt_pos = pn.sum(1)
    q = pin.sum(1) / (cnt_pos.float() + pout.sum(1)).clamp(min=1e-6)
    hk = torch.stack([ph1.sum(1), ph2.sum(1)], 1)                     # order-independent int64 sums
    early = torch.cat([cnt_pos.to(torch.int64), bb.to(torch.int64), err.to(torch.int64), hk.flatten()])
    # the run-length extraction goes to a side stream (after the final kernel), so that the crop encoder can start on
    # the main stream with the counts, boxes and hashes only; finish() completes it
    fl = None
    side = None
    if int(moff[-1]) > 0:
        tiles = int((area.max() + BLOCK - 1) // BLOCK)
        if cuda:
            side = _side_stream(dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                fl = torch.empty(2 * int(moff[-1]), dtype=torch.int8, device=dev)
                _rle_kernel[(tiles, n)](mb, Y0, X0, HWt, WWt, MOFF, fl, H, W, BLOCK=BLOCK)
            for tsr in (mb, Y0, X0, HWt, WWt, MOFF):
                tsr.record_stream(side)
        else:
            fl = torch.empty(2 * int(moff[-1]), dtype=torch.int8, device=dev)
            _rle_kernel[(tiles, n)](mb, Y0, X0, HWt, WWt, MOFF, fl, H, W, BLOCK=BLOCK)
    eh = early.cpu().numpy()                                           # synchronises the main stream only
    count, bbox, nerr = eh[:n], eh[n:5 * n].reshape(n, 4), int(eh[5 * n])
    hashes = eh[5 * n + 1:].reshape(n, 2)
    if nerr:
        raise RuntimeError(f"window_masks: {nerr} positive pixels outside their windows")
    t = mark("rt_final", t)

    def finish(clock_=None) -> list:
        """The masks' run-length transitions (waits for the side stream only)."""
        t0 = time.perf_counter()
        if fl is None:
            trans = [np.zeros(0, np.int64) for _ in range(n)]
        elif side is not None:
            with torch.cuda.stream(side):
                trans = flags_to_transitions(fl, moff, Y0, X0, WWt, n, H, W)
        else:
            trans = flags_to_transitions(fl, moff, Y0, X0, WWt, n, H, W)
        if clock_ is not None:
            clock_.mark("rt_rle", t0)
        return trans
    return {"q": q, "count": count, "bbox": bbox, "hash": hashes, "finish": finish, "windows": win, "patches": patches,
            "refined_window_px": int(roff[-1]), "window_px": int(moff[-1])}


# ------------------------------------------------------------------------------------------ CPC crops (Pillow-exact)
_COEF: dict = {}


def _coeffs(n_in: int, out: int):
    """pil_coeffs as (clamped source indices, weights) int32 rows, cached by size."""
    key = (n_in, out)
    if key not in _COEF:
        xm, kw = pil_coeffs(n_in, out)
        src = np.minimum(xm[:, None] + np.arange(kw.shape[1])[None], n_in - 1)
        _COEF[key] = (src.astype(np.int32), kw.astype(np.int32))
        if len(_COEF) > 4096:
            _COEF.pop(next(iter(_COEF)))
    return _COEF[key]


def crops_resize(img_hwc_u8: torch.Tensor, boxes: list, out: int) -> torch.Tensor:
    """[PIL crop(box).resize((out, out), BICUBIC) for box in boxes], bit for bit (Pillow >= 10), in two Triton passes;
    returns [n, out, out, 3] uint8 on the image's device. Boxes more than 100 x taller than wide go to
    pil_crop_resize."""
    dev = img_hwc_u8.device
    H, W = int(img_hwc_u8.shape[0]), int(img_hwc_u8.shape[1])
    n = len(boxes)
    res = torch.empty((n, out, out, 3), dtype=torch.uint8, device=dev)
    if n == 0:
        return res
    tall = [i for i, b in enumerate(boxes) if (b[3] - b[1]) > (b[2] - b[0]) * 100 and out < (b[3] - b[1])]
    cx = [_coeffs(b[2] - b[0], out) for b in boxes]
    cy = [_coeffs(b[3] - b[1], out) for b in boxes]
    KX, KY = max(k.shape[1] for _, k in cx), max(k.shape[1] for _, k in cy)
    CHM = max(b[3] - b[1] for b in boxes)
    idx = np.zeros((n, out, KX), np.int32)
    wx = np.zeros((n, out, KX), np.int32)
    idy = np.zeros((n, out, KY), np.int32)
    wy = np.zeros((n, out, KY), np.int32)
    for j, ((ix, kx), (iy, ky)) in enumerate(zip(cx, cy)):
        idx[j, :, :kx.shape[1]] = ix
        wx[j, :, :kx.shape[1]] = kx
        idy[j, :, :ky.shape[1]] = iy
        wy[j, :, :ky.shape[1]] = ky
    flat = torch.from_numpy(np.concatenate([np.asarray(boxes, np.int32).ravel(), idx.ravel(), wx.ravel(), idy.ravel(),
                                            wy.ravel()]))
    g = flat.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else flat.to(dev)
    o = 0
    box_t = g[o:o + 4 * n]
    o += 4 * n
    idx_t = g[o:o + idx.size]
    o += idx.size
    wx_t = g[o:o + wx.size]
    o += wx.size
    idy_t = g[o:o + idy.size]
    o += idy.size
    wy_t = g[o:o + wy.size]
    hor = torch.empty((n, CHM, out, 3), dtype=torch.uint8, device=dev)
    OUTP = triton.next_power_of_2(out)
    img = img_hwc_u8.contiguous()
    _crop_h_kernel[(triton.cdiv(CHM, 8), n)](img, box_t, idx_t, wx_t, hor, H, W, CHM, KX, OUT=out, OUTP=OUTP, ROWS=8)
    _crop_v_kernel[(triton.cdiv(out, 8), n)](hor, idy_t, wy_t, res, CHM, KY, OUT=out, OUTP=OUTP, ROWS=8)
    for i in tall:
        res[i] = pil_crop_resize(img_hwc_u8, boxes[i], out)
    return res
