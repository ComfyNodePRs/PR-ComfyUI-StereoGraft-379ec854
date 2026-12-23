"""
StereoGraft core math, ported verbatim from the upstream MIT-licensed project
(https://github.com/ - StereoGraft, Ben David et al. 2026), files:
  stereograft/core/geometry.py
  stereograft/core/donor.py
  stereograft/core/schedule.py

Only backbone-independent tensor math is kept here. It works on video latents
of shape (C, F, H, W) / (1, C, F, H, W) and depends on torch + numpy only.

No ComfyUI source is modified.
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "validate_schedule", "parse_schedule",
    "auto_schedule", "resolve_schedule",
    "clip_depth_range", "normalize_depth", "disparity_cells",
    "shift_cells", "hole_mask", "shift_video", "pad_right",
    "branch", "refresh", "to_relative_inverse_depth",
]

# --------------------------------------------------------------------------- #
# schedule (verbatim)
# --------------------------------------------------------------------------- #
def parse_schedule(spec) -> list[int]:
    if isinstance(spec, (list, tuple)):
        return [int(x) for x in spec]
    spec = str(spec).strip()
    if ":" in spec:
        a, b, s = (int(x) for x in spec.split(":"))
        return list(range(a, b + 1, s))
    return [int(x) for x in spec.replace(" ", "").split(",") if x]


def validate_schedule(rungs, steps: int, first_allowed: int = 0) -> list[int]:
    rungs = [int(r) for r in rungs]
    if not rungs:
        raise ValueError("the warp schedule is empty")
    if rungs != sorted(set(rungs)):
        raise ValueError(f"the warp schedule must be strictly ascending, got {rungs}")
    if rungs[0] < first_allowed or rungs[-1] > steps - 2:
        raise ValueError(
            f"warp steps must lie in [{first_allowed}, {steps - 2}] for {steps} "
            f"sampling steps, got {rungs}")
    return rungs


# Built-in warp schedules as fractions of the real step count. They reproduce
# the upstream config presets when inserted at their paper step counts:
#   Wan   T2S 10%-40%  -> 50 steps:  5,10,15,20
#   Wan   V2S 30%-80%  -> 100 steps: 30,40,50,60,70,80   ("30:80:10")
#   LTX dev T2S 20%-70% -> 50 steps: 10,15,...,35        ("10:35:5")
#   LTX dev V2S 30%-80% -> 100 steps: 30,...,80          ("30:80:10")
_AUTO_SCHEDULE_FRACTIONS = {
    ("wan", "t2s"): (0.10, 0.20, 0.30, 0.40),
    ("wan", "v2s"): (0.30, 0.40, 0.50, 0.60, 0.70, 0.80),
    ("ltx", "t2s"): (0.20, 0.30, 0.40, 0.50, 0.60, 0.70),
    ("ltx", "v2s"): (0.30, 0.40, 0.50, 0.60, 0.70, 0.80),
}


def auto_schedule(backend, task, total_steps: int, distilled: bool = False,
                  first_allowed: int = 0) -> list[int]:
    """Built-in warp schedule derived from the actual number of steps.

    Distilled LTX checkpoints are fixed at 8 steps and use the tuned presets
    (T2S ``2,3,4,5`` / V2S ``5,6``); everything else scales the upstream
    fractional presets to ``total_steps`` (rounded, deduped, clamped to
    ``[1, total_steps-2]``).
    """
    backend = str(backend).lower()
    task = "t2s" if str(task).lower() in ("t2s", "text_to_stereo") else "v2s"
    n = int(total_steps)
    lo = max(0, int(first_allowed))
    hi = max(lo, n - 2)
    if backend == "ltx" and distilled:
        base = (2, 3, 4, 5) if task == "t2s" else (5, 6)
        if n == 8 and lo <= base[0] and base[-1] <= hi:
            return list(base)
        scaled = sorted({min(max(int(r * n / 8.0 + 0.5), max(1, lo)), hi)
                         for r in base})
        return scaled or [min(max(1, lo), hi)]
    low = max(1, lo)
    if hi < low:
        return [hi]
    out = []
    for frac in _AUTO_SCHEDULE_FRACTIONS[(backend, task)]:
        r = int(frac * n + 0.5)
        r = min(max(r, low), hi)
        if not out or r != out[-1]:
            out.append(r)
    return out or [low]


def resolve_schedule(schedule, total_steps: int, *, backend, task,
                     distilled: bool = False, first_allowed: int = 0):
    """Return ``(rungs, note)``; ``note`` is ``auto``/``manual``/``fallback: ...``.

    ``schedule`` may be ``None``/""/"auto" (built-in auto schedule), or an
    explicit override such as "10,15,20". An explicit value that does not fit
    the actual step count falls back to the auto schedule (the note carries
    the validation error so callers can log a warning).
    """
    auto = auto_schedule(backend, task, total_steps, distilled, first_allowed)
    spec = "" if schedule is None else str(schedule).strip()
    if spec.lower() in ("", "auto", "default", "none"):
        return auto, "auto"
    try:
        return validate_schedule(parse_schedule(spec), total_steps, first_allowed), "manual"
    except ValueError as exc:
        return auto, "fallback: %s" % exc


# --------------------------------------------------------------------------- #
# depth -> disparity (verbatim geometry)
# --------------------------------------------------------------------------- #
def clip_depth_range(depths) -> tuple[float, float]:
    d = np.concatenate([np.asarray(x, dtype=np.float32).ravel() for x in depths])
    d = d[np.isfinite(d)]
    if d.size == 0:
        return 0.0, 1.0
    return float(d.min()), float(d.max())


def normalize_depth(depth, lo: float, hi: float) -> np.ndarray:
    d = np.asarray(depth, dtype=np.float32)
    n = (d - lo) / (hi - lo + 1e-8)
    return np.clip(n, 0.0, 1.0)


@torch.no_grad()
def to_relative_inverse_depth(depth, lo_q=0.0, hi_q=0.0):
    """Any distance-style (F,H,W) depth map -> relative inverse depth (larger=nearer).

    Used for MoGe, whose raw output is distance-like (larger=farther). The
    upstream paper uses DA3 inverse depth directly; when MoGe is the estimator
    we invert. We normalize over the whole clip (min/max) to match the paper's
    clip-wide depth range. Non-finite / ~0 distances become 0 (farthest).
    """
    d = torch.as_tensor(depth, dtype=torch.float32)
    valid = torch.isfinite(d) & (d > 1e-6)
    inv = torch.where(valid, 1.0 / d.clamp_min(1e-6), torch.zeros_like(d))
    flat = inv[valid]
    if flat.numel() == 0:
        return inv
    lo = float(flat.min()) if lo_q == 0.0 else float(torch.quantile(flat.float(), lo_q))
    hi = float(flat.max()) if hi_q == 0.0 else float(torch.quantile(flat.float(), hi_q))
    return torch.clamp((inv - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def _frame_for_latent(fl: int, f_lat: int, n_pix: int) -> int:
    p = 0 if f_lat <= 1 else int(round(fl / (f_lat - 1) * (n_pix - 1)))
    return max(0, min(n_pix - 1, p))


def disparity_cells(depths, grid, width: int, d_max_px: float) -> torch.Tensor:
    """Per-cell disparity (F,H,W) in latent cells from per-frame depth maps.

    depths: list of (H_img,W_img) inverse-depth maps (larger=nearer).
    grid:   (F_lat, H_lat, W_lat)
    """
    f_lat, h_lat, w_lat = [int(x) for x in grid]
    lo, hi = clip_depth_range(depths)
    cell_px = width / w_lat  # s: output px per latent cell (upstream divides by s)
    out = torch.zeros(f_lat, h_lat, w_lat, dtype=torch.float32)
    for fl in range(f_lat):
        n = normalize_depth(depths[_frame_for_latent(fl, f_lat, len(depths))], lo, hi)
        # bilinear sample depth at each latent cell centre
        t = torch.from_numpy(np.ascontiguousarray(n, dtype=np.float32))[None, None]
        small = torch.nn.functional.interpolate(
            t, size=(h_lat, w_lat), mode="bilinear", align_corners=False)[0, 0]
        out[fl] = small * float(d_max_px) / cell_px
    return out


def shift_cells(disp: torch.Tensor) -> torch.Tensor:
    return torch.round(disp).to(torch.long)


def _destinations(w_hw: torch.Tensor):
    H, W = int(w_hw.shape[0]), int(w_hw.shape[1])
    n = H * W
    dx = -w_hw.reshape(n)
    idx = torch.arange(n, device=w_hw.device)
    py, px = idx // W, idx % W
    fdx = px + dx
    valid = (fdx >= 0) & (fdx < W)
    fdest = py * W + fdx.clamp(0, W - 1)
    return idx, dx, valid, fdest


def hole_mask(disp: torch.Tensor) -> torch.Tensor:
    w = shift_cells(disp)
    out = []
    for f in range(int(w.shape[0])):
        H, W = int(w.shape[1]), int(w.shape[2])
        _, _, valid, fdest = _destinations(w[f])
        covered = torch.zeros(H * W, dtype=torch.bool, device=w.device)
        covered[fdest[valid]] = True
        out.append((~covered).reshape(H, W))
    return torch.stack(out)


def _nearest_covered_to_the_right(hole_hw: torch.Tensor) -> torch.Tensor:
    H, W = hole_hw.shape
    col = torch.arange(W, device=hole_hw.device).expand(H, W)
    cand = torch.where(hole_hw, torch.full_like(col, W), col)
    return torch.flip(torch.cummin(torch.flip(cand, dims=[1]), dim=1).values, dims=[1])


@torch.no_grad()
def _shift_frame(latent, w_hw, background=None, sigma=None, generator=None):
    C, H, W = latent.shape
    n = H * W
    device = latent.device
    flat = latent.to(torch.float32).reshape(C, n)
    idx, dx, valid, fdest = _destinations(w_hw)
    e_src, e_dst = idx[valid], fdest[valid]
    covered = torch.zeros(n, dtype=torch.bool, device=device)
    covered[e_dst] = True
    key = dx[valid].abs() * n + e_src
    best = torch.full((n,), -1, dtype=key.dtype, device=device)
    best.scatter_reduce_(0, e_dst, key, reduce="amax", include_self=True)
    win = key == best[e_dst]
    src_of_dest = torch.zeros(n, dtype=torch.long, device=device)
    src_of_dest[e_dst[win]] = e_src[win]
    out = flat[:, src_of_dest]
    hole = ~covered
    if background is None or not bool(hole.any()):
        return out.reshape(C, H, W)
    nb_col = _nearest_covered_to_the_right(hole.reshape(H, W))
    rows = idx // W
    nb_flat = rows * W + nb_col.reshape(n).clamp(max=W - 1)
    has_nb = (nb_col.reshape(n) < W) & hole
    edge = hole & ~has_nb
    sg = float(sigma)
    a = 1.0 - sg
    bg = background.to(device=device, dtype=torch.float32).reshape(C, n)
    bg_shifted = bg[:, src_of_dest]
    for sel, guess in ((has_nb, lambda m: bg_shifted[:, nb_flat[m]]), (edge, lambda m: bg[:, m])):
        n_sel = int(sel.sum())
        if not n_sel:
            continue
        z = torch.randn(C, n_sel, device=device, dtype=torch.float32, generator=generator)
        out[:, sel] = a * guess(sel) + sg * z
    return out.reshape(C, H, W)


@torch.no_grad()
def shift_video(latent, disp, background=None, sigma=None, seed: int = 0):
    C, F, H, W = latent.shape
    device = latent.device
    w = shift_cells(disp.to(device))
    out = torch.empty((C, F, H, W), device=device, dtype=torch.float32)
    for f in range(F):
        gen = torch.Generator(device=device).manual_seed(int(seed) + f)
        out[:, f] = _shift_frame(
            latent[:, f], w[f],
            None if background is None else background[:, f], sigma, gen)
    return out


def pad_right(hole, cells):
    h = hole.bool()
    ext = h.clone()
    for d in range(1, int(cells) + 1):
        ext[..., d:] |= h[..., :-d]
    return ext & ~h


# --------------------------------------------------------------------------- #
# branch / refresh (verbatim donor.py)
# --------------------------------------------------------------------------- #
HOLE_SEED_OFFSET = 555001
PAD_SEED_OFFSET = 838001
REFRESH_SEED_STRIDE = 7919


@torch.no_grad()
def branch(left_state, left_x0, disp, sigma, seed, out_dtype):
    x = left_state[0].to(torch.float32)
    bg = left_x0.to(device=x.device, dtype=torch.float32)[0]
    return shift_video(x, disp, background=bg, sigma=float(sigma), seed=seed)[None].to(out_dtype)


@torch.no_grad()
def refresh(left_state, right_x0, disp, sigma, seed, k, padding, out_dtype):
    x = shift_video(left_state[0].to(torch.float32), disp)[None].to(out_dtype)
    hole = hole_mask(disp.to(x.device)).to(x.device)
    n_hole = int(hole.sum())
    info = {"n_hole": n_hole, "n_pad": 0}
    if n_hole == 0:
        return x, info
    sg = float(sigma)
    c = x.shape[1]
    donor = right_x0.to(device=x.device, dtype=torch.float32)[0]
    x = x.to(torch.float32)
    gen = torch.Generator(device=x.device).manual_seed(
        int(seed) + HOLE_SEED_OFFSET + REFRESH_SEED_STRIDE * int(k))
    eps = torch.randn(c, n_hole, device=x.device, dtype=torch.float32, generator=gen)
    x[0][:, hole] = (1.0 - sg) * donor[:, hole].clone() + sg * eps
    x = x.to(out_dtype)
    if padding > 0:
        extra = pad_right(hole, padding)
        n_pad = int(extra.sum())
        info["n_pad"] = n_pad
        if n_pad:
            x = x.to(torch.float32)
            gen = torch.Generator(device=x.device).manual_seed(
                int(seed) + PAD_SEED_OFFSET + REFRESH_SEED_STRIDE * int(k))
            eps = torch.randn(c, n_pad, device=x.device, dtype=torch.float32, generator=gen)
            x[0][:, extra] = (1.0 - sg) * donor[:, extra] + sg * eps
            x = x.to(out_dtype)
    return x, info
