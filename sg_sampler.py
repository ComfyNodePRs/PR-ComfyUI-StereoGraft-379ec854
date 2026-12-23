"""
StereoGraft sampling engine for Wan 2.1 T2V-1.3B, ComfyUI-native.

Design (matches project methodology "native layer reuse + control-flow rewrite"):
  * DiT forward / velocity: comfy native ``sampling_function`` (the very same
    call CFGGuider/KModelWrapper use) -> int8 convrot, attention backend,
    load/unload/cache, CFG and device placement are all native.
  * VAE encode/decode: comfy native ``VAE`` (mean/std latent scaling,
    chunked temporal encode/decode).
  * Model load: comfy native ``sampler_helpers.prepare_sampling``.
  * Only the sampling CONTROL FLOW is rewritten here: the left view is a plain
    flow-matching sample; at warp steps its state & clean prediction are
    cached; the right view is branched / refreshed via the donor chain.

Both upstream tasks are implemented for Wan 2.1 T2V-1.3B:
  * text_to_stereo  -- the left view is sampled from noise (text prompts).
  * video_to_stereo -- the input clip is the left view: its latent is inverted
    to the branch step with fixed-point Euler inversion (unguided), depth is
    estimated once on the input, and the right view is generated from the
    inverted trajectory (right-view CFG uses the empty prompt embedding).

All math mirrors upstream ``stereograft/backends/wan21.py`` (MIT).
No ComfyUI source is modified.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch

import comfy.model_management as mm
import comfy.samplers
import comfy.sampler_helpers

from . import sg_core

log = logging.getLogger("ComfyUI-StereoGraft")

WAN_DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

# Precomputed Wan 2.1 T5 embeddings (positive="" / negative=WAN_DEFAULT_NEGATIVE_PROMPT)
# so V2S needs no CLIPLoader / CLIPTextEncode / T5 in memory at all.
_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
V2S_EMBEDDINGS_PATH = os.path.join(_PLUGIN_DIR, "embeddings", "wan21_v2s_empty.pt")
_preset_cache = None


def load_preset_embeddings(path: str | None = None):
    """Load the precomputed V2S T5 embeddings -> (positive, negative) CPU tensors.

    Both are (1, 512, 4096), identical to what native CLIPTextEncode returns
    for ``""`` and ``WAN_DEFAULT_NEGATIVE_PROMPT`` with CLIPLoader(type=wan,
    umt5_xxl_fp8_e4m3fn_scaled.safetensors). Regenerate with
    ``example_workflows/make_v2s_embeddings.py``.
    """
    global _preset_cache
    if _preset_cache is not None and path is None:
        return _preset_cache
    p = path or V2S_EMBEDDINGS_PATH
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"StereoGraft preset T5 embeddings not found: {p}. Connect CLIPLoader + "
            "CLIPTextEncode to positive/negative, or regenerate the file with "
            "example_workflows/make_v2s_embeddings.py")
    try:
        data = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        data = torch.load(p, map_location="cpu")
    pos, neg = data.get("positive"), data.get("negative")
    for name, t in (("positive", pos), ("negative", neg)):
        if not isinstance(t, torch.Tensor) or t.ndim != 3 or tuple(t.shape) != (1, 512, 4096):
            raise RuntimeError(
                f"corrupt preset embeddings ({name}): expected tensor (1,512,4096), "
                f"got {type(t).__name__} / {getattr(t, 'shape', None)}")
    pair = (pos.contiguous(), neg.contiguous())
    if path is None:
        _preset_cache = pair
    return pair


# --------------------------------------------------------------------------- #
# sigma schedule (diffusers FlowMatch, matches the paper's UniPC/Euler backbone)
# --------------------------------------------------------------------------- #
def make_sigmas(steps: int, shift: float, device="cpu") -> torch.Tensor:
    """diffusers FlowMatchEulerDiscreteScheduler sigma table, length steps+1."""
    n_train = 1000
    t = np.linspace(1, n_train, n_train, dtype=np.float32)[::-1].copy()
    s = t / n_train
    s = shift * s / (1.0 + (shift - 1.0) * s)
    idx = np.rint(np.linspace(0, n_train - 1, steps)).astype(np.int64)
    sig = np.concatenate([s[idx], [0.0]]).astype(np.float32)
    return torch.from_numpy(sig).to(device)


# --------------------------------------------------------------------------- #
# native velocity engine
# --------------------------------------------------------------------------- #
def _extract_context(cond, device, dtype):
    """Get the (1,512,4096) T5 embedding from a comfy CONDITIONING or tensor.

    A raw torch.Tensor is accepted directly (preset embeddings for V2S).
    New layout: [[tensor, pooled_dict], ...]; older: [[{'prompt': tensor}]].
    """
    if cond is None:
        return None
    if isinstance(cond, torch.Tensor):
        emb = cond
    else:
        if not cond or not cond[0]:
            return None
        head = cond[0][0]
        if isinstance(head, torch.Tensor):
            emb = head
        elif isinstance(head, dict):
            emb = head.get("prompt", None)
        else:
            emb = None
    return None if emb is None else emb.to(device=device, dtype=dtype)


class _Engine:
    """Native velocity engine with explicit device + model loading.

    Uses comfy's own ``model.apply_model`` (verified: the returned denoised
    satisfies x0 = x - sigma*v exactly, dmax=0). Model residency is handled by
    ``mm.load_models_gpu`` with a memory estimate; CFG is applied explicitly
    (v = v_u + g*(v_c - v_u)), matching upstream StereoGraft verbatim.
    """

    def __init__(self, model_patcher, conditioning_pos, conditioning_neg, cfg, seed):
        self.patcher = model_patcher
        self.cfg = float(cfg)
        self.seed = int(seed)
        self.model_options = model_patcher.model_options
        self.to = self.model_options.get("transformer_options", {})
        self.cond_pos = conditioning_pos
        self.cond_neg = conditioning_neg
        self.real_model = model_patcher.model
        self.device = None
        self.dtype = self.real_model.get_dtype_inference()

    def prepare(self, noise_shape):
        self.patcher.pre_run()
        # native loading with memory estimate (int8 dynamic weights supported)
        mm.load_models_gpu([self.patcher])
        self.device = self.patcher.load_device
        self.pos = _extract_context(self.cond_pos, self.device, self.dtype)
        self.neg = _extract_context(self.cond_neg, self.device, self.dtype) \
            if self.cfg > 1.0 else None
        if self.pos is None:
            raise RuntimeError("positive conditioning has no prompt embedding")

    def _predict(self, x, sigma, ctx):
        b = x.shape[0]
        t = torch.full((b,), float(sigma), device=self.device, dtype=torch.float32)
        xx = x.to(device=self.device)
        cc = ctx.repeat(b, 1, 1).to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            return self.real_model.apply_model(xx, t, c_crossattn=cc,
                                                transformer_options=self.to)

    def velocity(self, x, sigma):
        """Flow velocity v = v_u + g*(v_c - v_u), via native apply_model."""
        d_c = self._predict(x, sigma, self.pos)
        v_c = (x - d_c.to(x.device)) / float(sigma)
        if self.cfg > 1.0 and self.neg is not None:
            d_u = self._predict(x, sigma, self.neg)
            v_u = (x - d_u.to(x.device)) / float(sigma)
            v = v_u + self.cfg * (v_c - v_u)
        else:
            v = v_c
        return v.to(torch.float32)

    def velocity_unguided(self, x, sigma):
        """Unguided flow velocity (guidance=1, conditional context only).

        Used by video-to-stereo's fixed-point Euler inversion (upstream uses
        ``pos_u`` -- the prompt embedding without CFG -- for the inversion).
        """
        d_c = self._predict(x, sigma, self.pos)
        return ((x - d_c.to(x.device)) / float(sigma)).to(torch.float32)

    def cleanup(self):
        pass


def _euler_step(x, v, sigma, sigma_next):
    return x + (sigma_next - sigma) * v


def latent_grid(h: int, w: int, num_frames: int, cell: int = 8, fpc: int = 4):
    return ((num_frames - 1) // fpc + 1, h // cell, w // cell)


def check_size(h: int, w: int, num_frames: int, cell: int = 8, fpc: int = 4):
    if h % (2 * cell) or w % (2 * cell):
        raise ValueError(f"Wan 2.1 needs W/H divisible by {2 * cell}, got {w}x{h}")
    if (num_frames - 1) % fpc:
        raise ValueError(f"Wan 2.1 needs num_frames = 4k+1, got {num_frames}")


# --------------------------------------------------------------------------- #
# VAE helpers (native, preserves mean/std + chunked temporal decode)
# --------------------------------------------------------------------------- #
def _decode_frames(model, vae, latent):
    """scaled latent (1,C,F,H,W) -> (F,H,W,3) float32 [0,1]."""
    base = model.model if hasattr(model, "model") else model
    unscaled = base.process_latent_out(latent.to(torch.float32))
    raw = vae.decode(unscaled)  # comfy handles load/unload, [0,1]
    raw = raw.detach().cpu().float()
    if raw.ndim == 5 and raw.shape[-1] == 3:
        frames = raw[0]
    elif raw.ndim == 5 and raw.shape[1] == 3:
        frames = raw[0].permute(1, 2, 3, 0)
    elif raw.ndim == 4:
        frames = raw
    else:
        raise RuntimeError(f"unexpected VAE decode layout {tuple(raw.shape)}")
    return frames.clamp(0.0, 1.0)


@torch.no_grad()
def _encode_latent(model, vae, frames01):
    """(F,H,W,3) float32 [0,1] -> scaled latent (1,C,F_lat,H/8,W/8) on CPU.

    Uses native VAE.encode (same [0,1] input convention as VAEEncode) and the
    model's latent_format.process_in scaling (mirrors upstream ``encode``:
    vae.encode(...).latent_dist.mode() then (latent - mean) / std).
    """
    base = model.model if hasattr(model, "model") else model
    raw = vae.encode(frames01.to(torch.float32))  # comfy handles device/load
    raw = raw.detach().to(torch.float32).cpu()
    return base.process_latent_in(raw)


def snap_num_frames(num_frames):
    """Snap a frame count to the nearest Wan temporal cell count 4k+1 (>=5)."""
    n = max(1, int(num_frames))
    r = (n - 1) % 4
    if r:
        n = n - r + (4 if r > 2 else 0)
    return max(5, n)


def conform_video_frames(frames, height, width, num_frames=None):
    """comfy IMAGE -> (F,H,W,3) float32 [0,1] left-view clip for V2S.

    Mirrors upstream ``read_video`` behaviour: resize to width x height (no
    aspect kept). With ``num_frames`` the clip is cut, or padded by repeating
    its last frame, to ``snap_num_frames(num_frames)`` frames. Without it, all
    frames are kept and padded with the last frame to the next 4k+1 (min 5).
    """
    f = torch.as_tensor(frames)
    if f.ndim == 3:
        f = f.unsqueeze(0)
    if f.ndim != 4 or f.shape[-1] < 3:
        raise ValueError(f"expected IMAGE (F,H,W,3), got {tuple(f.shape)}")
    f = f[..., :3].to(torch.float32).clamp(0.0, 1.0).cpu()
    if f.shape[1] != int(height) or f.shape[2] != int(width):
        x = f.permute(0, 3, 1, 2)
        x = torch.nn.functional.interpolate(
            x, size=(int(height), int(width)), mode="bilinear", align_corners=False)
        f = x.permute(0, 2, 3, 1).contiguous()
    if num_frames is not None and int(num_frames) > 0:
        target = snap_num_frames(num_frames)
        F = int(f.shape[0])
        if F < target:
            f = torch.cat([f, f[-1:].repeat(target - F, 1, 1, 1)], dim=0)
        elif F > target:
            f = f[:target]
        return f
    F = int(f.shape[0])
    if F < 5:
        f = torch.cat([f, f[-1:].repeat(5 - F, 1, 1, 1)], dim=0)
        F = 5
    r = (F - 1) % 4
    if r:
        f = torch.cat([f, f[-1:].repeat(4 - r, 1, 1, 1)], dim=0)
    return f


@torch.no_grad()
def _depth_maps(frames01):
    """(F,H,W,3) [0,1] -> list of (H,W) inverse depth (larger=nearer), numpy."""
    from . import sg_depth
    raw = sg_depth.estimate_distance_depth(frames01)
    inv = sg_core.to_relative_inverse_depth(raw)
    return [x.detach().cpu().numpy().astype(np.float32) for x in inv]


# --------------------------------------------------------------------------- #
# right view: branch at r0, refresh at r1..rm, then finish alone
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _right_view(engine, states, x0s, disp, rungs, sigmas, seed, padding):
    device = states[rungs[0]].device
    r0 = rungs[0]
    x = sg_core.branch(states[r0].to(device), x0s[r0].to(device), disp[r0],
                       float(sigmas[r0 + 1]), seed, torch.float32)
    warps_log = [{"step": r0, "kind": "branch",
                  "n_hole": int(sg_core.hole_mask(disp[r0]).sum()),
                  "sigma": float(sigmas[r0 + 1])}]
    dtype = torch.float32
    for k, (a, b) in enumerate(zip(rungs, rungs[1:])):
        donor = None
        for i in range(a + 1, b + 1):
            v = engine.velocity(x, float(sigmas[i]))
            if i == b:
                donor = x - float(sigmas[i]) * v
                break
            x = _euler_step(x, v, float(sigmas[i]), float(sigmas[i + 1]))
        x, rec = sg_core.refresh(states[b].to(device), donor, disp[b],
                                 float(sigmas[b + 1]), seed, k, padding, dtype)
        warps_log.append({"step": b, "kind": "refresh", "sigma": float(sigmas[b + 1]), **rec})
        del donor
    last = rungs[-1]
    for i in range(last + 1, len(sigmas) - 1):
        v = engine.velocity(x, float(sigmas[i]))
        x = _euler_step(x, v, float(sigmas[i]), float(sigmas[i + 1]))
    return x, warps_log


# --------------------------------------------------------------------------- #
# text-to-stereo (main entry)
# --------------------------------------------------------------------------- #
def _resolve_wan_schedule(schedule, total_steps, task):
    """Built-in auto warp schedule from the actual step count (+ manual override)."""
    rungs, note = sg_core.resolve_schedule(
        schedule, total_steps, backend="wan", task=task)
    if note == "auto":
        log.info("Wan %s warp schedule: auto -> %s (%d steps)",
                 task.upper(), rungs, total_steps)
    elif note.startswith("fallback:"):
        log.warning("Wan %s schedule %r not usable (%s); auto -> %s",
                    task.upper(), schedule, note[len("fallback:"):].strip(), rungs)
    else:
        log.info("Wan %s warp schedule: manual -> %s", task.upper(), rungs)
        if total_steps >= 12 and rungs[-1] < 0.4 * total_steps:
            log.warning(
                "Wan %s manual schedule ends at step %d of %d (warp phase "
                "front-loaded); use schedule='auto' to scale rungs to the step "
                "count (would give %s)",
                task.upper(), rungs[-1], total_steps,
                sg_core.auto_schedule("wan", task, total_steps))
    return rungs


@torch.no_grad()
def text_to_stereo(model, conditioning_pos, conditioning_neg, *, encoded,
                   steps=50, shift=3.0, guidance=5.0, seed=0, schedule="auto",
                   max_disparity=32.0, padding=1, progress=None):
    """Generate a stereo pair from text -> (left_latent, right_latent, info).

    ``encoded`` is a T2S plan from StereoGraft Encode (frames unconnected): it
    carries width/height/num_frames/grid and the VAE (used to decode per-warp
    clean predictions for depth on generated frames). Returns latents
    (1,16,f,h,w float32 CPU); decode with StereoGraft Decode.
    ``schedule="auto"`` picks warp steps from ``steps`` (Wan paper fractions:
    10%,20%,30%,40%).
    """
    if encoded is None or encoded.get("mode") != "t2s":
        raise RuntimeError(
            "Wan T2S needs a T2S plan `encoded` from StereoGraft Encode: leave "
            "the Encode node's `frames` input unconnected (it outputs a plan "
            "with width/height/num_frames and the VAE).")
    vae = encoded["vae"]
    height, width = int(encoded["height"]), int(encoded["width"])
    num_frames = int(encoded["num_frames"])
    grid = tuple(int(v) for v in encoded["grid"])
    device = mm.get_torch_device()
    check_size(height, width, num_frames)
    rungs = _resolve_wan_schedule(schedule, steps, "t2s")
    grid = latent_grid(height, width, num_frames)
    sigmas = make_sigmas(steps, shift, device)
    channels = model.model.latent_format.latent_channels

    engine = _Engine(model, conditioning_pos, conditioning_neg, guidance, seed)
    engine.prepare((1, channels, *grid))

    # ---- left view: ordinary flow-matching sample, cache states / x0 at warps ----
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn((1, channels, *grid), generator=g, dtype=torch.float32).to(device) \
        * float(sigmas[0])
    states, x0s = {}, {}
    total = len(sigmas) - 1
    for i in range(total):
        sv = float(sigmas[i])
        v = engine.velocity(x, sv)
        if i in rungs:
            x0s[i] = (x - sv * v).detach().to("cpu")
        x = _euler_step(x, v, sv, float(sigmas[i + 1]))
        if i in rungs:
            states[i] = x.detach().to("cpu")
        if progress is not None:
            progress(i, total, "left")
    left_lat = x.detach().cpu()

    # ---- depth at every warp (decode clean prediction, then MoGe) ----
    disp = {}
    for r in rungs:
        maps = _depth_maps(_decode_frames(model, vae, x0s[r]))
        disp[r] = sg_core.disparity_cells(maps, grid, width, float(max_disparity))

    # ---- right view: donor chain ----
    r_lat, warps_log = _right_view(engine, states, x0s, disp, rungs, sigmas,
                                   seed, padding)
    engine.cleanup()

    info = {
        "task": "text_to_stereo", "backend": "wan21",
        "width": width, "height": height, "num_frames": num_frames,
        "steps": steps, "shift": shift, "guidance": guidance, "seed": int(seed),
        "schedule": list(rungs), "max_disparity": float(max_disparity),
        "padding": int(padding), "latent_grid": list(grid), "warps": warps_log,
    }
    return left_lat, r_lat.detach().cpu(), info


# --------------------------------------------------------------------------- #
# video-to-stereo: invert input clip to r0, branch right view from it
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _invert(engine, x_clean, sigmas, seed, stop, iters=2):
    """Fixed-point Euler inversion of the unguided ODE (upstream ``invert``).

    Returns {i: state at sigmas[i]} for i in stop..steps (CPU); states[steps]
    is the clean latent. First reverse step starts from
    ``(1 - s[n-1]) x0 + s[n-1] xi``; each step runs ``iters`` fixed-point
    updates ``cur = z + (s[i]-s[i+1]) * v(cur, sigma[i])`` (guidance=1 cond).
    """
    n = len(sigmas) - 1
    s = [float(v) for v in sigmas]
    if abs(s[n]) > 1e-8:
        raise RuntimeError("inversion expects a schedule ending at sigma 0")
    device = x_clean.device
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    xi = torch.randn(x_clean.shape, generator=g, dtype=torch.float32).to(device)
    start_guess = (1.0 - s[n - 1]) * x_clean + s[n - 1] * xi
    states = {n: x_clean.detach().to("cpu")}
    z = x_clean
    for i in range(n - 1, stop - 1, -1):
        dt = s[i] - s[i + 1]
        cur = start_guess if i == n - 1 else z
        for _ in range(max(1, int(iters))):
            v = engine.velocity_unguided(cur, s[i])
            cur = z + dt * v
        z = cur
        states[i] = z.detach().to("cpu")
    return states


@torch.no_grad()
def video_to_stereo(model, conditioning_pos, conditioning_neg, *, encoded,
                    steps=100, shift=3.0, guidance=5.0, seed=0, schedule="auto",
                    max_disparity=32.0, padding=1, invert_iters=2,
                    progress=None, depth_maps=None):
    """Convert an existing clip to stereo -> (left_latent, right_latent, info).

    ``encoded`` (StereoGraft Encode, mode='v2s') supplies the conformed frames,
    precomputed latent and effective width/height/num_frames/grid. ``depth_maps``
    (StereoGraft Depth) skips inline depth estimation. Returns latents; decode
    with StereoGraft Decode (V2S left view = exact input clip).
    ``schedule="auto"`` picks warp steps from ``steps`` (Wan paper fractions:
    30%..80%).
    """
    if encoded is None or encoded.get("mode") != "v2s":
        raise RuntimeError(
            "Wan V2S needs a V2S `encoded` bundle from StereoGraft Encode: "
            "connect the input clip to the Encode node's `frames` input.")
    device = mm.get_torch_device()
    frames01 = encoded["frames"].to(torch.float32).cpu()
    width, height = int(encoded["width"]), int(encoded["height"])
    num_frames = int(encoded["num_frames"])
    grid = tuple(int(v) for v in encoded["grid"])
    check_size(height, width, num_frames)
    log.info("Wan V2S using precomputed latent (StereoGraft Encode): %dx%d x%d frames grid=%s",
             width, height, num_frames, grid)
    rungs = _resolve_wan_schedule(schedule, steps, "v2s")
    sigmas = make_sigmas(steps, shift, device)
    channels = model.model.latent_format.latent_channels

    engine = _Engine(model, conditioning_pos, conditioning_neg, guidance, seed)
    engine.prepare((1, channels, *grid))

    # ---- invert the input clip's trajectory up to the branch step r0 ----
    x_clean = encoded["latent"].to(device=device, dtype=torch.float32)
    inv = _invert(engine, x_clean, sigmas, seed, rungs[0], invert_iters)
    states = {r: inv[r + 1] for r in rungs}
    x0s = {r: x_clean.detach().to("cpu") for r in rungs}
    del inv
    if progress is not None:
        progress(0, 1, "inverted")

    # ---- depth once, on the input clip (paper: video-to-stereo) ----
    if depth_maps is not None:
        maps = depth_maps["maps"]
    else:
        maps = _depth_maps(frames01)
    dd = sg_core.disparity_cells(maps, grid, width, float(max_disparity))
    disp = {r: dd for r in rungs}

    # ---- right view: branch at r0 + donor-chain refresh ----
    r_lat, warps_log = _right_view(engine, states, x0s, disp, rungs, sigmas,
                                   seed, padding)
    engine.cleanup()

    info = {
        "task": "video_to_stereo", "backend": "wan21",
        "width": width, "height": height, "num_frames": num_frames,
        "steps": steps, "shift": shift, "guidance": guidance, "seed": int(seed),
        "schedule": list(rungs), "max_disparity": float(max_disparity),
        "padding": int(padding), "invert_iters": int(invert_iters),
        "latent_grid": list(grid), "warps": warps_log,
    }
    return x_clean.detach().cpu(), r_lat.detach().cpu(), info
