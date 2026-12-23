"""Pre/Post-sampler for StereoGraft: Encode (V2S / T2S plan), Depth, Decode.

The sampler only samples: it takes the ``encoded`` bundle (plus optional depth
maps) and returns left/right latents. Everything VAE-related lives around it:

  * ``StereoGraft Encode`` (optional IMAGE frames + VAE + width/height/frames):
      - frames connected  -> V2S: conform + VAE encode -> bundle with latent
      - frames unconnected -> T2S: plan only (no latent; starts from noise)
    The bundle also carries the VAE object. It is used by the T2S sampler to
    decode per-warp clean predictions (needed for depth on generated frames)
    and by ``StereoGraft Decode`` for the final decode, so VAE does NOT need to
    be wired to the sampler.
  * ``StereoGraft Depth``: encoded -> inverse depth maps (V2S only; a T2S plan
    has no input clip, depth is estimated per warp inside the sampler).
  * ``StereoGraft Decode``: encoded + left/right latents -> IMAGE outputs
    (left, right, sbs, anaglyph). V2S left view is the exact conformed input
    clip; T2S decodes both latents.
"""
from __future__ import annotations

import logging

import torch

from . import sg_ltx, sg_sampler

log = logging.getLogger("ComfyUI-StereoGraft")

ENCODED_TYPE = "STEREOGRAFT_ENCODED"
DEPTHMAPS_TYPE = "STEREOGRAFT_DEPTHMAPS"


def backend_from_vae(vae) -> str:
    """Infer the backbone family from ComfyUI's VAE object.

    * LTX video VAEs (incl. LTX-2.5) have ``latent_channels == 128``.
    * Wan 2.1 VAE has ``latent_channels == 16``.

    Using the VAE (not MODEL) lets the encode node stay cached when the user
    only swaps the diffusion model.
    """
    lc = int(getattr(vae, "latent_channels", 0) or 0)
    if lc == 128:
        return "ltx"
    if lc == 16:
        return "wan"
    raise RuntimeError(
        "StereoGraft Encode: cannot infer Wan/LTX backend from VAE "
        f"latent_channels={lc} (expected 16 for Wan 2.1 or 128 for LTX).")


@torch.no_grad()
def encode_plan(frames, vae, width: int, height: int, num_frames: int) -> dict:
    """Build the sampler input bundle for V2S (frames given) or T2S (None).

    V2S bundle keys: mode='v2s', backend, frames (F,H,W,3 f32 CPU), latent
    (1,C,f,h,w f32 CPU, process_in-scaled), width, height, num_frames, grid,
    vae.
    T2S bundle: mode='t2s', frames=None, latent=None, effective snapped
    width/height/num_frames/grid, backend, vae.
    """
    backend = backend_from_vae(vae)
    n_req = int(num_frames)

    if frames is None:
        # ---- T2S plan: no input clip; sampler starts from noise -----------
        if backend == "ltx":
            w, h = sg_ltx.fit_size_ltx(int(width), int(height))
            n = sg_ltx.snap_frames_ltx(n_req)
            grid = ((n - 1) // sg_ltx.LTX_FPC + 1,
                    h // sg_ltx.LTX_CELL, w // sg_ltx.LTX_CELL)
        else:
            w, h = int(width), int(height)
            n = sg_sampler.snap_num_frames(n_req)
            sg_sampler.check_size(h, w, n)
            grid = sg_sampler.latent_grid(h, w, n)
        log.info("StereoGraft Encode: T2S plan (no frames) backend=%s %dx%d x%d "
                 "frames grid=%s", backend, w, h, n, tuple(grid))
        return {
            "mode": "t2s",
            "backend": backend,
            "frames": None,
            "latent": None,
            "width": int(w),
            "height": int(h),
            "num_frames": int(n),
            "grid": tuple(int(v) for v in grid),
            "vae": vae,
        }

    # ---- V2S: conform frames + VAE encode (process_in-scaled latent) -------
    if backend == "ltx":
        w, h = sg_ltx.fit_size_ltx(int(width), int(height))
        frames01 = sg_ltx.conform_video_frames_ltx(frames, h, w, n_req)
        n = int(frames01.shape[0])
        grid = ((n - 1) // sg_ltx.LTX_FPC + 1,
                h // sg_ltx.LTX_CELL, w // sg_ltx.LTX_CELL)
        latent = vae.encode(frames01.to(torch.float32))
        latent = latent.detach().to(torch.float32).cpu()
        # LTX latent_format.process_in is identity (scale_factor == 1.0)
    else:
        w, h = int(width), int(height)
        frames01 = sg_sampler.conform_video_frames(frames, h, w, num_frames=n_req)
        n = int(frames01.shape[0])
        sg_sampler.check_size(h, w, n)
        grid = sg_sampler.latent_grid(h, w, n)
        raw = vae.encode(frames01.to(torch.float32))
        raw = raw.detach().to(torch.float32).cpu()
        import comfy.latent_formats as _lf
        latent = _lf.Wan21().process_in(raw)
    frames01 = frames01.to(torch.float32).cpu().contiguous()
    log.info("StereoGraft Encode: V2S backend=%s %dx%d x%d frames grid=%s latent=%s",
             backend, w, h, n, tuple(grid), tuple(latent.shape))
    return {
        "mode": "v2s",
        "backend": backend,
        "frames": frames01,
        "latent": latent.contiguous(),
        "width": int(w),
        "height": int(h),
        "num_frames": int(n),
        "grid": tuple(int(v) for v in grid),
        "vae": vae,
    }


def encode_v2s(frames, vae, width: int, height: int, num_frames: int) -> dict:
    """Compatibility alias for V2S (frames required)."""
    return encode_plan(frames, vae, width, height, num_frames)


@torch.no_grad()
def depth_maps_v2s(encoded: dict) -> dict:
    """Estimate inverse-depth maps on the conformed V2S frames.

    For a T2S plan there is no input clip: returns a placeholder (maps=None)
    so wiring the Depth node is harmless; the sampler estimates depth per warp
    on generated frames instead.
    """
    backend = encoded["backend"]
    if encoded.get("mode") != "v2s" or encoded.get("frames") is None:
        log.info("StereoGraft Depth: T2S plan has no input clip -- depth is "
                 "estimated per warp inside the sampler; skip")
        return {
            "maps": None,
            "mode": encoded.get("mode", "t2s"),
            "backend": backend,
            "grid": encoded["grid"],
            "width": encoded["width"],
            "num_frames": encoded["num_frames"],
        }
    frames = encoded["frames"]
    if backend == "ltx":
        maps = sg_ltx._depth_maps(frames)
    else:
        maps = sg_sampler._depth_maps(frames)
    log.info("StereoGraft Depth: backend=%s maps=%d x %s",
             backend, len(maps), tuple(maps[0].shape) if maps else None)
    return {
        "maps": maps,
        "mode": "v2s",
        "backend": backend,
        "grid": encoded["grid"],
        "width": encoded["width"],
        "num_frames": encoded["num_frames"],
    }


@torch.no_grad()
def _decode_latent(backend: str, vae, latent) -> torch.Tensor:
    """(1,C,f,h,w) scaled latent -> (T,H,W,3) float32 [0,1] on CPU."""
    lat = latent["samples"] if isinstance(latent, dict) else latent
    lat = lat.to(torch.float32)
    if backend == "wan":
        import comfy.latent_formats as _lf
        lat = _lf.Wan21().process_out(lat)
    raw = vae.decode(lat)  # comfy handles device/load; [0,1] output convention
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
def decode_stereo(encoded: dict, left_latent, right_latent):
    """Decode sampler latents -> (left, right) frames (T,H,W,3) float32 [0,1].

    V2S: left view is the exact conformed input clip stored in ``encoded``
    (no VAE round-trip); right is decoded from its latent.
    T2S: both views are decoded from latents.
    """
    backend = encoded["backend"]
    vae = encoded["vae"]
    if encoded.get("mode") == "v2s":
        left = encoded["frames"].to(torch.float32).clamp(0.0, 1.0).cpu()
    else:
        left = _decode_latent(backend, vae, left_latent)
    right = _decode_latent(backend, vae, right_latent)
    log.info("StereoGraft Decode: backend=%s mode=%s left=%s right=%s",
             backend, encoded.get("mode"), tuple(left.shape), tuple(right.shape))
    return left, right
