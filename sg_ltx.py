"""StereoGraft on LTX-2.3 / LTX-2.5 via ComfyUI's native LTXAV stack.

Everything model-related is reused from ComfyUI (no ComfyUI source change):
  * model:      native ``UNETLoader`` -> ModelPatcher around ``model_base.LTXAV``
                (int8 convrot, dynamic VRAM, load/unload handled by comfy)
  * prompt:     native ``CLIPLoader(type=ltxv, gemma4...)`` + ``CLIPTextEncode``
                conditioning; goes through native ``convert_cond`` +
                ``process_conds`` (adds frame_rate / latent_shapes and keeps the
                gemma4 ``unprocessed_ltxav_embeds`` flag for the model)
  * VAE:        native ``VAELoader`` (video VAE + optional audio VAE)
  * latents:    same packed video+audio representation as native nodes
                (``pack_latents`` / ``latent_shapes`` kwarg to ``apply_model``)
  * depth:      native Depth Anything 3 via ``sg_depth``

Only the sampling control flow lives here, mirroring upstream
``stereograft/backends/ltx23.py``: left pass keeps video state/clean
prediction at the warp steps; the right view is branched at r0 and refreshed
by the donor chain.  Geometry math is the shared ``sg_core``.

Supported sampling contracts:
  * distilled LTX-2.3/2.5 checkpoints: fixed 8-step sigma table, CFG=1 (single
    conditional pass, no STG / modality guidance).
  * dev LTX-2.3/2.5 checkpoints: LTX2Scheduler sigma table (`make_sigmas(...,
    distilled=False)`), paper guidance preset for T2S (video CFG 3 / audio
    CFG 7, STG 1 @ block 28, modality guidance 3, rescale 0.7, upstream
    default negative prompt); V2S stays unguided (single conditional pass,
    audio off) with 100 steps and 3 fixed-point inversion iterations per step.
"""
from __future__ import annotations

import logging
import math
import os
import re

import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils

from . import sg_core

log = logging.getLogger("ComfyUI-StereoGraft")

LTX_CELL = 32          # one latent cell = 32 px
LTX_FPC = 8            # frames per latent cell
INVERT_SEED_OFFSET = 424242  # upstream ltx23.py

# Precomputed gemma4 embeddings so LTX runs need no TE in memory:
#   * empty prompt          -> V2S (and distilled V2S) needs no CLIPLoader
#   * default negative text -> LTX dev T2S when `negative` is unconnected
_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
LTX_EMBEDDINGS_PATH = os.path.join(_PLUGIN_DIR, "embeddings", "ltx_gemma4_empty.pt")
LTX_NEG_EMBEDDINGS_PATH = os.path.join(_PLUGIN_DIR, "embeddings", "ltx_gemma4_default_negative.pt")
_ltx_preset_cache = None
_ltx_neg_preset_cache = None

# Official distilled schedule (ltx_pipelines DISTILLED_SIGMA_VALUES), 8 steps.
DISTILLED_SIGMA_VALUES = [1.0, 0.99375, 0.9875, 0.98125, 0.975,
                          0.909375, 0.725, 0.421875, 0.0]

# LTX dev paper guidance preset (upstream LTX_2_3_PARAMS: video CFG 3,
# audio CFG 7, STG 1 @ block 28, modality guidance 3, rescale 0.7).
LTX_DEV_VIDEO_CFG = 3.0
LTX_DEV_AUDIO_CFG = 7.0
LTX_DEV_STG_SCALE = 1.0
LTX_DEV_STG_BLOCKS = (28,)
LTX_DEV_MODALITY_SCALE = 3.0
LTX_DEV_RESCALE = 0.7

# Upstream lt_pipelines DEFAULT_NEGATIVE_PROMPT (LTX dev T2S negative text).
LTX_DEFAULT_NEGATIVE_PROMPT = (
    "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
    "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
    "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
    "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
    "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
    "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
    "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
    "mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, "
    "off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward "
    "pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, "
    "inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts."
)


class LTXGuide:
    """Guidance parameters for LTX dev checkpoints (upstream MultiModalGuider)."""

    def __init__(self, video_cfg=LTX_DEV_VIDEO_CFG, audio_cfg=LTX_DEV_AUDIO_CFG,
                 stg_scale=LTX_DEV_STG_SCALE, stg_blocks=LTX_DEV_STG_BLOCKS,
                 modality_scale=LTX_DEV_MODALITY_SCALE, rescale=LTX_DEV_RESCALE):
        self.video_cfg = float(video_cfg)
        self.audio_cfg = float(audio_cfg)
        self.stg_scale = float(stg_scale)
        self.stg_blocks = tuple(int(b) for b in (stg_blocks or ()))
        self.modality_scale = float(modality_scale)
        self.rescale = float(rescale)


def parse_blocks(spec) -> tuple:
    """'28' / '28,35' / [28] -> (28,) / (28, 35)."""
    if isinstance(spec, (list, tuple)):
        return tuple(int(x) for x in spec)
    return tuple(int(x) for x in re.findall(r"\d+", str(spec)))


def resolve_ltx_mode(steps, mode="auto"):
    """LTX variant decision, derived purely from the step count.

    ``steps <= 8`` -> distilled (fixed 8-step sigma table, CFG 1);
    ``steps > 8``  -> dev (LTX2Scheduler + guidance preset).

    ``mode`` is kept in the signature only for backward compatibility with
    older callers/test scripts; it no longer influences the decision. The node
    exposes no mode widget -- everything is inferred from ``steps``.
    """
    return int(steps) <= 8


def model_kind_hint(model_patcher):
    """Best-effort (kind, filename) from the model's loader path (no load)."""
    init = getattr(model_patcher, "cached_patcher_init", None)
    try:
        args = init[1] if init and len(init) > 1 else None
        path = args[0] if args and isinstance(args[0], (str, os.PathLike)) else None
    except Exception:
        path = None
    if not path:
        return None, None
    name = os.path.basename(str(path))
    low = name.lower()
    if "distill" in low:
        return "distilled", name
    if "dev" in low:
        return "dev", name
    return None, name


def fit_size_ltx(width, height):
    """Snap LTX width/height to the nearest multiple of LTX_CELL (32 px).

    Native LTX (``EmptyLTXVLatentVideo``, step=32) uses a 32 px latent cell;
    only multiples of 32 are required by the VAE / LTXAV model (64 is NOT a
    real constraint). Values below 64 px are clamped to 64. Changed sizes are
    logged so the user sees the effective resolution.
    """
    def snap(v):
        return max(LTX_CELL * 2, int(round(float(v) / LTX_CELL)) * LTX_CELL)

    w2, h2 = snap(width), snap(height)
    if (w2, h2) != (int(width), int(height)):
        log.warning("LTX size %sx%s snapped to %dx%d (multiples of %d px)",
                    width, height, w2, h2, LTX_CELL)
    return w2, h2


def _resolve_ltx_schedule(schedule, total_steps, distilled, task, first_allowed=0):
    """Built-in auto warp schedule from the actual step count (+ manual override).

    ``schedule`` "auto"/blank uses ``sg_core.auto_schedule`` (fractional
    upstream presets scaled to ``total_steps``; LTX distilled 8 steps:
    T2S ``2,3,4,5`` / V2S ``5,6``). An explicit value is respected when valid;
    otherwise it falls back to auto with a warning instead of failing.
    """
    rungs, note = sg_core.resolve_schedule(
        schedule, total_steps, backend="ltx", task=task,
        distilled=bool(distilled), first_allowed=first_allowed)
    if note == "auto":
        log.info("LTX %s warp schedule: auto -> %s (%d steps, distilled=%s)",
                 task.upper(), rungs, total_steps, bool(distilled))
    elif note.startswith("fallback:"):
        log.warning("LTX %s schedule %r not usable (%s); auto -> %s",
                    task.upper(), schedule, note[len("fallback:"):].strip(), rungs)
    else:
        log.info("LTX %s warp schedule: manual -> %s", task.upper(), rungs)
        if total_steps >= 12 and rungs[-1] < 0.4 * total_steps:
            log.warning(
                "LTX %s manual schedule ends at step %d of %d (warp phase "
                "front-loaded); if you expected rungs scaled to the step count, "
                "use schedule='auto' (would give %s)",
                task.upper(), rungs[-1], total_steps,
                sg_core.auto_schedule("ltx", task, total_steps, distilled,
                                      first_allowed))
    return rungs


def _load_preset_file(path: str, kind: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"StereoGraft LTX preset {kind} embedding not found: {path}. Connect a "
            "CLIPLoader(type=ltxv) + CLIPTextEncode, or regenerate with "
            "example_workflows/make_ltx_embeddings.py / make_ltx_neg_embeddings.py")
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        data = torch.load(path, map_location="cpu")
    emb = data.get("positive")
    if not isinstance(emb, torch.Tensor) or emb.ndim != 3 or emb.shape[-1] != 6144:
        raise RuntimeError(f"corrupt LTX preset embedding: {getattr(emb, 'shape', None)}")
    pooled = dict(data.get("pooled") or {})
    pooled["unprocessed_ltxav_embeds"] = True
    return [[emb.contiguous(), pooled]]


def load_preset_conditioning(path: str | None = None):
    """comfy CONDITIONING for LTX V2S's empty prompt, no TE in memory.

    The pooled dict carries `unprocessed_ltxav_embeds=True`, required by
    LTXAV's native process_conds (the model splits/projects the embedding).
    """
    global _ltx_preset_cache
    if _ltx_preset_cache is not None and path is None:
        return _ltx_preset_cache
    p = path or LTX_EMBEDDINGS_PATH
    cond = _load_preset_file(p, "empty-prompt")
    if path is None:
        _ltx_preset_cache = cond
    return cond


def load_preset_negative_conditioning(path: str | None = None):
    """comfy CONDITIONING for the upstream LTX default negative prompt."""
    global _ltx_neg_preset_cache
    if _ltx_neg_preset_cache is not None and path is None:
        return _ltx_neg_preset_cache
    p = path or LTX_NEG_EMBEDDINGS_PATH
    cond = _load_preset_file(p, "default-negative")
    if path is None:
        _ltx_neg_preset_cache = cond
    return cond


def is_ltx_model(model_patcher) -> bool:
    try:
        dm = model_patcher.model.diffusion_model
    except Exception:
        return False
    return dm.__class__.__name__ == "LTXAVModel" or hasattr(dm, "audio_attn1")


def snap_frames_ltx(num_frames: int) -> int:
    """Nearest LTX frame count 8k+1 (>= 9)."""
    n = max(1, int(num_frames))
    r = (n - 1) % 8
    if r:
        n = n - r + (8 if r > 4 else 0)
    n = max(9, n)
    return n


def make_sigmas(steps: int, device, distilled: bool = True) -> torch.Tensor:
    if distilled:
        sig = DISTILLED_SIGMA_VALUES
        return torch.tensor(sig, device=device, dtype=torch.float32)
    # LTX2Scheduler defaults (ltx-core): token-count shift, stretch to terminal 0.1
    sigmas = torch.linspace(1.0, 0.0, steps + 1)
    max_shift, base_shift, terminal = 2.05, 0.95, 0.1
    tokens = 4096
    x1, x2 = 1024, 4096
    m = (max_shift - base_shift) / (x2 - x1)
    b = base_shift - m * x1
    sigma_shift = tokens * m + b
    sigmas = torch.where(sigmas != 0,
                         math.exp(sigma_shift) / (math.exp(sigma_shift) + (1 / sigmas - 1)),
                         0.0)
    nz = sigmas != 0
    one_minus_z = 1.0 - sigmas[nz]
    scale = one_minus_z[-1] / (1.0 - terminal)
    sigmas[nz] = 1.0 - (one_minus_z / scale)
    return sigmas.to(device=device, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# conditioning / latent helpers
# --------------------------------------------------------------------------- #
def _extract_cond_parts(cond):
    """comfy CONDITIONING -> (embedding tensor, pooled dict)."""
    if cond is None:
        return None, {}
    if isinstance(cond, torch.Tensor):
        return cond, {}
    if not cond or not cond[0]:
        return None, {}
    entry = cond[0]
    head = entry[0]
    extra = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
    if isinstance(head, torch.Tensor):
        return head, extra
    if isinstance(head, dict):
        return head.get("prompt", None), extra
    return None, extra


def _audio_latent_shape(audio_vae, num_frames: int, fps: float):
    fs = audio_vae.first_stage_model
    z = getattr(audio_vae, "latent_channels", None) or getattr(fs, "latent_channels", 8)
    af = fs.latent_frequency_bins
    n = fs.num_of_latents_from_frames(int(num_frames), float(fps))
    return (1, int(z), int(n), int(af))


def _dummy_audio_shape(model, num_frames: int, fps: float):
    """Valid-shaped placeholder audio latent for audio-off passes (LTXAV still
    runs audio projections/timestep code even when run_ax is disabled)."""
    dm = model.model.diffusion_model
    z = int(getattr(dm, "num_audio_channels", 8) or 8)
    af = int(getattr(dm, "audio_frequency_bins", 16) or 16)
    n = max(1, int(round(float(num_frames) / max(float(fps), 1e-3) * 25.0)))
    return (1, z, n, af)


def _guide(cond, uncond, ptb, mod, cfg, stg, modality, rescale):
    """upstream ``MultiModalGuider.calculate`` on x0 predictions."""
    pred = cond
    if uncond is not None and abs(cfg - 1.0) > 1e-6:
        pred = pred + (cfg - 1.0) * (cond - uncond)
    if ptb is not None and abs(stg) > 1e-6:
        pred = pred + stg * (cond - ptb)
    if mod is not None and abs(modality - 1.0) > 1e-6:
        pred = pred + (modality - 1.0) * (cond - mod)
    if abs(rescale) > 1e-6:
        sd = pred.std()
        csd = cond.std()
        if float(sd) > 1e-8 and float(csd) > 1e-8:
            factor = rescale * (csd / sd) + (1.0 - rescale)
            pred = pred * factor
    return pred


class _LTXEngine:
    """Native LTXAV forward with explicit load/device; returns packed x0."""

    def __init__(self, model_patcher, conditioning_pos, fps, conditioning_neg=None):
        self.patcher = model_patcher
        self.base = model_patcher.model
        self.dtype = self.base.get_dtype_inference()
        self.to = model_patcher.model_options.get("transformer_options", {})
        self.fps = float(fps)
        self.cond_pos = conditioning_pos
        self.cond_neg = conditioning_neg
        self.audio_off = False
        self.device = None
        self.ctx = None
        self.extra = {}
        self.shapes = None
        self.native_conds_pos = None
        self.native_conds_neg = None
        self.model_options = None

    def _native_conds(self, raw, dummy_noise):
        # Build conditioning exactly as native KSampler does: convert_cond ->
        # process_conds (model.extra_conds adds frame_rate, latent_shapes, ...).
        # This is the critical piece for LTXAV (gemma4 embeddings carry
        # `unprocessed_ltxav_embeds=True` and the model splits them internally).
        import comfy.sampler_helpers
        # Honor the node's fps (native LTXVConditioning does the same).
        cond = [[c[0], dict(c[1]) if len(c) > 1 and isinstance(c[1], dict) else {}]
                for c in raw]
        for c in cond:
            if len(c) > 1:
                c[1]["frame_rate"] = self.fps
        conds = {"positive": comfy.sampler_helpers.convert_cond(cond)}
        with torch.no_grad():
            comfy.samplers.process_conds(self.base, dummy_noise, conds, self.device,
                                         latent_shapes=self.shapes)
        return conds["positive"]

    def prepare(self, v_shape, a_shape, sigmas, audio_off=False):
        self.patcher.pre_run()
        mm.load_models_gpu([self.patcher])
        self.device = self.patcher.load_device
        self.shapes = [tuple(v_shape), tuple(a_shape)]
        n = int(np.prod(v_shape[1:])) + int(np.prod(a_shape[1:]))
        dummy_noise = torch.zeros((v_shape[0], 1, n), device=self.device, dtype=torch.float32)
        self.native_conds_pos = self._native_conds(self.cond_pos, dummy_noise)
        if self.cond_neg is not None:
            self.native_conds_neg = self._native_conds(self.cond_neg, dummy_noise)
        self.model_options = comfy.model_patcher.create_model_options_clone(
            self.patcher.model_options)
        topts = self.model_options.setdefault("transformer_options", {})
        topts["sample_sigmas"] = sigmas
        self.audio_off = bool(audio_off)
        if audio_off:
            # LTXAV audio-off (upstream ltx23 V2S): audio stream still runs its
            # harmless projections, but never touches the video stream.
            topts["run_ax"] = False
            topts["a2v_cross_attn"] = False
            topts["v2a_cross_attn"] = False
        log.info("LTX native conds prepared: %s fps=%s audio_off=%s audio_shape=%s neg=%s",
                 sorted(self.native_conds_pos[0].get("model_conds", {}).keys()),
                 self.fps, self.audio_off, tuple(a_shape),
                 self.native_conds_neg is not None)

    def _opts(self, extra):
        if not extra:
            return self.model_options
        mo = dict(self.model_options)
        tt = dict(mo.get("transformer_options", {}))
        tt.update(extra)
        mo["transformer_options"] = tt
        return mo

    def _pass(self, xp, t, cond, extra=None):
        with torch.no_grad():
            out = comfy.samplers.sampling_function(
                self.base, xp, t, None, cond, 1.0,
                model_options=self._opts(extra), seed=0)
        outs = comfy.utils.unpack_latents(out, self.shapes)
        vx = outs[0].to(torch.float32)
        ax = outs[1].to(torch.float32) if len(outs) > 1 and outs[1].numel() > 0 else None
        return vx, ax

    def _pack(self, v_lat, a_lat):
        b = v_lat.shape[0]
        return torch.cat([v_lat.to(self.device, torch.float32).reshape(b, 1, -1),
                          a_lat.to(self.device, torch.float32).reshape(b, 1, -1)], dim=-1)

    def predict(self, v_lat, a_lat, sigma, v_shape, a_shape):
        """One conditional denoiser call -> (video_x0, audio_x0) in float32.

        Uses comfy's native ``sampling_function`` (the exact path CFGGuider /
        KSampler use) so conditioning extras (frame_rate, latent_shapes,
        attention_mask, unprocessed ltxav embeds), device placement, dynamic
        weights and CFG=1 optimization all behave identically to native.
        """
        xp = self._pack(v_lat, a_lat)
        t = torch.full((xp.shape[0],), float(sigma), device=self.device, dtype=torch.float32)
        return self._pass(xp, t, self.native_conds_pos)

    def predict_guided(self, v_lat, a_lat, sigma, v_shape, a_shape, guide):
        """Dev-checkpoint guided denoiser -> (video_x0, audio_x0) float32.

        Mirrors upstream ltx23 ``_denoiser(guided=True)`` / ``MultiModalGuider``:
          pred = cond + (cfg-1)(cond-uncond) + stg(cond-ptb)
                 + (modality-1)(cond-mod)
          rescale: pred *= rescale * cond.std()/pred.std() + (1-rescale)
        Video and audio are guided separately (CFG 3 / 7, STG @ block 28,
        modality 3, rescale 0.7). STG uses ComfyUI's native self-attention
        passthrough (`stg_self_attn_blocks`); isolated modality severs
        a2v/v2a cross-attention like native ``LTXVModalityGuidance``.
        """
        xp = self._pack(v_lat, a_lat)
        t = torch.full((xp.shape[0],), float(sigma), device=self.device, dtype=torch.float32)
        cv, ca = self._pass(xp, t, self.native_conds_pos)
        vcfg = float(guide.video_cfg)
        acfg = float(guide.audio_cfg)
        need_cfg = abs(vcfg - 1.0) > 1e-6 or (not self.audio_off and abs(acfg - 1.0) > 1e-6)
        if need_cfg and self.native_conds_neg is None:
            raise RuntimeError(
                "LTX dev guidance needs a `negative` conditioning (connect a "
                "CLIPTextEncode with the negative prompt, or leave `negative` "
                "unconnected to use the preset default-negative embedding).")
        un_v, un_a = (self._pass(xp, t, self.native_conds_neg) if need_cfg else (None, None))
        stg = float(guide.stg_scale)
        blocks = tuple(int(b) for b in (guide.stg_blocks or ()))
        use_stg = abs(stg) > 1e-6 and len(blocks) > 0
        pb_v, pb_a = (self._pass(xp, t, self.native_conds_pos,
                                 {"stg_self_attn_blocks": frozenset(blocks)})
                      if use_stg else (None, None))
        mscale = float(guide.modality_scale)
        # audio-off passes already sever a2v/v2a globally, so isolated-modality
        # guidance is only meaningful when the audio stream is active
        use_mod = (abs(mscale - 1.0) > 1e-6) and (not self.audio_off) and (ca is not None)
        md_v, md_a = (self._pass(xp, t, self.native_conds_pos,
                                 {"a2v_cross_attn": False, "v2a_cross_attn": False})
                      if use_mod else (None, None))
        gv = _guide(cv, un_v, pb_v, md_v, vcfg, stg if use_stg else 0.0,
                    mscale if use_mod else 1.0, float(guide.rescale))
        if ca is None or self.audio_off:
            return gv, ca
        ga = _guide(ca, un_a, pb_a, md_a, acfg, stg if use_stg else 0.0,
                    mscale if use_mod else 1.0, float(guide.rescale))
        return gv, ga


def _step(x, x0, sigma, sigma_next):
    """Euler step for flow matching: v = (x - x0)/sigma; x' = x + (s' - s) v."""
    if x.numel() == 0:
        return x
    if abs(float(sigma)) < 1e-8:
        return x
    v = (x - x0) / float(sigma)
    return x + (float(sigma_next) - float(sigma)) * v


@torch.no_grad()
def _decode_video(vae, v_lat):
    """video latent (1,128,f,h,w) -> (T,H,W,3) float32 [0,1]."""
    raw = vae.decode(v_lat.to(torch.float32))
    raw = raw.detach().float().cpu()
    if raw.ndim == 5 and raw.shape[-1] == 3:
        frames = raw[0]
    elif raw.ndim == 5 and raw.shape[1] == 3:
        frames = raw[0].permute(1, 2, 3, 0)
    elif raw.ndim == 4:
        frames = raw
    else:
        raise RuntimeError(f"unexpected LTX VAE decode layout {tuple(raw.shape)}")
    return frames.clamp(0.0, 1.0)


@torch.no_grad()
def _depth_maps(frames01):
    """Upstream-faithful depth: joint sliding-window DA3 -> raw inverse depth.

    ``sg_depth._run_da3`` now returns relative inverse depth (1/d, unnormalized)
    after affine-aligning overlapping windows, matching upstream
    ``core/depth.py``. Do NOT normalize again here -- ``disparity_cells`` does
    the single clip-wide min/max normalization, exactly as upstream.
    """
    from . import sg_depth
    inv = sg_depth.estimate_inverse_depth(frames01)  # (F,H,W) raw inverse depth
    return [x.detach().cpu().numpy().astype(np.float32) for x in inv]


def _ltx_disparity(maps, grid, width, d_max_px, tag=""):
    """Official semantics: d_max is output-pixel disparity, used verbatim.

    Upstream `configs/ltx23_*.yaml` all use `max_disparity: 32` with the 32 px
    LTX cell and still get holes -- scaling d_max by the cell ratio is WRONG
    (verified against upstream tests/RESULTS.md: LTX v2s d=32 -> 45 holes per
    refresh). This wrapper only adds diagnostics; the formula is byte-identical
    to upstream `core/geometry.disparity_cells`.
    """
    disp = sg_core.disparity_cells(maps, grid, width, float(d_max_px))
    w = sg_core.shift_cells(disp)
    log.info("LTX %s disparity: d_max=%.1fpx (cell=%.1fpx), disp_max=%.2f cells, "
             "frac(w!=0)=%.3f, n_hole=%d",
             tag, float(d_max_px), width / grid[2], float(disp.max()),
             float((w != 0).float().mean()), int(sg_core.hole_mask(disp).sum()))
    return disp


# --------------------------------------------------------------------------- #
# text-to-stereo (distilled, unguided)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def text_to_stereo(model, audio_vae, conditioning_pos, *, encoded,
                   fps=24.0, steps=8, seed=0, schedule="auto",
                   max_disparity=32.0, padding=1, cfg=1.0,
                   distilled=True, progress=None,
                   conditioning_neg=None, guide=None):
    """Generate a stereo pair from text with LTX-2.3/2.5 -> (left, right, info).

    ``encoded`` is a T2S plan from StereoGraft Encode (frames unconnected): it
    carries snapped width/height/num_frames/grid plus the VAE (used to decode
    per-warp clean predictions for depth on generated frames). Left/right are
    returned as latents (1,128,f,h,w float32 CPU); decode with StereoGraft
    Decode. ``distilled=True``: fixed 8-step table, CFG=1 (single conditional
    pass). ``distilled=False``: LTX2Scheduler over ``steps`` and the dev
    guidance preset (video CFG from ``cfg`` / audio CFG 7, STG 1@28, modality
    3, rescale 0.7) using ``conditioning_neg`` as the negative prompt.
    """
    device = mm.get_torch_device()
    if encoded is None or encoded.get("mode") != "t2s":
        raise RuntimeError(
            "LTX T2S needs a T2S plan `encoded` from StereoGraft Encode: leave "
            "the Encode node's `frames` input unconnected (it outputs a plan "
            "with width/height/num_frames and the VAE).")
    vae = encoded["vae"]
    width, height = int(encoded["width"]), int(encoded["height"])
    num_frames = int(encoded["num_frames"])
    grid = tuple(int(v) for v in encoded["grid"])
    sigmas = make_sigmas(steps, device, distilled=bool(distilled))
    total_steps = len(sigmas) - 1
    if not distilled and guide is None:
        guide = LTXGuide(video_cfg=float(cfg))
    rungs = _resolve_ltx_schedule(schedule, total_steps, bool(distilled),
                                  "t2s")
    last = rungs[-1]
    log.info("LTX T2S %dx%d x%d frames grid=%s steps=%d distilled=%s sigmas=%s rungs=%s",
             width, height, num_frames, grid, total_steps, bool(distilled),
             [round(float(s), 4) for s in sigmas], rungs)
    if not distilled:
        log.info("LTX dev guidance: video_cfg=%.2f audio_cfg=%.2f stg=%.2f@%s "
                 "modality=%.2f rescale=%.2f neg=%s",
                 guide.video_cfg, guide.audio_cfg, guide.stg_scale,
                 list(guide.stg_blocks), guide.modality_scale, guide.rescale,
                 conditioning_neg is not None)

    channels = int(model.model.latent_format.latent_channels)  # 128
    v_shape = (1, channels, *grid)
    if audio_vae is not None:
        a_shape = _audio_latent_shape(audio_vae, num_frames, fps)
        audio_off = False
    else:
        a_shape = _dummy_audio_shape(model, num_frames, fps)
        audio_off = True
        log.info("LTX T2S without audio VAE: audio off with placeholder %s", a_shape)

    engine = _LTXEngine(model, conditioning_pos, fps, conditioning_neg=conditioning_neg)
    engine.prepare(v_shape, a_shape, sigmas, audio_off=audio_off)

    def denoise(v_lat, a_lat, sv):
        if distilled:
            return engine.predict(v_lat, a_lat, sv, v_shape, a_shape)
        return engine.predict_guided(v_lat, a_lat, sv, v_shape, a_shape, guide)

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    v_lat = (torch.randn(v_shape, generator=g, dtype=torch.float32)
             .to(device=device) * float(sigmas[0]))
    if audio_vae is not None:
        a_lat = (torch.randn(a_shape, generator=g, dtype=torch.float32)
                 .to(device=device) * float(sigmas[0]))
    else:
        a_lat = torch.zeros(a_shape, device=device, dtype=torch.float32)

    # ---- left pass: cache state / x0 (video) and audio state at warps -------
    left_v, left_x0, left_a = {}, {}, {}
    for i in range(total_steps):
        sv = float(sigmas[i])
        sn = float(sigmas[i + 1])
        v_x0, a_x0 = denoise(v_lat, a_lat, sv)
        if i in rungs:
            left_x0[i] = v_x0.detach().cpu()
        v_lat = _step(v_lat, v_x0, sv, sn)
        if a_lat.numel() > 0 and a_x0 is not None:
            a_lat = _step(a_lat, a_x0, sv, sn)
        if i in rungs:
            left_v[i] = v_lat.detach().cpu()
        if i <= last:
            left_a[i] = a_lat.detach().cpu() if a_lat.numel() > 0 else None
        if progress is not None:
            progress(i, total_steps, "left")
    left_lat = v_lat.detach().cpu()

    # ---- per-warp depth on the decoded clean prediction ---------------------
    disp = {}
    for r in rungs:
        frames_r = _decode_video(vae, left_x0[r])
        maps = _depth_maps(frames_r)
        disp[r] = _ltx_disparity(maps, grid, width, float(max_disparity), "T2S@%d" % r)
    # The LAST refresh replaces the right state with shift(left_state, disp[last]).
    # If that disparity rounds to zero almost everywhere, the refresh copies the
    # left state into the right view and the remaining steps produce a flat
    # (non-stereo) result.  Seen with the 8-step distilled checkpoint at
    # 704x1216x121 / d_max=32: only 1.2% of cells shifted at the last rung.
    last_shift_frac = float((sg_core.shift_cells(disp[last]) != 0).float().mean())
    if last_shift_frac < 0.05:
        log.warning(
            "LTX T2S: last warp rung step=%d shifts only %.1f%% of latent cells "
            "(max_disparity=%.1f px, disp_max=%.2f cells). The refresh at this rung "
            "replaces the right view with the (almost) unshifted left state, so the "
            "final video will show little or no stereo. Increase max_disparity "
            "(e.g. 64 for the 8-step distilled path) or use the paper dev setup "
            "(dev checkpoint, steps=50, cfg=3.0, default negative).",
            last, 100.0 * last_shift_frac, float(max_disparity),
            float(disp[last].max()))

    # ---- right view: branch at r0, donor-chain refresh at r1..last ----------
    r0 = rungs[0]
    right_v = sg_core.branch(left_v[r0].to(device), left_x0[r0].to(device),
                             disp[r0].to(device), float(sigmas[r0 + 1]), seed, torch.float32)
    warps = [{"step": r0, "kind": "branch",
              "n_hole": int(sg_core.hole_mask(disp[r0]).sum()),
              "sigma": float(sigmas[r0 + 1])}]
    right_a = None
    if r0 == last and left_a.get(last) is not None:
        right_a = left_a[last].to(device)
    k_ref = 0
    rung_set = set(rungs[1:])
    for i in range(r0 + 1, total_steps):
        sv = float(sigmas[i])
        sn = float(sigmas[i + 1])
        if i <= last:
            a_in = left_a[i].to(device) if left_a.get(i) is not None else torch.zeros(a_shape, device=device)
        else:
            if right_a is None:
                a_in = left_a[last].to(device) if left_a.get(last) is not None else torch.zeros(a_shape, device=device)
                right_a = a_in
            a_in = right_a
        v_x0, a_x0 = denoise(right_v, a_in, sv)
        right_v = _step(right_v, v_x0, sv, sn)
        if i <= last:
            if i in rung_set:
                right_v, rec = sg_core.refresh(
                    left_v[i].to(device), v_x0, disp[i].to(device), sn,
                    seed, k_ref, int(padding), torch.float32)
                warps.append({"step": i, "kind": "refresh", "sigma": sn, **rec})
                k_ref += 1
            if i == last and left_a.get(last) is not None:
                right_a = left_a[last].to(device)
        else:
            if right_a is not None and right_a.numel() > 0 and a_x0 is not None and a_x0.numel() > 0:
                right_a = _step(right_a, a_x0, sv, sn)
        if progress is not None:
            progress(i, total_steps, "right")
    right_lat = right_v.detach().cpu()
    log.info("LTX T2S done: %s", warps)

    if distilled:
        guidance_txt = "none (CFG 1)"
    else:
        guidance_txt = (f"dev: video_cfg={guide.video_cfg:.2f}, audio_cfg={guide.audio_cfg:.2f}, "
                        f"stg={guide.stg_scale:.2f}@{list(guide.stg_blocks)}, "
                        f"modality={guide.modality_scale:.2f}, rescale={guide.rescale:.2f}")
    info = {
        "task": "text_to_stereo", "backend": "ltx23",
        "width": width, "height": height, "num_frames": num_frames, "fps": fps,
        "steps": total_steps, "distilled": bool(distilled), "guidance": guidance_txt,
        "seed": int(seed), "schedule": list(rungs), "max_disparity": float(max_disparity),
        "padding": int(padding), "latent_grid": list(grid),
        "last_rung_shift_frac": last_shift_frac, "warps": warps,
    }
    return left_lat, right_lat, info


# --------------------------------------------------------------------------- #
# video-to-stereo: invert the input clip, branch right view from its trajectory
# --------------------------------------------------------------------------- #
@torch.no_grad()
def conform_video_frames_ltx(frames, height, width, num_frames=None):
    """comfy IMAGE -> (F,H,W,3) float32 [0,1] conformed to LTX 8k+1 frames."""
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
    count = int(f.shape[0])
    target = snap_frames_ltx(num_frames if num_frames is not None else count)
    if count < target:
        f = torch.cat([f, f[-1:].repeat(target - count, 1, 1, 1)], dim=0)
    elif count > target:
        f = f[:target]
    return f


@torch.no_grad()
def _encode_latent(model, vae, frames01):
    """Native VAE.encode + latent_format.process_in (identity on LTX)."""
    base = model.model if hasattr(model, "model") else model
    raw = vae.encode(frames01.to(torch.float32))
    raw = raw.detach().to(torch.float32).cpu()
    return base.process_latent_in(raw)


@torch.no_grad()
def _invert(engine, x_clean, sigmas, stop, iters, seed, v_shape, a_shape):
    """Fixed-point Euler inversion (unguided, audio off) -> states at sigmas[k].

    Mirrors upstream ``backends/ltx23.py::invert``: the last reverse step starts
    from ``(1 - s[n-1]) x0 + s[n-1] xi``; each step iterates
    ``cur = z + (s[i] - s[i+1]) * (cur - x0_hat(cur, s[i])) / s[i]``.
    """
    n = len(sigmas) - 1
    s = [float(v) for v in sigmas]
    if abs(s[n]) > 1e-8:
        raise RuntimeError("inversion expects a schedule ending at sigma 0")
    device = engine.device
    x0 = x_clean.to(device=device, dtype=torch.float32)
    a_empty = torch.zeros(a_shape, device=device, dtype=torch.float32)
    g = torch.Generator(device="cpu").manual_seed(int(seed) + INVERT_SEED_OFFSET)
    eps = torch.randn(x0.shape, generator=g, dtype=torch.float32).to(device)
    start_guess = (1.0 - s[n - 1]) * x0 + s[n - 1] * eps
    states = {n: x0.detach().cpu()}
    z = x0
    for i in range(n - 1, stop - 1, -1):
        dt = s[i] - s[i + 1]
        cur = start_guess if i == n - 1 else z
        for _ in range(max(1, int(iters))):
            vx0, _ = engine.predict(cur, a_empty, s[i], v_shape, a_shape)
            v = (cur - vx0) / s[i]
            cur = z + dt * v
        z = cur
        states[i] = z.detach().cpu()
    return states


@torch.no_grad()
def video_to_stereo(model, conditioning_pos, *, encoded, fps=24.0,
                    steps=8, seed=0, schedule="auto",
                    max_disparity=32.0, padding=1, invert_iters=2,
                    distilled=True, progress=None, depth_maps=None):
    """LTX V2S: the input clip is the left view -> (left_latent, right_latent, info).

    ``encoded`` (StereoGraft Encode, mode='v2s') carries the conformed frames,
    the encoded latent and the effective width/height/num_frames/grid;
    ``depth_maps`` (StereoGraft Depth) skips inline depth estimation. Returns
    latents (1,128,f,h,w float32 CPU); decode with StereoGraft Decode. Audio is
    intentionally off (upstream ltx23 V2S) and the pass stays unguided (single
    conditional call) for distilled and dev checkpoints; dev only switches the
    sigma table to LTX2Scheduler over ``steps``.
    """
    device = mm.get_torch_device()
    if encoded is None or encoded.get("mode") != "v2s":
        raise RuntimeError(
            "LTX V2S needs a V2S `encoded` bundle from StereoGraft Encode: "
            "connect the input clip to the Encode node's `frames` input.")
    frames01 = encoded["frames"].to(torch.float32).cpu()
    width, height = int(encoded["width"]), int(encoded["height"])
    num_frames = int(encoded["num_frames"])
    grid = tuple(int(v) for v in encoded["grid"])
    log.info("LTX V2S using precomputed latent (StereoGraft Encode): %dx%d x%d frames grid=%s",
             width, height, num_frames, grid)
    sigmas = make_sigmas(steps, device, distilled=bool(distilled))
    total_steps = len(sigmas) - 1
    rungs = _resolve_ltx_schedule(schedule, total_steps, bool(distilled),
                                  "v2s", first_allowed=1)
    channels = int(model.model.latent_format.latent_channels)
    v_shape = (1, channels, *grid)
    a_shape = _dummy_audio_shape(model, num_frames, fps)  # audio off (placeholder)
    log.info("LTX V2S %dx%d x%d frames grid=%s steps=%d distilled=%s rungs=%s invert_iters=%d",
             width, height, num_frames, grid, total_steps, bool(distilled), rungs, invert_iters)

    engine = _LTXEngine(model, conditioning_pos, fps)
    engine.prepare(v_shape, a_shape, sigmas, audio_off=True)
    x_clean = encoded["latent"].to(device=device, dtype=torch.float32)
    if tuple(x_clean.shape) != v_shape:
        raise RuntimeError(f"unexpected LTX VAE encode shape {tuple(x_clean.shape)} != {v_shape}")

    # ---- invert the input clip's trajectory to the first warp step ---------
    inv = _invert(engine, x_clean, sigmas, rungs[0], invert_iters, seed, v_shape, a_shape)
    states = {r: inv[r + 1] for r in rungs}
    del inv
    if progress is not None:
        progress(0, 1, "inverted")

    # ---- depth once, on the input clip (paper: video-to-stereo) ------------
    if depth_maps is not None:
        maps = depth_maps["maps"]
    else:
        maps = _depth_maps(frames01)
    dd = _ltx_disparity(maps, grid, width, float(max_disparity), "V2S")
    disp = {r: dd for r in rungs}

    # ---- right view: branch + donor-chain refresh, then finish alone -------
    a_empty = torch.zeros(a_shape, device=device, dtype=torch.float32)
    r0 = rungs[0]
    right_v = sg_core.branch(states[r0].to(device), x_clean.to(device),
                             disp[r0].to(device), float(sigmas[r0 + 1]),
                             seed, torch.float32)
    warps = [{"step": r0, "kind": "branch",
              "n_hole": int(sg_core.hole_mask(disp[r0]).sum()),
              "sigma": float(sigmas[r0 + 1])}]
    for k, (a, b) in enumerate(zip(rungs, rungs[1:])):
        donor = None
        for i in range(a + 1, b + 1):
            vx0, _ = engine.predict(right_v, a_empty, float(sigmas[i]), v_shape, a_shape)
            if i == b:
                donor = vx0
                break
            right_v = _step(right_v, vx0, float(sigmas[i]), float(sigmas[i + 1]))
        right_v, rec = sg_core.refresh(states[b].to(device), donor, disp[b].to(device),
                                       float(sigmas[b + 1]), seed, k, int(padding),
                                       torch.float32)
        warps.append({"step": b, "kind": "refresh", "sigma": float(sigmas[b + 1]), **rec})
        del donor
    last = rungs[-1]
    for i in range(last + 1, len(sigmas) - 1):
        vx0, _ = engine.predict(right_v, a_empty, float(sigmas[i]), v_shape, a_shape)
        right_v = _step(right_v, vx0, float(sigmas[i]), float(sigmas[i + 1]))

    log.info("LTX V2S done: %s", warps)
    info = {
        "task": "video_to_stereo", "backend": "ltx23",
        "width": width, "height": height, "num_frames": num_frames, "fps": fps,
        "steps": total_steps, "distilled": bool(distilled), "guidance": "none (CFG 1)",
        "seed": int(seed), "schedule": list(rungs), "max_disparity": float(max_disparity),
        "padding": int(padding), "invert_iters": int(invert_iters),
        "latent_grid": list(grid), "warps": warps,
    }
    return x_clean.detach().cpu(), right_v.detach().cpu(), info
