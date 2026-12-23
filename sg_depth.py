"""
Depth branch for StereoGraft, ComfyUI-native.

Primary: Depth Anything 3 via ComfyUI's own stack
  * loader:     comfy.sd.load_diffusion_model (same as native LoadDA3Model)
  * preprocess: comfy.ldm.depth_anything_3.preprocess.preprocess_image
  * network:    ModelPatcher.model.diffusion_model -> out["depth"]
    (mirrors comfy_extras/nodes_depth_anything_3._run_da3)
  This is the model the StereoGraft paper uses (DA3 mono).

Fallback: MoGe-2 (comfy.ldm.moge.model.MoGeModel) for setups without DA3.

Both produce a distance-like depth map (larger = farther). The sampler
converts it with sg_core.to_relative_inverse_depth into the paper's
"larger = nearer" relative inverse depth before computing disparity.

Model load/unload uses comfy.model_management only; no source is modified.
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as mm

log = logging.getLogger("ComfyUI-StereoGraft")

_ESTIMATOR = None   # cached default depth model (hidden state, not a node input)


# --------------------------------------------------------------------------- #
# loaders (mirror native nodes: LoadDA3Model / LoadMoGeModel)
# --------------------------------------------------------------------------- #
def load_da3(path: str, weight_dtype: str = "default"):
    """Load a DA3 checkpoint the same way ComfyUI's LoadDA3Model node does."""
    import comfy.sd
    model_options = {}
    if weight_dtype == "fp16":
        model_options["dtype"] = torch.float16
    elif weight_dtype == "bf16":
        model_options["dtype"] = torch.bfloat16
    elif weight_dtype == "fp32":
        model_options["dtype"] = torch.float32
    return comfy.sd.load_diffusion_model(path, model_options=model_options)


def _da3_layout(path: str):
    """Detect DA3 checkpoint layout without loading tensors.

    "comfy"    : repackaged for ComfyUI's Dinov2Model (converted by convert_da3.py)
    "official" : raw depth_anything_3 state dict (``model.backbone.pretrained.*``)
    None       : not a DA3 safetensors file / unknown layout
    """
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            keys = set(f.keys())
    except Exception:
        return None
    if "model.backbone.embeddings.patch_embeddings.projection.weight" in keys:
        return "comfy"
    if any(k.startswith("model.backbone.pretrained.") for k in keys):
        return "official"
    return None


def _resolve_da3_config(weight_path: str, config_path: str | None = None):
    """Find the official model config JSON.

    Resolution order: explicit path (if any) -> plugin-directory config.json
    (the shipped da3-large config) -> sibling of the weight file
    (config.json / <stem>.json / <stem>.config.json) -> None (built-in
    da3-large preset, identical to upstream configs/da3-large.yaml).
    """
    if config_path:
        if os.path.isfile(config_path):
            return config_path
        log.warning("StereoGraft DA3: config_path %r not found; auto-detecting", config_path)
    plugin_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if os.path.isfile(plugin_cfg):
        return plugin_cfg
    d = os.path.dirname(os.path.abspath(weight_path))
    stem = os.path.splitext(os.path.basename(weight_path))[0]
    for cand in (os.path.join(d, "config.json"),
                 os.path.join(d, stem + ".json"),
                 os.path.join(d, stem + ".config.json")):
        if os.path.isfile(cand):
            return cand
    return None


class NativeDA3Estimator:
    """Wrapper over the official ``depth_anything_3.api.DepthAnything3`` model.

    Loaded from a raw official checkpoint (+ optional config.json). Inference
    goes through the official ``DepthAnything3.inference`` (multi-view joint
    forward), with the upstream StereoGraft sliding-window + affine alignment
    applied in ``_run_da3_native``.
    """

    kind = "da3_native"

    def __init__(self, api, path: str, config_path: str | None = None):
        self.api = api
        self.path = path
        self.config_path = config_path
        self._device = torch.device("cpu")


def is_da3_native(estimator) -> bool:
    return getattr(estimator, "kind", None) == "da3_native"


def load_da3_native(path: str, config_path: str | None = None,
                    weight_dtype: str = "default"):
    """Load a raw official DA3 checkpoint via the depth_anything_3 pip package.

    The checkpoint keys match ``DepthAnything3.state_dict()`` directly (the
    raw ``dpt`` aux-head keys ``model.head.scratch.output_conv2_aux.*`` are
    missing from the released checkpoint; they are unused for depth, so they
    are loaded with strict=False). When ``config_path`` / a sibling
    config.json is present its architecture is built from that config;
    otherwise the built-in da3-large preset (identical to upstream
    da3-large.yaml) is used.
    """
    try:
        from depth_anything_3.api import DepthAnything3
        from depth_anything_3.cfg import create_object
        from depth_anything_3.registry import MODEL_REGISTRY
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Loading the raw official DA3 checkpoint requires the "
            "`depth_anything_3` package (pip install depth-anything-3).") from exc

    cfg_file = _resolve_da3_config(path, config_path)
    model_name = "da3-large"
    custom_cfg = None
    if cfg_file:
        with open(cfg_file, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict):
            model_name = str(raw.get("model_name") or model_name)
            custom_cfg = raw.get("config")
    if model_name not in MODEL_REGISTRY:
        log.warning("StereoGraft DA3 native: unknown model_name %r; using da3-large", model_name)
        model_name = "da3-large"

    api = DepthAnything3(model_name)
    if custom_cfg is not None:
        # Build the network exactly from the supplied config (mirrors the HF
        # config.json layout: {"model_name": ..., "config": {...}}).
        api.model = create_object(OmegaConf.create(custom_cfg))
        api.model.eval()

    sd = load_file(path, device="cpu")
    missed, unexpected = api.load_state_dict(sd, strict=False)
    del sd
    missing_aux = [k for k in missed if "output_conv2_aux" in k]
    missing_other = [k for k in missed if "output_conv2_aux" not in k]
    if missing_other:
        log.warning("StereoGraft DA3 native: missing keys: %s", missing_other[:10])
    if unexpected:
        log.warning("StereoGraft DA3 native: unexpected keys: %s", unexpected[:10])
    if weight_dtype == "fp16":
        api.to(torch.float16)
    elif weight_dtype == "bf16":
        api.to(torch.bfloat16)
    elif weight_dtype == "fp32":
        api.to(torch.float32)
    api.eval()
    log.info("StereoGraft DA3 native loaded: %s (model=%s config=%s dtype=%s "
             "missing=%d aux=%d unexpected=%d)",
             os.path.basename(path), model_name, cfg_file or "builtin",
             weight_dtype, len(missed), len(missing_aux), len(unexpected))
    return NativeDA3Estimator(api, path, cfg_file)


def load_moge(path: str):
    """Load a MoGe-2 checkpoint the same way ComfyUI's LoadMoGeModel node does."""
    import comfy.utils
    from comfy.ldm.moge.model import MoGeModel
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    return MoGeModel(sd)


def is_da3(estimator) -> bool:
    return hasattr(estimator, "model") and hasattr(estimator.model, "diffusion_model")


def load_depth_model(path: str, weight_dtype: str = "default",
                     da3_config: str | None = None):
    """Pick DA3 vs MoGe by file name / layout; fall back gracefully.

    Raw official DA3 checkpoints (``model.backbone.pretrained.*``, e.g.
    depth_anything_3-large-officel.safetensors) are loaded through the official
    ``depth_anything_3`` package (``NativeDA3Estimator``); ComfyUI-converted
    checkpoints (``model.backbone.embeddings.*``) keep using
    ``comfy.sd.load_diffusion_model``.
    """
    name = os.path.basename(path).lower()
    if "moge" in name:
        return load_moge(path)
    layout = _da3_layout(path)
    if layout == "official":
        log.info("StereoGraft Depth Loader: official raw DA3 layout -> native "
                 "depth_anything_3 pipeline (%s)", os.path.basename(path))
        return load_da3_native(path, da3_config, weight_dtype)
    if layout == "comfy":
        return load_da3(path, weight_dtype)
    if "depth_anything_3" in name or "da3" in name:
        try:
            return load_da3(path, weight_dtype)
        except Exception as exc:
            log.warning("StereoGraft Depth Loader: ComfyUI DA3 loader failed (%s); "
                        "trying native depth_anything_3 pipeline", exc)
            return load_da3_native(path, da3_config, weight_dtype)
    # unknown name: try DA3 (comfy layout), then native, then MoGe
    try:
        return load_da3(path, weight_dtype)
    except Exception:
        try:
            return load_da3_native(path, da3_config, weight_dtype)
        except Exception:
            return load_moge(path)


def set_default_estimator(estimator):
    global _ESTIMATOR
    _ESTIMATOR = estimator


def get_default_estimator():
    return _ESTIMATOR


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
def _fit_affine(new_maps, ref_maps):
    """Least-squares ``(a, b)`` with ``a*new + b ~= ref`` over jointly-finite pixels.

    Verbatim from upstream ``core/depth.py::_fit_affine``. Used to align each
    later DA3 window to the frames already committed, in the raw-distance
    domain (before invert), so scale drift between windows cannot flatten the
    clip-wide min/max used by ``disparity_cells``.
    """
    xs, ys = [], []
    for nw, rf in zip(new_maps, ref_maps):
        if nw is None or rf is None:
            continue
        m = np.isfinite(nw) & np.isfinite(rf)
        if not m.any():
            continue
        xs.append(np.asarray(nw, dtype=np.float32)[m].ravel())
        ys.append(np.asarray(rf, dtype=np.float32)[m].ravel())
    if not xs:
        return 1.0, 0.0
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if x.size > 200_000:  # fixed random subset keeps the fit fast/deterministic
        idx = np.random.default_rng(0).choice(x.size, 200_000, replace=False)
        x, y = x[idx], y[idx]
    a, b = np.linalg.lstsq(np.vstack([x, np.ones_like(x)]).T, y, rcond=None)[0]
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
        return 1.0, 0.0
    return float(a), float(b)


def _da3_supports_multiview(diffusion) -> bool:
    """True only when the checkpoint carries camera_token (alt_start >= 0).

    ComfyUI's model_detection sets ``alt_start=-1`` when camera_token is absent
    (DA3-Mono-Large); then the backbone never runs cross-view global attention
    and batching frames is equivalent to per-frame mono inference.
    """
    backbone = getattr(diffusion, "backbone", None)
    return int(getattr(backbone, "alt_start", -1)) >= 0


@torch.no_grad()
def _raw_batch_da3(diffusion, frames01, device, dtype, process_res, method,
                   multiview: bool, ref_view_strategy: str = "saddle_balanced"):
    """One DA3 forward over ``frames01`` (F,H,W,3); return (F,H,W) raw distance.

    When ``multiview`` is True the frames are packed as (1,F,3,H',W') so the
    backbone can share geometry across views (upstream ``model.inference``).
    Otherwise each frame is run independently (mono-large fallback).
    """
    from comfy.ldm.depth_anything_3 import preprocess as da3_preprocess

    nframes, H, W, _ = frames01.shape
    if multiview:
        x = da3_preprocess.preprocess_image(frames01.to(device), process_res=process_res,
                                            method=method).to(dtype=dtype)
        x = x.unsqueeze(0)  # (1,F,3,H',W')
        out = diffusion(x, ref_view_strategy=ref_view_strategy)
        d = out["depth"]  # (1,F,H',W') or (F,H',W')
        if d.ndim == 4:
            d = d[0]
        d_full = F.interpolate(d.float().unsqueeze(1), size=(H, W),
                               mode="bilinear", align_corners=False).squeeze(1).cpu()
        return list(d_full)
    # mono fallback: independent per-frame inference (matches native _run_da3)
    depths = []
    for i in range(nframes):
        single = frames01[i:i + 1].to(device)
        x = da3_preprocess.preprocess_image(single, process_res=process_res,
                                            method=method).to(dtype=dtype)
        out = diffusion(x)
        d = out["depth"]
        d_full = F.interpolate(d.unsqueeze(1).float(), size=(H, W),
                               mode="bilinear", align_corners=False).squeeze(1).cpu()
        depths.append(d_full[0])
    return depths


@torch.no_grad()
def _run_da3(model_patcher, frames01, process_res: int = 504,
             method: str = "upper_bound_resize"):
    """Per-frame mono DA3 depth (native-comfy behaviour), raw distance-like.

    Kept for the Wan path, which converts to inverse depth itself via
    ``sg_core.to_relative_inverse_depth``. LTX uses ``_run_da3_joint`` instead.
    """
    from comfy.ldm.depth_anything_3 import preprocess as da3_preprocess

    B, H, W, _ = frames01.shape
    mm.load_model_gpu(model_patcher)
    diffusion = model_patcher.model.diffusion_model
    device = mm.get_torch_device()
    dtype = diffusion.dtype if diffusion.dtype is not None else torch.float32

    depths = []
    for i in range(B):
        single = frames01[i:i + 1].to(device)
        x = da3_preprocess.preprocess_image(single, process_res=process_res,
                                            method=method).to(dtype=dtype)
        out = diffusion(x)
        d = out["depth"]
        d_full = F.interpolate(d.unsqueeze(1).float(), size=(H, W),
                               mode="bilinear", align_corners=False).squeeze(1).cpu()
        depths.append(d_full)
    return torch.cat(depths, dim=0)


@torch.no_grad()
def _run_da3_joint(model_patcher, frames01, process_res: int = 504,
                   method: str = "upper_bound_resize", window: int = 32,
                   overlap: int = 4):
    """Upstream-faithful DA3: joint sliding-window inference + affine alignment.

    Mirrors ``stereograft/core/depth.py::DepthEstimator.__call__``. Later windows
    are affine-aligned to already-committed frames (in raw-distance domain),
    which removes the scale drift that flattens the clip-wide min/max used by
    ``disparity_cells``. When the checkpoint has camera_token (alt_start >= 0)
    frames are packed as multiple views in one forward so the backbone shares
    geometry; otherwise it degrades to per-frame mono inference but the affine
    alignment still applies.

    frames01: (F,H,W,3) float [0,1] -> (F,H,W) raw relative inverse depth
    (larger=nearer), NOT normalized -- ``disparity_cells`` does that once.
    """
    nframes, H, W, _ = frames01.shape
    mm.load_model_gpu(model_patcher)
    diffusion = model_patcher.model.diffusion_model
    device = mm.get_torch_device()
    dtype = diffusion.dtype if diffusion.dtype is not None else torch.float32
    multiview = _da3_supports_multiview(diffusion)
    log.info("StereoGraft DA3 joint: %d frames, multiview=%s (alt_start=%s), "
             "window=%d overlap=%d", nframes, multiview,
             getattr(getattr(diffusion, "backbone", None), "alt_start", -1),
             window, overlap)

    win = window if window > 0 else nframes
    win = max(2, min(win, nframes))
    ov = max(0, min(overlap, win - 1))
    if nframes <= win:
        raws = _raw_batch_da3(diffusion, frames01, device, dtype, process_res,
                              method, multiview)
        committed = raws
    else:
        step = max(1, win - ov)
        committed = [None] * nframes
        start, first = 0, True
        while start < nframes:
            end = min(start + win, nframes)
            raws = _raw_batch_da3(diffusion, frames01[start:end], device, dtype,
                                  process_res, method, multiview)
            if first:
                a, b = 1.0, 0.0
                first = False
            else:
                ref = [committed[start + k].numpy()
                       for k in range(ov) if committed[start + k] is not None]
                a, b = _fit_affine([r.numpy() for r in raws[:len(ref)]], ref)
            for i, r in enumerate(raws):
                if committed[start + i] is None:  # earlier window keeps overlap frames
                    committed[start + i] = (a * r + b) if (a != 1.0 or b != 0.0) else r
            if end >= nframes:
                break
            start += step
    # raw distance -> relative inverse depth (1/d), no normalization (upstream)
    inv = torch.stack([
        torch.where(torch.isfinite(r) & (r > 1e-6), 1.0 / r.clamp_min(1e-6),
                    torch.zeros_like(r))
        for r in committed
    ])
    return inv


# --------------------------------------------------------------------------- #
# native official DA3 pipeline (depth_anything_3.api.DepthAnything3)
# --------------------------------------------------------------------------- #
def _native_resize_to(gray, w: int, h: int):
    """Bilinear resize of (h',w') -> (h,w) (upstream DepthEstimator._resize_to)."""
    if gray.shape == (h, w):
        return gray
    t = torch.from_numpy(np.ascontiguousarray(gray, dtype=np.float32))[None, None]
    out = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    return out.numpy()


def _to_inverse_depth_np(d):
    """DA3 predicts distance; invert it (non-finite or ~0 become 0 = farthest)."""
    inv = np.zeros_like(d)
    valid = np.isfinite(d) & (d > 1e-6)
    inv[valid] = 1.0 / d[valid]
    return inv


def _native_to_cpu(est):
    if est._device.type != "cpu":
        est.api.to("cpu")
        est._device = torch.device("cpu")
        est.api.device = torch.device("cpu")
        mm.soft_empty_cache()


def _native_move_to(est, device):
    device = device if isinstance(device, torch.device) else torch.device(device)
    if est._device == device:
        est.api.device = device
        return
    api = est.api
    try:
        api.to(device)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        log.warning("StereoGraft DA3 native: OOM moving model to %s; freeing "
                    "ComfyUI memory and retrying", device)
        try:
            api.to("cpu")
        except Exception:
            pass
        est._device = torch.device("cpu")
        try:
            nbytes = sum(p.numel() * p.element_size() for p in api.parameters())
            nbytes += sum(b.numel() * b.element_size() for b in api.buffers())
            mm.free_memory(int(nbytes * 1.5) + 512 * 1024 * 1024, device)
        except Exception as fexc:
            log.warning("StereoGraft DA3 native: free_memory failed: %s", fexc)
        mm.soft_empty_cache()
        api.to(device)
    est._device = device
    api.device = device


@torch.no_grad()
def _native_raw_batch(est, pils, process_res: int = 504,
                      method: str = "upper_bound_resize"):
    """One official DepthAnything3.inference call -> list of (H,W) raw distance.

    Mirrors upstream ``DepthEstimator._raw_batch``: all frames are passed as a
    multi-view batch in one call (official preprocessing + joint backbone),
    then each depth map is bilinearly resized back to the PIL frame size.
    """
    pred = est.api.inference(list(pils), process_res=int(process_res),
                             process_res_method=method)
    depth = pred.depth
    if isinstance(depth, torch.Tensor):
        depth = depth.detach().to(torch.float32).cpu().numpy()
    depth = np.asarray(depth, dtype=np.float32)
    return [_native_resize_to(depth[i], pil.size[0], pil.size[1])
            for i, pil in enumerate(pils)]


@torch.no_grad()
def _run_da3_native(est, frames01, process_res: int = 504,
                    method: str = "upper_bound_resize", window: int = 32,
                    overlap: int = 4, as_inverse: bool = True):
    """Upstream-faithful DA3 depth through the official ``DepthAnything3`` API.

    Mirrors ``stereograft/core/depth.py::DepthEstimator.__call__``: sliding
    windows of ``window`` frames (overlap ``overlap``), each window jointly
    inferred by the official model, later windows affine-aligned (scale+shift)
    to committed frames in raw-distance domain, then converted to inverse depth
    (or returned as raw distance for the Wan path, which inverts + normalizes
    itself). frames01 (F,H,W,3) float [0,1] -> (F,H,W) float32 tensor.
    """
    from PIL import Image

    nframes = int(frames01.shape[0])
    frames_u8 = (torch.as_tensor(frames01, dtype=torch.float32).clamp(0.0, 1.0)
                 * 255.0).round().to(torch.uint8).cpu().numpy()
    pils = [Image.fromarray(frames_u8[i]).convert("RGB") for i in range(nframes)]
    win = window if window > 0 else nframes
    win = max(2, min(win, nframes))
    ov = max(0, min(overlap, win - 1))
    alt_start = getattr(getattr(getattr(est.api, "model", None), "backbone", None),
                        "alt_start", -1)
    log.info("StereoGraft DA3 native (official DepthAnything3.inference): %d frames, "
             "multiview=%s (alt_start=%s), window=%d overlap=%d process_res=%d",
             nframes, int(alt_start) >= 0, alt_start, win, ov, process_res)
    device = mm.get_torch_device() if torch.cuda.is_available() else torch.device("cpu")
    _native_move_to(est, device)
    try:
        if nframes <= win:
            raws = _native_raw_batch(est, pils, process_res, method)
            committed = raws
        else:
            step = max(1, win - ov)
            committed = [None] * nframes
            start, first = 0, True
            while start < nframes:
                end = min(start + win, nframes)
                raws = _native_raw_batch(est, pils[start:end], process_res, method)
                if first:
                    a, b = 1.0, 0.0
                    first = False
                else:
                    ref = [committed[start + k] for k in range(ov)
                           if committed[start + k] is not None]
                    a, b = _fit_affine(raws[:len(ref)], ref)
                for i, r in enumerate(raws):
                    if committed[start + i] is None:
                        committed[start + i] = (a * r + b) if (a != 1.0 or b != 0.0) else r
                if end >= nframes:
                    break
                start += step
    finally:
        _native_to_cpu(est)
    if as_inverse:
        committed = [_to_inverse_depth_np(c) for c in committed]
    return torch.from_numpy(np.stack([np.asarray(c, dtype=np.float32) for c in committed]))


@torch.no_grad()
def _run_moge(est, img, resolution_level: int = 9, batch_size: int = 4):
    """MoGe-2 path: (F,H,W,3) [0,1] -> (F,H,W) distance-like depth."""
    bchw = img.movedim(-1, 1).contiguous()  # (F,3,H,W)
    depths = []
    for i in range(0, bchw.shape[0], batch_size):
        chunk = bchw[i:i + batch_size]
        r = est.infer(chunk, resolution_level=resolution_level, fov_x=None,
                      force_projection=True, apply_mask=False,
                      apply_metric_scale=True, refine_steps=0)
        d = r.get("depth", None)
        if d is None:
            raise RuntimeError("MoGe inference returned no 'depth'")
        depths.append(d.float().cpu())
    return torch.cat(depths, 0)


@torch.no_grad()
def estimate_distance_depth(frames01, estimator=None, resolution_level=9,
                            batch_size=4, process_res: int = 504,
                            window: int = 32, overlap: int = 4,
                            method: str = "upper_bound_resize"):
    """(F,H,W,3) float [0,1] -> (F,H,W) distance-like depth (larger=farther).

    The caller (sg_sampler) converts to relative inverse depth (larger=nearer)
    via sg_core.to_relative_inverse_depth, matching the paper's convention.
    Native DA3 (official package) returns its affine-aligned raw distance
    directly so the caller's inversion/normalization matches the other paths.
    """
    est = estimator if estimator is not None else _ESTIMATOR
    if est is None:
        raise RuntimeError(
            "No depth estimator: connect a StereoGraft depth model")

    img = torch.as_tensor(frames01, dtype=torch.float32).clamp(0.0, 1.0)

    if is_da3_native(est):
        return _run_da3_native(est, img, process_res=process_res, method=method,
                               window=window, overlap=overlap, as_inverse=False)

    if is_da3(est):
        return _run_da3(est, img, process_res=process_res)

    if hasattr(est, "infer"):
        return _run_moge(est, img, resolution_level=resolution_level,
                         batch_size=batch_size)

    if callable(est):
        d = est(img)
        return d.float().cpu() if isinstance(d, torch.Tensor) else torch.as_tensor(d)

    raise RuntimeError(f"Unsupported depth estimator: {type(est)}")


@torch.no_grad()
def estimate_inverse_depth(frames01, estimator=None, process_res: int = 504,
                           window: int = 32, overlap: int = 4,
                           method: str = "upper_bound_resize"):
    """(F,H,W,3) float [0,1] -> (F,H,W) raw relative inverse depth (larger=nearer).

    LTX path: upstream-faithful joint sliding-window DA3 + affine alignment.
    Raw (unnormalized) inverse depth is returned on purpose; normalization is
    done exactly once inside ``sg_core.disparity_cells`` (as upstream does).
    Supports both the ComfyUI-loaded DA3 ModelPatcher and the native official
    ``depth_anything_3`` pipeline; MoGe/callable estimators fall back to
    distance-depth + inverse.
    """
    est = estimator if estimator is not None else _ESTIMATOR
    if est is None:
        raise RuntimeError("No depth estimator: connect a StereoGraft depth model")
    img = torch.as_tensor(frames01, dtype=torch.float32).clamp(0.0, 1.0)
    if is_da3_native(est):
        return _run_da3_native(est, img, process_res=process_res, method=method,
                               window=window, overlap=overlap, as_inverse=True)
    if is_da3(est):
        return _run_da3_joint(est, img, process_res=process_res,
                              window=window, overlap=overlap)
    # MoGe / callable: distance-like -> inverse (no joint window support)
    dist = estimate_distance_depth(img, estimator=est)
    return torch.where(torch.isfinite(dist) & (dist > 1e-6),
                       1.0 / dist.clamp_min(1e-6), torch.zeros_like(dist))
