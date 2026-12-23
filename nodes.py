"""
ComfyUI nodes for StereoGraft (Wan 2.1 T2V-1.3B / LTX-2.3-2.5 branches).

Wiring (see README for details):
  UNETLoader -> MODEL                 VAELoader -> VAE
  StereoGraft Depth Loader -> DEPTH (optional; used by Depth node / T2S depth)
  CLIPLoader(type=wan|ltxv) + CLIPTextEncode -> CONDITIONING (positive / negative)

  StereoGraft Encode (V2S / T2S):
    required: vae, width, height, num_frames
    optional: frames (IMAGE batch)
      * frames connected   -> V2S bundle + encoded latent
      * frames unconnected -> T2S plan (no image needed; sampler starts from noise)
    The bundle also carries the VAE, so the sampler and the Decode node do NOT
    take a VAE input.

  StereoGraft Depth (maps):   encoded (+ optional depth_model) -> depth_maps
    (V2S only; on a T2S plan it passes through maps=None -- T2S estimates depth
    per warp on generated frames inside the sampler).

  StereoGraft Sampler: model, encoded, optional depth_maps / depth_model /
    positive / negative (+ LTX audio_vae, fps, dev guidance knobs) -> LATENT
    left_latent, right_latent. No width/height/num_frames/vae/image inputs.

  StereoGraft Decode: encoded, left_latent, right_latent -> IMAGE
    left, right, sbs, anaglyph. Uses the VAE/backend stored in `encoded`
    (V2S left view = exact conformed input clip; T2S decodes both latents).

  Seed / steps / model / guidance changes re-run only the sampler (+ decode);
  Encode and Depth stay cached.
"""
from __future__ import annotations

import logging

import torch

from . import sg_sampler, sg_depth, sg_views, sg_ltx, sg_prep

log = logging.getLogger("ComfyUI-StereoGraft")


def _ensure_depth_estimator(depth_model=None):
    """Set/auto-pick the default depth estimator (shared by depth & sampler nodes)."""
    if depth_model is not None:
        sg_depth.set_default_estimator(depth_model)
    if sg_depth.get_default_estimator() is None:
        # auto-pick: prefer DA3, then MoGe, in geometry_estimation/
        import folder_paths
        all_names = folder_paths.get_filename_list("geometry_estimation")
        da3 = [n for n in all_names if "depth_anything_3" in n.lower() or "da3" in n.lower()]
        moge = [n for n in all_names if "moge" in n.lower()]
        cand = da3 + [n for n in moge if n not in da3]
        if not cand:
            raise RuntimeError(
                "StereoGraft needs a DA3 or MoGe depth model in models/geometry_estimation/")
        pref = [n for n in cand if n.endswith(".safetensors")] or cand
        path = folder_paths.get_full_path_or_raise("geometry_estimation", pref[0])
        sg_depth.set_default_estimator(sg_depth.load_depth_model(path))


class StereoGraftDepthLoader:
    """Load a depth model from models/geometry_estimation/.

    DA3 (Depth Anything 3, the paper's depth model) is listed first; MoGe-2 is
    the fallback. Two DA3 checkpoint layouts are supported automatically:
      * ComfyUI-converted layout -> comfy.sd.load_diffusion_model (native stack)
      * raw official layout (e.g. depth_anything_3-large-officel.safetensors)
        -> official depth_anything_3 package pipeline (config.json ships in
        the plugin directory; a sibling config.json next to the weight also
        works, otherwise the built-in da3-large preset is used)
    """

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        names = folder_paths.get_filename_list("geometry_estimation")
        da3 = [n for n in names if "depth_anything_3" in n.lower() or "da3" in n.lower()]
        moge = [n for n in names if "moge" in n.lower()]
        cand = da3 + [n for n in moge if n not in da3]
        return {"required": {"model_name": (cand or names,)}}

    RETURN_TYPES = ("STEREOGRAFT_DEPTH",)
    RETURN_NAMES = ("depth_model",)
    FUNCTION = "load"
    CATEGORY = "StereoGraft"

    def load(self, model_name):
        import folder_paths
        path = folder_paths.get_full_path_or_raise("geometry_estimation", model_name)
        model = sg_depth.load_depth_model(path)
        return (model,)


class StereoGraftEncode:
    """Prep before the sampler: V2S encode or T2S plan (cached).

    * ``frames`` connected   -> V2S: conform frames + VAE encode -> bundle with
      latent (backend inferred from the VAE alone, so swapping only the
      diffusion MODEL does not invalidate this node).
    * ``frames`` unconnected -> T2S: plan only (snapped width/height/num_frames
      + grid + VAE); no image and no VAE encode needed, the sampler starts from
      noise.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "width": ("INT", {"default": 480, "min": 16, "max": 2048, "step": 16}),
            "height": ("INT", {"default": 320, "min": 16, "max": 2048, "step": 16}),
            "num_frames": ("INT", {"default": 21, "min": 1, "max": 1000, "step": 4}),
        }, "optional": {
            # Connect video frames for V2S; leave unconnected for T2S.
            "frames": ("IMAGE",),
        }}

    RETURN_TYPES = ("STEREOGRAFT_ENCODED",)
    RETURN_NAMES = ("encoded",)
    FUNCTION = "encode"
    CATEGORY = "StereoGraft"

    def encode(self, vae, width, height, num_frames, frames=None):
        return (sg_prep.encode_plan(frames, vae, int(width), int(height),
                                    int(num_frames)),)


class StereoGraftDepthMaps:
    """Cached inverse-depth maps for V2S (T2S: pass-through placeholder).

    Takes the encoded bundle (so it knows backend & conformed frames). Output
    is cached; ``max_disparity`` stays on the sampler and is applied cheaply by
    ``disparity_cells``, so tweaking disparity does not re-run DA3.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"encoded": ("STEREOGRAFT_ENCODED",)},
                "optional": {"depth_model": ("STEREOGRAFT_DEPTH",)}}

    RETURN_TYPES = ("STEREOGRAFT_DEPTHMAPS",)
    RETURN_NAMES = ("depth_maps",)
    FUNCTION = "compute"
    CATEGORY = "StereoGraft"

    def compute(self, encoded, depth_model=None):
        if encoded.get("mode") == "v2s":
            _ensure_depth_estimator(depth_model)
        elif depth_model is not None:
            sg_depth.set_default_estimator(depth_model)
        return (sg_prep.depth_maps_v2s(encoded),)


class StereoGraftSampler:
    """StereoGraft sampler (Wan 2.1 / LTX-2.3-2.5): encoded in, latents out."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "encoded": ("STEREOGRAFT_ENCODED",),
            "steps": ("INT", {"default": 20, "min": 4, "max": 200}),
            "cfg": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 30.0, "step": 0.1}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "max_disparity": ("FLOAT", {"default": 32.0, "min": 0.0, "max": 512.0, "step": 1.0}),
            "padding": ("INT", {"default": 1, "min": 0, "max": 16, "step": 1}),
            "shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 20.0, "step": 0.1}),
        }, "optional": {
            "depth_model": ("STEREOGRAFT_DEPTH",),
            "depth_maps": ("STEREOGRAFT_DEPTHMAPS",),
            "invert_iters": ("INT", {"default": 2, "min": 1, "max": 16, "step": 1}),
            # CONDITIONING from CLIPLoader(type=wan|ltxv) + CLIPTextEncode.
            # Wan V2S unconnected -> preset T5 embeddings (empty prompt + Wan
            # default negative); T2S requires positive (negative may be omitted).
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            # LTX-2.3 / LTX-2.5 (LTXAV) only:
            # Optional audio VAE: leave unconnected for video-only T2S (audio
            # stream disabled, placeholder shape). V2S always runs audio off.
            "audio_vae": ("VAE",),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0}),
            # LTX dev-checkpoint guidance preset (upstream LTX_2_3_PARAMS):
            # video CFG = `cfg`, audio CFG 7, STG 1 @ block 28, modality 3, rescale 0.7.
            "audio_cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.1}),
            "stg_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            "stg_blocks": ("STRING", {"default": "28"}),
            "modality_scale": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 100.0, "step": 0.1}),
            "rescale": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("left_latent", "right_latent")
    FUNCTION = "sample"
    CATEGORY = "StereoGraft"

    def sample(self, model, encoded, steps, cfg, seed, max_disparity, padding, shift,
               depth_model=None, depth_maps=None, invert_iters=2,
               positive=None, negative=None,
               audio_vae=None, fps=24.0,
               audio_cfg=7.0, stg_scale=1.0, stg_blocks="28",
               modality_scale=3.0, rescale=0.7):
        if not isinstance(encoded, dict) or "mode" not in encoded:
            raise RuntimeError(
                "StereoGraft Sampler needs `encoded` from StereoGraft Encode "
                "(frames connected for V2S, unconnected for T2S).")
        mode = encoded["mode"]          # "v2s" | "t2s"
        backend = encoded["backend"]    # "ltx" | "wan"
        is_v2s = (mode == "v2s")
        if depth_maps is not None and depth_maps.get("maps") is None:
            depth_maps = None  # T2S placeholder from the Depth node
        if depth_maps is None:
            # T2S: depth is estimated per warp on generated frames; V2S without
            # precomputed maps: estimate inline on the input clip.
            _ensure_depth_estimator(depth_model)
        elif depth_model is not None:
            sg_depth.set_default_estimator(depth_model)
        log.info("StereoGraft Sampler: mode=%s backend=%s %sx%s x%s frames grid=%s "
                 "precomputed_depth=%s", mode.upper(), backend,
                 encoded["width"], encoded["height"], encoded["num_frames"],
                 tuple(encoded["grid"]), depth_maps is not None)

        if sg_ltx.is_ltx_model(model):
            # ---- LTX-2.3 / LTX-2.5 (native LTXAV) ---------------------------
            # Variant is inferred purely from the step count: <=8 steps runs
            # the distilled checkpoint (fixed 8-step sigma table); >8 steps
            # runs dev guidance. Warp schedule is derived from the step count.
            if backend != "ltx":
                raise RuntimeError(
                    "StereoGraft: connected `encoded` is for the %r backend but the "
                    "MODEL is LTX. Use a StereoGraft Encode node fed by the LTX VAE."
                    % backend)
            ltx_distilled = sg_ltx.resolve_ltx_mode(int(steps))
            hint, hint_name = sg_ltx.model_kind_hint(model)
            inferred = "distilled" if ltx_distilled else "dev"
            if hint and hint != inferred:
                log.warning("StereoGraft LTX: steps=%s implies %s mode but model "
                            "looks like %s (%s); proceeding with the step-count "
                            "rule (<=8 distilled, >8 dev)",
                            steps, inferred, hint, hint_name)
            if positive is None:
                if not is_v2s:
                    raise RuntimeError(
                        "StereoGraft LTX text-to-stereo needs a `positive` "
                        "CONDITIONING (CLIPLoader type=ltxv with a gemma TE + "
                        "CLIPTextEncode). LTX video-to-stereo may omit it (uses "
                        "the preset empty-prompt embedding in "
                        "embeddings/ltx_gemma4_empty.pt; no TE loaded).")
                pos_src = "preset(empty prompt)"
                positive = sg_ltx.load_preset_conditioning()
            else:
                pos_src = "connected"
            guide = None
            neg_src = "connected" if negative is not None else "-"
            if not ltx_distilled and not is_v2s:
                if negative is None:
                    negative = sg_ltx.load_preset_negative_conditioning()
                    neg_src = "preset(LTX default negative)"
                guide = sg_ltx.LTXGuide(
                    video_cfg=float(cfg), audio_cfg=float(audio_cfg),
                    stg_scale=float(stg_scale),
                    stg_blocks=sg_ltx.parse_blocks(stg_blocks),
                    modality_scale=float(modality_scale), rescale=float(rescale))
            log.info("StereoGraft LTX backend (%s): steps=%s mode=%s (steps<=8 is "
                     "distilled, >8 is dev; schedule auto) audio_vae=%s positive=%s "
                     "negative=%s guide=%s",
                     mode, steps, inferred, audio_vae is not None, pos_src, neg_src,
                     None if guide is None else
                     (guide.video_cfg, guide.audio_cfg, guide.stg_scale,
                      [int(b) for b in guide.stg_blocks], guide.modality_scale,
                      guide.rescale))
            if is_v2s:
                left_lat, right_lat, info = sg_ltx.video_to_stereo(
                    model, positive, encoded=encoded,
                    fps=float(fps), steps=int(steps), seed=int(seed),
                    max_disparity=float(max_disparity),
                    padding=int(padding), invert_iters=int(invert_iters),
                    distilled=ltx_distilled, depth_maps=depth_maps)
            else:
                left_lat, right_lat, info = sg_ltx.text_to_stereo(
                    model, audio_vae, positive, encoded=encoded,
                    fps=float(fps), steps=int(steps), seed=int(seed),
                    max_disparity=float(max_disparity),
                    padding=int(padding), cfg=float(cfg), distilled=ltx_distilled,
                    conditioning_neg=negative, guide=guide)
        else:
            # ---- Wan 2.1 T2V-1.3B --------------------------------------------
            if backend != "wan":
                raise RuntimeError(
                    "StereoGraft: connected `encoded` is for the %r backend but the "
                    "MODEL is Wan. Use a StereoGraft Encode node fed by the Wan VAE."
                    % backend)
            if positive is None and not is_v2s:
                raise RuntimeError(
                    "StereoGraft text-to-stereo needs a `positive` CONDITIONING "
                    "(CLIPLoader type=wan + CLIPTextEncode). Only video-to-stereo may "
                    "omit it (uses the preset empty-prompt T5 embedding in "
                    "embeddings/wan21_v2s_empty.pt).")
            cond_src = {
                "positive": "connected" if positive is not None else None,
                "negative": "connected" if negative is not None else None,
            }
            if positive is None or negative is None:
                preset_pos, preset_neg = sg_sampler.load_preset_embeddings()
                if positive is None:
                    positive = preset_pos
                    cond_src["positive"] = "preset(empty prompt)"
                if negative is None:
                    negative = preset_neg
                    cond_src["negative"] = "preset(Wan default negative)"
            log.info("StereoGraft conds (%s): positive=%s, negative=%s",
                     mode, cond_src["positive"], cond_src["negative"])

            if is_v2s:
                left_lat, right_lat, info = sg_sampler.video_to_stereo(
                    model, positive, negative, encoded=encoded,
                    steps=int(steps), shift=float(shift), guidance=float(cfg),
                    seed=int(seed), max_disparity=float(max_disparity),
                    padding=int(padding), invert_iters=int(invert_iters),
                    depth_maps=depth_maps)
            else:
                left_lat, right_lat, info = sg_sampler.text_to_stereo(
                    model, positive, negative, encoded=encoded,
                    steps=int(steps), shift=float(shift), guidance=float(cfg),
                    seed=int(seed), max_disparity=float(max_disparity),
                    padding=int(padding))
        log.info("StereoGraft done (%s): %s", info.get("task"), info.get("warps"))
        return ({"samples": left_lat.contiguous()},
                {"samples": right_lat.contiguous()})


class StereoGraftDecode:
    """Decode sampler latents -> IMAGE left, right, sbs, anaglyph.

    Uses the VAE/backend stored in ``encoded`` (from StereoGraft Encode), so no
    separate VAE input is needed here or on the sampler. V2S left view is the
    exact conformed input clip; T2S decodes both latents.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "encoded": ("STEREOGRAFT_ENCODED",),
            "left_latent": ("LATENT",),
            "right_latent": ("LATENT",),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("left", "right", "sbs", "anaglyph")
    FUNCTION = "decode"
    CATEGORY = "StereoGraft"

    def decode(self, encoded, left_latent, right_latent):
        left, right = sg_prep.decode_stereo(encoded, left_latent, right_latent)
        l_t = torch.as_tensor(left, dtype=torch.float32).cpu()
        r_t = torch.as_tensor(right, dtype=torch.float32).cpu()
        sbs = sg_views.side_by_side(l_t, r_t).contiguous()
        ana = sg_views.anaglyph(l_t, r_t).contiguous()
        return (l_t, r_t, sbs, ana)


NODE_CLASS_MAPPINGS = {
    "StereoGraftDepthLoader": StereoGraftDepthLoader,
    "StereoGraftEncode": StereoGraftEncode,
    "StereoGraftDepthMaps": StereoGraftDepthMaps,
    "StereoGraftSampler": StereoGraftSampler,
    "StereoGraftDecode": StereoGraftDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StereoGraftDepthLoader": "StereoGraft Depth Loader (DA3 / MoGe)",
    "StereoGraftEncode": "StereoGraft Encode (V2S / T2S)",
    "StereoGraftDepthMaps": "StereoGraft Depth (maps)",
    "StereoGraftSampler": "StereoGraft Sampler (Wan2.1 / LTX)",
    "StereoGraftDecode": "StereoGraft Decode (stereo views)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
