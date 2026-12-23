# ComfyUI-StereoGraft (Wan 2.1 T2V-1.3B / LTX-2.3 / LTX-2.5)

[StereoGraft](https://github.com/IsraelBenDavid/StereoGraft) Training-free **text-to-stereo** and **video-to-stereo** video via stereo branching,
ported from [StereoGraft](https://arxiv.org/abs/2612.29130) (Ben David et al., 2026, MIT) to ComfyUI's native inference stack. 

## Tips
* T2S时需要接入TE，V2S时不需要（用插件下的ebm）， T2S don't need TE, V2S don't need (use the ebm in the plugin) 
* 使用ltx 的distill模型时，注意将max_disparity调大到64（步数太少，归一化容易失败）， when using the ltx distill model, make sure to set max_disparity to 64 (too few steps may lead to normalization failure)  
* 推荐使用官方的步数50-100，快速测试用distill ， recommended steps are 50-100，for quick testing use distill  
* 已知缺陷，V2S时，D3因为是默认多视角同场景，会在场景切换（尤其是景深快速变化）的视频里，出现归一化失败，导致深度图劣化， known issue, D3 is multi-view, which may lead to normalization failure in the video with rapid depth changes, leading to degraded depth maps  

## 1.Installation  
  In the ./ComfyUI/custom_nodes directory, run the following:   
```
git clone https://github.com/smthemex/ComfyUI-StereoGraft
```
## 2. Models

* 2.1 [Comfy-Org get ltx2.5, ltx2.3, wan2.1](https://huggingface.co/Comfy-Org)  
* 2.2 [depth_anything_3_large_official](https://huggingface.co/depth-anything/DA3-LARGE) or [depth_anything_3_comfy](https://huggingface.co/smthem/DA3-LARGE)
```
ComfyUI/models/
├── diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors      # or dev or ltx2.3 or wan2.1 1.3B
├── geometry_estimation/depth_anything_3_large_comfy.safetensors  # or d3 official ,  d3 comfy mono is not supported(miss camera)
├── vae/ltx-2.5-video-vae-conv-bf16.safetensors # or ltx2.3 or wan2.1 
├── text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors # or ltx2.3 or wan2.1 1.3B
```

## 3 .Example
![](https://github.com/smthemex/ComfyUI-StereoGraft/blob/main/example_workflows/example.png)

## 4. Citation

```
@article{bendavid2026stereograft,
  title   = {StereoGraft: Training-Free Text-To-Stereo Video Generation Via Stereo Branching},
  author  = {Ben David, Israel and Issachar, Noam and Levy, Matan and Lischinski, Dani},
  journal = {arXiv preprint arXiv:2612.29130},
  year    = {2026}
}
```
