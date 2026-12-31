# AnimeSeg

<p>
    <a href="https://pepy.tech/project/anime_seg"><img alt="GitHub release" src="https://static.pepy.tech/badge/anime_seg"></a>
    <a href="https://github.com/suzukimain/AnimeSeg/releases"><img alt="GitHub release" src="https://img.shields.io/github/release/suzukimain/AnimeSeg.svg"></a>
    <img src="https://visitor-badge.laobi.icu/badge?page_id=suzukimain.AnimeSeg" alt="Visitor Badge">
</p>


Anime Character Segmentation using Mask2Former and DINOv2 + U-Net++ with LoRA fine-tuning.
Also integrates Background Removal via [anime-segmentation](https://github.com/SkyTNT/anime-segmentation).

## sample image

<p align="center">
    <img src="https://raw.githubusercontent.com/suzukimain/AnimeSeg/refs/heads/main/images/sample2.png" alt="sample image" width="100%">
</p>

> [!NOTE]
> **AnimeSeg-Next (Research Preview)**: 37-part segmentation & depth estimation is now available in `0.5.0a2` (non-commercial research only). See [docs/Research.md](https://github.com/suzukimain/AnimeSeg/blob/preview/docs/Research.md).
>
> [![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/suzukimain/AnimeSeg-Next-Demo)

> [!IMPORTANT]
> **Upcoming `0.5.0` Breaking Changes**: The API will be refactored around `from_pretrained()` (aligned with `transformers` / `diffusers`). Pin `anime_seg<0.5` if you rely on the current `0.4.x` API.

## Installation

```bash
pip install anime_seg
```

## Usage

```python
from anime_seg import AnimeSegPipeline
pipe = AnimeSegPipeline.from_mask2former().to("cuda")
mask = pipe("path/to/image.jpg")
mask.save("output.png")

# Background Removal (powered by anime-segmentation)
bg_pipe = AnimeSegPipeline.from_bg_remover().to("cuda")
no_bg_img = bg_pipe("path/to/image.jpg")
no_bg_img.save("no_bg_output.png")
```

`AnimeSegPipeline()` default constructor is deprecated. Use `from_mask2former()`, `from_dinoV2()`, or `from_bg_remover()`.

## Optional: output size

```python
# Same as input size (default)
mask_same = pipe("path/to/image.jpg")

# Fixed output size
mask_fixed = pipe("path/to/image.jpg", width=1024, height=1024)

# Width/height can be specified independently
mask_w = pipe("path/to/image.jpg", width=1024)
mask_h = pipe("path/to/image.jpg", height=1024)
```

## Advanced Usage

```python
# Load specific file from HF repo
pipe = AnimeSegPipeline.from_mask2former(
    repo_id="suzukimain/AnimeSeg",
    filename="models/anime_seg_mask2former_v3.safetensors"
).to(device="cuda")

# DINOv2 backend
pipe_dino = AnimeSegPipeline.from_dinoV2(
    filename="models/anime_seg_dinov2_v2.safetensors"
).to("cuda")

# Use PIL Image
from PIL import Image
img = Image.open("image.jpg")
mask = pipe(img)

# Background Removal (powered by anime-segmentation)
bg_pipe = AnimeSegPipeline.from_bg_remover().to("cuda")
no_bg_img = bg_pipe("path/to/image.jpg")
no_bg_img.save("no_bg_output.png")
```

## Models

Weights are hosted at [suzukimain/AnimeSeg](https://huggingface.co/suzukimain/AnimeSeg).

| Model | Task | Base Model | Classes | Weights | License Stated by Upstream |
|---|---|---|---:|---|---|
| **Mask2Former v4** *(default)* | Character Segmentation | [Mask2Former Swin-L](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic) | 12 | [v4.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/anime_seg_mask2former_v4.safetensors) | See note¹ |
| **Mask2Former v3** | Character Segmentation | [Mask2Former Swin-B](https://huggingface.co/facebook/mask2former-swin-base-ade-semantic) | 12 | [v3.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/anime_seg_mask2former_v3.safetensors) | See note¹ |
| **DINOv2 v2** *(legacy)* | Character Segmentation | [DINOv2-Large](https://huggingface.co/facebook/dinov2-large) | 13 | [v2.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/anime_seg_dinov2_v2.safetensors) | [Apache-2.0](https://github.com/facebookresearch/dinov2#license) |
| **BgRemover** | Background Removal | [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg) *(unmodified copy)* | — | [BgRemover.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/remove_bg/BgRemover.safetensors) | [Apache-2.0](https://huggingface.co/skytnt/anime-seg) |

AnimeSeg does not declare a license for these files as a whole. The last column shows what each upstream project states; see [THIRD_PARTY_NOTICES.md](https://github.com/suzukimain/AnimeSeg/blob/main/THIRD_PARTY_NOTICES.md) for details.

- ¹ Upstream [README](https://github.com/facebookresearch/Mask2Former#license): mostly MIT. [MODEL_ZOO.md](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#license): CC BY-NC 4.0 for downloadable models.

Models should follow the naming convention:
```
models/anime_seg_{architecture}_v{version}.safetensors
```

Example:
- `models/anime_seg_dinov2_v2.safetensors`
- `models/anime_seg_mask2former_v3.safetensors`

Resolution order:
1. `config.json`
2. fallback scan by `models/anime_seg_{architecture}_v{max_version}.{ext}`

## Segmentation Classes and Mask Colors

Default `from_mask2former()` returns **12 classes**:

| ID | Class Key | RGB | Color |
|---:|---|---|---|
| 0 | background | (0, 0, 0) | Black |
| 1 | skin | (255, 220, 180) | Pale Orange |
| 2 | face | (100, 150, 255) | Blue |
| 3 | hair_main | (255, 0, 0) | Red |
| 4 | left_eye | (0, 255, 255) | Cyan |
| 5 | right_eye | (255, 255, 0) | Yellow |
| 6 | left_eyebrow | (150, 255, 0) | Yellow Green |
| 7 | right_eyebrow | (0, 255, 100) | Emerald Green |
| 8 | nose | (255, 140, 0) | Dark Orange |
| 9 | mouth | (255, 0, 150) | Magenta Pink |
| 10 | clothes | (180, 0, 255) | Purple |
| 11 | accessory | (128, 128, 0) | Olive |

`from_dinoV2()` returns **13 classes** (includes `unknown` as ID 12).

## DINOv2 Compatibility Note

Earlier versions primarily used DINOv2. Current recommendation is `from_mask2former()`, while `from_dinoV2()` remains for compatibility.

## License

- **Source code**: [Apache License 2.0](https://github.com/suzukimain/AnimeSeg/blob/main/LICENSE). Third-party and derived code is listed in [THIRD_PARTY_NOTICES.md](https://github.com/suzukimain/AnimeSeg/blob/main/THIRD_PARTY_NOTICES.md).
- **Model weights**: not covered by the source code license. The base model of each file and the license stated by its upstream are listed under [Models](#models) above and in [THIRD_PARTY_NOTICES.md](https://github.com/suzukimain/AnimeSeg/blob/main/THIRD_PARTY_NOTICES.md).
- **Demo images**: AI-generated, and not covered by the source code license.

## Citation

```bibtex
@misc{suzukimain-2026-animeseg,
  author = {suzukimain},
  title = {AnimeSeg: Anime Illustration Segmentation},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/suzukimain/AnimeSeg}}
}
```
