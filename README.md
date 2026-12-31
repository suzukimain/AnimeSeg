# AnimeSeg

<p>
    <a href="https://pepy.tech/project/anime_seg"><img alt="Downloads" src="https://static.pepy.tech/badge/anime_seg"></a>
    <a href="https://github.com/suzukimain/AnimeSeg/releases"><img alt="GitHub release" src="https://img.shields.io/github/release/suzukimain/AnimeSeg.svg"></a>
    <img src="https://visitor-badge.laobi.icu/badge?page_id=suzukimain.AnimeSeg" alt="Visitor Badge">
</p>

AnimeSeg is a Python library and a set of pretrained models for the semantic segmentation of anime illustrations. It splits a character into parts such as hair, face, eyes, and clothes.

<p align="center">
    <img src="https://raw.githubusercontent.com/suzukimain/AnimeSeg/refs/heads/main/images/sample2.png" alt="sample image" width="100%">
</p>

> [!NOTE]
> **AnimeSeg-Next (Research Preview)**: 37-part segmentation & depth estimation is now available in `0.5.0a3` (non-commercial research only). See [docs/Research.md](https://github.com/suzukimain/AnimeSeg/blob/preview/docs/Research.md).
>
> [![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/suzukimain/AnimeSeg-Next-Demo)

> [!IMPORTANT]
> **API changes in `0.5.0`**
> - The API is now built around `from_pretrained()`, as in `transformers` and `diffusers`.
> - The entry points of `0.4.x` are deprecated. They keep working for now with a `FutureWarning`, and will be removed in a later release.
> - Only the `AnimeSegPipeline()` constructor is removed in `0.5.0`.
>
> See [Migrating from 0.4.x](#migrating-from-04x).

## Installation

```bash
pip install anime_seg==0.5.0a3
```

- `0.5.0a3` is a pre-release, so specify the version.
- `pip install anime_seg` still installs the stable `0.4.x`, which does not have `from_pretrained()`.

## Quickstart

```python
from anime_seg import AnimeSegPipeline

pipe = AnimeSegPipeline.from_pretrained()
result = pipe("path/to/image.jpg")

result.image.save("mask.png")
```

## Options

See [docs/usage.md](https://github.com/suzukimain/AnimeSeg/blob/preview/docs/usage.md) for everything a result contains.

```python
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

# Device and precision (default: the GPU if there is one, full precision)
pipe = AnimeSegPipeline.from_pretrained(device="cuda", dtype=torch.float16)

# Only use files that are already downloaded
pipe = AnimeSegPipeline.from_pretrained(local_files_only=True)

# Another version, or any local .safetensors file
path = hf_hub_download("suzukimain/AnimeSeg", "models/anime_seg_mask2former_v3.safetensors")
pipe = AnimeSegPipeline.from_pretrained(path)

# PIL images work too. The result has the size of the input.
result = pipe(Image.open("path/to/image.jpg"))
mask = result.image.resize((1024, 1024), Image.NEAREST)
```

<details>
<summary>Background removal (third-party model)</summary>

As an extra, AnimeSeg can also run the background removal model of [SkyTNT/anime-segmentation](https://github.com/SkyTNT/anime-segmentation).

```python
from anime_seg import AnimeSegImageSegmentationPipeline

pipe = AnimeSegImageSegmentationPipeline.from_pretrained()
result = pipe("path/to/image.jpg")

result.image.save("no_bg_output.png")  # the input with a transparent background (PIL.Image, RGBA)
mask = result.map                      # (H, W) float32 foreground mask in [0, 1]
```

</details>

## Models

Weights are hosted at [suzukimain/AnimeSeg](https://huggingface.co/suzukimain/AnimeSeg).

| Model | Task | Base Model | Classes | Weights | License Stated by Upstream |
|---|---|---|---:|---|---|
| **Mask2Former v4** *(default)* | Character Segmentation | [Mask2Former Swin-L](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic) | 12 | [v4.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/anime_seg_mask2former_v4.safetensors) | See note¹ |
| **Mask2Former v3** | Character Segmentation | [Mask2Former Swin-B](https://huggingface.co/facebook/mask2former-swin-base-ade-semantic) | 12 | [v3.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/anime_seg_mask2former_v3.safetensors) | See note¹ |
| **DINOv2 v2** *(legacy)* | Character Segmentation | [DINOv2-Large](https://huggingface.co/facebook/dinov2-large) | 13 | [v2.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/anime_seg_dinov2_v2.safetensors) | [Apache-2.0](https://github.com/facebookresearch/dinov2#license) |
| **BgRemover** | Background Removal | [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg) *(unmodified copy)* | — | [BgRemover.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/remove_bg/BgRemover.safetensors) | [Apache-2.0](https://huggingface.co/skytnt/anime-seg) |

AnimeSeg does not declare a license for these files as a whole. The last column shows what each upstream project states; see [THIRD_PARTY_NOTICES.md](https://github.com/suzukimain/AnimeSeg/blob/preview/THIRD_PARTY_NOTICES.md) for details.

- ¹ Upstream [README](https://github.com/facebookresearch/Mask2Former#license): mostly MIT. [MODEL_ZOO.md](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#license): CC BY-NC 4.0 for downloadable models.

For the non-commercial research preview model **AnimeSeg-Next**, see [docs/Research.md](https://github.com/suzukimain/AnimeSeg/blob/preview/docs/Research.md).

- **File names**: `models/anime_seg_{architecture}_v{version}.safetensors`
- **Default**: the newest Mask2Former model listed in `config.json` of the repository

## Segmentation Classes and Mask Colors

See [docs/classes.md](https://github.com/suzukimain/AnimeSeg/blob/preview/docs/classes.md) for class IDs and RGB colors.

## Migrating from 0.4.x

<details>
<summary>Deprecated entry points and their replacements</summary>

| Deprecated | Use instead |
|---|---|
| `AnimeSegPipeline.from_mask2former()` | `AnimeSegPipeline.from_pretrained()`, and `image` of the result |
| `AnimeSegPipeline.from_bg_remover()`, `BgRemover` | `AnimeSegImageSegmentationPipeline.from_pretrained()`, and `image` of the result (transparent, not white) |
| `bg_pipe(image, return_mask=True)` | `map` of the result (an array, not an image) |
| `AnimeSegPipeline.from_dinoV2()` | `AnimeSegPipeline.from_pretrained()` (the classes differ) |
| `.to("cuda")` | `from_pretrained(device="cuda")` |
| `pipe(image, width=..., height=...)` | `result.image.resize((width, height), Image.NEAREST)` |

The `AnimeSegPipeline()` constructor, with or without `architecture=...`, is removed in `0.5.0`. Pin `anime_seg<0.5` if you rely on it.

</details>

## License

- **Source code**: [Apache License 2.0](https://github.com/suzukimain/AnimeSeg/blob/preview/LICENSE). Third-party and derived code is listed in [THIRD_PARTY_NOTICES.md](https://github.com/suzukimain/AnimeSeg/blob/preview/THIRD_PARTY_NOTICES.md).
- **Model weights**: not covered by the source code license. The base model of each file and the license stated by its upstream are listed under [Models](#models) above and in [THIRD_PARTY_NOTICES.md](https://github.com/suzukimain/AnimeSeg/blob/preview/THIRD_PARTY_NOTICES.md).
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
