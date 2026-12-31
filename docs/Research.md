# AnimeSeg-Next (Research Preview)

> [!IMPORTANT]
> The **AnimeSeg-Next** model weights are provided **for non-commercial research purposes only**.
> Please review the [License](#license) section before downloading or using the weights.

`AnimeSeg-Next` is a research-preview model family separate from the standard `AnimeSeg` models.
It segments front-facing anime characters into **37 parts** (designed for Live2D / layered workflows) and outputs a normalized **depth map** (`[0, 1]`, smaller values are closer).

## Installation (Preview)

`0.5.0a3` is a pre-release. `pip install anime_seg` continues to install the stable `0.4.x` release, so specify the version to install the preview:

```bash
pip install anime_seg==0.5.0a3
```

Requirements: Python `>= 3.10`, `torch >= 2.4.1`, `transformers >= 5.0`.

## Usage

```python
from anime_seg import AnimeSegNextPipeline

pipe = AnimeSegNextPipeline.from_pretrained()
result = pipe("path/to/image.jpg")

result.color_map.save("mask.png")       # colored segmentation mask (PIL.Image)
result.overlay_map.save("overlay.png")  # 60% mask blended over source (PIL.Image)
seg = result.segmentation_map           # (H, W) int32 class IDs [0..36]
depth = result.depth                    # (H, W) float32 depth in [0, 1]
```

Optional keyword arguments for `from_pretrained()` include `device="cuda"`, `dtype=torch.float16`, `token=...`, and `local_files_only=True`. You can also pass a local `.safetensors` file path as the first argument.

`AnimeSegPipeline.from_pretrained()` and `AnimeSegImageSegmentationPipeline.from_pretrained()` (background removal) are also available in `0.5.0a3`. The older entry points (`from_mask2former()`, `from_dinoV2()`, `from_bg_remover()`, and `BgRemover`) are deprecated. They still work for now, but will be removed in a later release.

## Models

| Model | Task | Classes | Weights | License |
|---|---|---:|---|---|
| **AnimeSeg-Next v4** *(preview)* | Part Segmentation & Depth | 37 | [anime_seg-next_mask2former_v4.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/research/anime_seg-next_mask2former_v4.safetensors) | [Non-commercial research only](#license) |

<details>
<summary>37 Segmentation Classes and RGB Colors</summary>

`*_left` and `*_right` refer to the character's own left and right. For example, `irides_right` is the character's right eye, which appears on the left side of the image when the character faces the viewer.

| ID | Class Key | RGB |
|---:|---|---|
| 0 | `background` | (0, 0, 0) |
| 1 | `back_hair` | (75, 0, 130) |
| 2 | `bottomwear` | (0, 102, 204) |
| 3 | `ears_left` | (100, 180, 220) |
| 4 | `ears_right` | (220, 120, 80) |
| 5 | `earwear_right` | (70, 120, 200) |
| 6 | `earwear_left` | (220, 100, 40) |
| 7 | `eyebrow_left` | (50, 100, 200) |
| 8 | `eyebrow_right` | (200, 80, 30) |
| 9 | `eyelash_left` | (40, 80, 180) |
| 10 | `eyelash_right` | (180, 60, 20) |
| 11 | `eyewear_left` | (100, 160, 240) |
| 12 | `eyewear_right` | (240, 140, 60) |
| 13 | `eyewhite_left` | (200, 240, 255) |
| 14 | `eyewhite_right` | (255, 240, 200) |
| 15 | `face` | (100, 150, 255) |
| 16 | `footwear` | (32, 64, 96) |
| 17 | `front_hair` | (255, 128, 0) |
| 18 | `handwear` | (192, 192, 192) |
| 19 | `headwear` | (200, 100, 50) |
| 20 | `irides_left` | (80, 140, 220) |
| 21 | `irides_right` | (220, 180, 80) |
| 22 | `legwear` | (204, 51, 102) |
| 23 | `mouth` | (255, 0, 150) |
| 24 | `neck` | (210, 170, 140) |
| 25 | `neckwear` | (100, 100, 100) |
| 26 | `nose` | (255, 140, 0) |
| 27 | `objects` | (128, 128, 128) |
| 28 | `tail` | (200, 50, 50) |
| 29 | `topwear` | (0, 128, 0) |
| 30 | `wings` | (255, 255, 0) |
| 31 | `handwear_right` | (180, 100, 255) |
| 32 | `handwear_left` | (255, 140, 100) |
| 33 | `legwear_right` | (100, 200, 255) |
| 34 | `legwear_left` | (255, 200, 100) |
| 35 | `footwear_right` | (100, 255, 180) |
| 36 | `footwear_left` | (255, 100, 160) |

</details>

## License

- **Source code**: [`LICENSE`](../LICENSE)
- **Model weights**: Released for non-commercial research purposes only (not intended for commercial use) and not covered by the source code license. Provided "as is", without warranty of any kind. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for upstream model notes.