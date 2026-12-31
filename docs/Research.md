# AnimeSeg-Next (Research Preview)

> [!IMPORTANT]
> The **AnimeSeg-Next** model weights are provided **for non-commercial research purposes only**.
> Please review the [License](#license) section before downloading or using the weights.

`AnimeSeg-Next` is a research-preview model family, separate from the standard `AnimeSeg` models.

- **Input**: front-facing anime characters
- **Segmentation**: 37 parts, designed for Live2D / layered workflows
- **Depth**: a normalized depth map in `[0, 1]`, where smaller values are closer

## Installation (Preview)

```bash
pip install anime_seg==0.5.0a3
```

- Specify the version: `0.5.0a3` is a pre-release, and `pip install anime_seg` still installs the stable `0.4.x`.
- Requirements: Python `>= 3.10`, `torch >= 2.4.1`, `transformers >= 5.0`.

## Usage

```python
from anime_seg import AnimeSegNextPipeline

pipe = AnimeSegNextPipeline.from_pretrained()
result = pipe("path/to/image.jpg")

result.image.save("mask.png")
result.depth_image.save("depth.png")
```

- Everything a result contains: [usage.md](usage.md#animesegnextpipeline)
- Class IDs and RGB colors: [classes.md](classes.md#animeseg-next-37-classes)
- Options of `from_pretrained()` and the other pipelines: [README](../README.md#options)

<details>
<summary>Changes from 0.5.0a2</summary>

| `0.5.0a2` | `0.5.0a3` |
|---|---|
| `result.color_map` | `result.image` |
| `result.overlay_map` | `result.overlay` |
| `result.segmentation_map` | `result.map` |
| `result.depth` | `result.depth` (unchanged) |
| `result.class_names` | `pipe.model.config.id2label` |
| `result.id_to_color` | Removed. See [classes.md](classes.md#animeseg-next-37-classes) |
| `result.source_image` | Removed |

</details>

## Models

| Model | Task | Classes | Weights | License |
|---|---|---:|---|---|
| **AnimeSeg-Next v4** *(preview)* | Part Segmentation & Depth | 37 | [anime_seg-next_mask2former_v4.safetensors](https://huggingface.co/suzukimain/AnimeSeg/blob/main/models/research/anime_seg-next_mask2former_v4.safetensors) | [Non-commercial research only](#license) |

## License

- **Source code**: [`LICENSE`](../LICENSE)
- **Model weights**: Released for non-commercial research purposes only (not intended for commercial use) and not covered by the source code license. Provided "as is", without warranty of any kind. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for upstream model notes.