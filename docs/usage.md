# Usage & Options

- [Options](#options)
- [Results](#results)
- [Background removal](#background-removal)

## Options

The options of `from_pretrained()` are the same for all pipelines.

```python
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from anime_seg import AnimeSegPipeline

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

## Results

A pipeline returns one object. All of its images and arrays have the size of the input.

### AnimeSegPipeline

Returns an `AnimeSegOutput`.

| Name | Type | Content |
|---|---|---|
| `result.image` | `PIL.Image` (RGB) | Colored segmentation mask |
| `result.overlay` | `PIL.Image` (RGB) | The colored mask (60%) over the input |
| `result.map` | `np.ndarray` (H, W), int32 | Class IDs, 0 to 11 |

- Names of the classes: `pipe.model.config.id2label`
- Class IDs and RGB colors: [classes.md](classes.md)

### AnimeSegNextPipeline

Returns an `AnimeSegNextOutput`. It has everything above, with class IDs 0 to 36, and:

| Name | Type | Content |
|---|---|---|
| `result.depth_image` | `PIL.Image` (L, grayscale) | The depth as an image: closer is brighter, and the background is black |
| `result.depth` | `np.ndarray` (H, W), float32 | Relative depth in `[0, 1]`: smaller is closer |

- `depth_image` is `(1 - depth) * 255`, so its brightness is the opposite of `depth`.
- The values of `depth` in the background have no meaning. Use `result.map != 0` to select the character.

## Background removal

As an extra, AnimeSeg can also run the background removal model of [SkyTNT/anime-segmentation](https://github.com/SkyTNT/anime-segmentation).

```python
from anime_seg import AnimeSegImageSegmentationPipeline

pipe = AnimeSegImageSegmentationPipeline.from_pretrained()
result = pipe("path/to/image.jpg")

result.image.save("no_bg_output.png")  # the input with a transparent background (PIL.Image, RGBA)
mask = result.map                      # (H, W) float32 foreground mask in [0, 1]
```

It returns an `AnimeSegBackgroundRemovalOutput`.

| Name | Type | Content |
|---|---|---|
| `result.image` | `PIL.Image` (RGBA) | The input with a transparent background |
| `result.map` | `np.ndarray` (H, W), float32 | Foreground mask in `[0, 1]` |
