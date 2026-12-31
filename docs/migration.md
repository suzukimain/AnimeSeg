# Migration

- [From 0.4.x](#from-04x)
- [From 0.5.0a2](#from-050a2)

## From 0.4.x

The deprecated entry points keep working for now with a `FutureWarning`, and will be removed in a later release.

| Deprecated | Use instead |
|---|---|
| `AnimeSegPipeline.from_mask2former()` | `AnimeSegPipeline.from_pretrained()`, and `image` of the result |
| `AnimeSegPipeline.from_bg_remover()`, `BgRemover` | `AnimeSegImageSegmentationPipeline.from_pretrained()`, and `image` of the result (transparent, not white) |
| `bg_pipe(image, return_mask=True)` | `map` of the result (an array, not an image) |
| `AnimeSegPipeline.from_dinoV2()` | `AnimeSegPipeline.from_pretrained()` (the classes differ) |
| `.to("cuda")` | `from_pretrained(device="cuda")` |
| `pipe(image, width=..., height=...)` | `result.image.resize((width, height), Image.NEAREST)` |

- **Removed in `0.5.0`**: the `AnimeSegPipeline()` constructor, with or without `architecture=...`. Pin `anime_seg<0.5` if you rely on it.

## From 0.5.0a2

| `0.5.0a2` | `0.5.0a3` |
|---|---|
| `result.color_map` | `result.image` |
| `result.overlay_map` | `result.overlay` |
| `result.segmentation_map` | `result.map` |
| `result.depth` | `result.depth` (unchanged, but only in the result of `AnimeSegNextPipeline`) |
| `result.class_names` | `pipe.model.config.id2label` |
| `result.id_to_color` | Removed. See [classes.md](classes.md#animeseg-next-37-classes) |
| `result.source_image` | Removed |
| `BgRemover.from_pretrained()` | `AnimeSegImageSegmentationPipeline.from_pretrained()`, and `image` of the result (transparent, not white) |
