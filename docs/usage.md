# Results

A pipeline returns one object. All of its images and arrays have the size of the input.

## AnimeSegPipeline

Returns an `AnimeSegOutput`.

| Name | Type | Content |
|---|---|---|
| `result.image` | `PIL.Image` (RGB) | Colored segmentation mask |
| `result.overlay` | `PIL.Image` (RGB) | The colored mask (60%) over the input |
| `result.map` | `np.ndarray` (H, W), int32 | Class IDs, 0 to 11 |

- Names of the classes: `pipe.model.config.id2label`
- Class IDs and RGB colors: [classes.md](classes.md)

## AnimeSegNextPipeline

Returns an `AnimeSegNextOutput`. It has everything above, with class IDs 0 to 36, and:

| Name | Type | Content |
|---|---|---|
| `result.depth_image` | `PIL.Image` (L, grayscale) | The depth as an image: closer is brighter, and the background is black |
| `result.depth` | `np.ndarray` (H, W), float32 | Relative depth in `[0, 1]`: smaller is closer |

- `depth_image` is `(1 - depth) * 255`, so its brightness is the opposite of `depth`.
- The values of `depth` in the background have no meaning. Use `result.map != 0` to select the character.

## AnimeSegImageSegmentationPipeline

Returns an `AnimeSegBackgroundRemovalOutput`.

| Name | Type | Content |
|---|---|---|
| `result.image` | `PIL.Image` (RGBA) | The input with a transparent background |
| `result.map` | `np.ndarray` (H, W), float32 | Foreground mask in `[0, 1]` |
