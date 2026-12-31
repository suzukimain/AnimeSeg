# Segmentation Classes and Mask Colors

`result.map` contains the IDs, and `result.image` uses the colors. `pipe.model.config.id2label` gives the class key of each ID.

- [AnimeSeg (12 classes)](#animeseg-12-classes)
- [AnimeSeg-Next (37 classes)](#animeseg-next-37-classes)
- [DINOv2 (13 classes, deprecated)](#dinov2-13-classes-deprecated)

## AnimeSeg (12 classes)

Returned by `AnimeSegPipeline`. `left_*` and `right_*` refer to the sides of the image, not of the character.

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

## AnimeSeg-Next (37 classes)

Returned by `AnimeSegNextPipeline`. `*_left` and `*_right` refer to the character's own left and right. For example, `irides_right` is the character's right eye, which appears on the left side of the image when the character faces the viewer.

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

## DINOv2 (13 classes, deprecated)

Used by the deprecated `AnimeSegPipeline.from_dinoV2()`, which returns only the colored mask. IDs 0 to 10 are the same as in [AnimeSeg](#animeseg-12-classes). The others are:

| ID | Class Key | RGB | Color |
|---:|---|---|---|
| 11 | hair_thin | (128, 0, 0) | Dark Red |
| 12 | unknown | (64, 64, 64) | Dark Gray |
