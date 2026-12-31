# Third-Party Notices

Unless noted otherwise, the source code in this repository is licensed under
the Apache License 2.0 (see [`LICENSE`](LICENSE)). Model weights and demo assets
are distributed separately and are **not** covered by the source code license.

---

## Third-Party and Derived Code

This repository incorporates material from the projects listed below. All of it
is licensed under the Apache License 2.0; the full license text is in
[`LICENSE`](LICENSE). Copyright notices are reproduced only where the upstream
project states one.

### SkyTNT/anime-segmentation

**Source**: [https://github.com/SkyTNT/anime-segmentation](https://github.com/SkyTNT/anime-segmentation)

**License**: Apache License 2.0 ([upstream LICENSE](https://github.com/SkyTNT/anime-segmentation/blob/main/LICENSE))

**Copyright notice**: none stated in the upstream `LICENSE` or in the source
files used here. There is no `NOTICE` file in the repository root.

**Files and changes**:

- `src/anime_seg/remove_bg/isnet.py`: taken from
  [`model/isnet.py`](https://github.com/SkyTNT/anime-segmentation/blob/main/model/isnet.py).
  Removed the unused `from torchvision import models` import and added a file
  header.
- `src/anime_seg/pipeline.py`: the preprocessing and inference steps in
  `AnimeSegImageSegmentationPipeline` are adapted from `get_mask` in
  [`inference.py`](https://github.com/SkyTNT/anime-segmentation/blob/main/inference.py).
  Rewritten as a transformers pipeline; changed the default input size; removed
  the AMP option; added input checks and checkpoint loading; returns an
  `AnimeSegBackgroundRemovalOutput`.

### xuebinqin/DIS

**Source**: [https://github.com/xuebinqin/DIS](https://github.com/xuebinqin/DIS)

**License**: Apache License 2.0 ([upstream LICENSE.md](https://github.com/xuebinqin/DIS/blob/main/LICENSE.md))

**Copyright notice**: none stated in the upstream `LICENSE.md` or in the source
file. There is no `NOTICE` file in the repository root.

**Files and changes**:

- `src/anime_seg/remove_bg/isnet.py`: original source is
  [`IS-Net/models/isnet.py`](https://github.com/xuebinqin/DIS/blob/main/IS-Net/models/isnet.py),
  obtained through SkyTNT/anime-segmentation. Differences other than those
  listed above already exist in the SkyTNT version.

### huggingface/diffusers

**Source**: [https://github.com/huggingface/diffusers](https://github.com/huggingface/diffusers)

**License**: Apache License 2.0 ([upstream LICENSE](https://github.com/huggingface/diffusers/blob/main/LICENSE))

**Copyright notice** (from the source file):

```
Copyright 2021 The HuggingFace Team. All rights reserved.
```

There is no `NOTICE` file in the repository root.

**Files and changes**:

- `utils/release.py`: adapted from
  [`utils/release.py`](https://github.com/huggingface/diffusers/blob/6edb1d812d10133d8f76ffe8c7cd2a823ca63798/utils/release.py).
  Reduced to updating the version in `src/anime_seg/__init__.py` and `setup.py`;
  added fallback patterns, error handling, and command-line options for showing,
  setting and publishing a version. This file is not included in the PyPI
  package.

---

## Upstream Model Weight Notes (Separate from Code License)

Pretrained and fine-tuned weights are downloaded separately (for example from
Hugging Face) and are **not** covered by the Apache-2.0 source code license.
AnimeSeg does not declare a license for the model files as a whole; the table
below shows what each upstream project states. Each file contains the full set
of model parameters, not only the changes made in AnimeSeg. Users are
responsible for checking the upstream terms of each model.

Research models under `models/research/` (including AnimeSeg-Next) are released
for non-commercial research purposes only and are not intended for commercial
use (see [`docs/Research.md`](docs/Research.md)).

| File in [suzukimain/AnimeSeg](https://huggingface.co/suzukimain/AnimeSeg) | Base model | License stated by upstream |
|---|---|---|
| `models/anime_seg_mask2former_v4.safetensors` | [facebook/mask2former-swin-large-ade-semantic](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic), fine-tuned | Statements differ. See below. |
| `models/anime_seg_mask2former_v3.safetensors` | [facebook/mask2former-swin-base-ade-semantic](https://huggingface.co/facebook/mask2former-swin-base-ade-semantic), fine-tuned | Statements differ. See below. |
| `models/anime_seg_dinov2_v2.safetensors` | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large), partly fine-tuned, with an added decoder | Apache-2.0 for code and model weights ([DINOv2 README](https://github.com/facebookresearch/dinov2#license)) |
| `models/remove_bg/BgRemover.safetensors` | [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg), unmodified copy of `model.safetensors` (identical SHA-256) | Apache-2.0 ([Hugging Face model card](https://huggingface.co/skytnt/anime-seg)) |

| File in [suzukimain/AnimeSeg](https://huggingface.co/suzukimain/AnimeSeg) (Research Version) | Base model | License |
|---|---|---|
| `models/research/anime_seg-next_mask2former_v4.safetensors` | [facebook/mask2former-swin-large-ade-semantic](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic), modified | Non-commercial research purposes only (see [docs/Research.md](docs/Research.md)) |

### Mask2Former weights (facts as of 2026-12-23)

- **Repository license:** [facebookresearch/Mask2Former#license](https://github.com/facebookresearch/Mask2Former#license)
  states that the majority of Mask2Former is licensed under the MIT License,
  with portions under separate terms (Swin-Transformer-Semantic-Segmentation,
  Deformable-DETR).
- **License change:** commit [`9b0651c`](https://github.com/facebookresearch/Mask2Former/commit/9b0651c6c1d5b3af2e6da0589b719c514ec0d69a)
  changed the repository license from CC BY-NC 4.0 to MIT on 2022-05-20.
- **`MODEL_ZOO.md`:** [this document](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md)
  still states that the models available for download through it are licensed
  under CC BY-NC 4.0.
- **Unanswered issues:** [#204](https://github.com/facebookresearch/Mask2Former/issues/204) and
  [#206](https://github.com/facebookresearch/Mask2Former/issues/206) ask whether the
  MIT License also applies to the pretrained weights. Neither has a maintainer
  reply. The repository was archived by its owner on 2025-01-01.
- **Hugging Face model cards:** the cards of the two base models list the
  license as `other`, and state that they were written by the Hugging Face team
  because the team releasing Mask2Former did not write one.
- **Training data:** the base models were trained on ADE20K. The
  [ADE20K terms](https://ade20k.csail.mit.edu/terms/) limit use of the images to
  non-commercial research and educational purposes, and do not mention trained
  models.
- **In AnimeSeg:** these statements differ, and no clarification from the
  maintainers was found. AnimeSeg therefore does not state whether the upstream
  terms allow commercial use of Mask2Former-derived weights. This concerns the
  upstream rights only, not the rights held by suzukimain.

---

## Items Excluded from Third-Party Code Notices

- **Python runtime dependencies:** the packages listed in `setup.py` (`torch`,
  `numpy`, `scipy`, `Pillow`, `transformers`, `huggingface_hub`, `safetensors`,
  `opencv-python`) are installed separately, not bundled, and remain
  under their own licenses.
- **General concepts and methods:** references to architectures or algorithms
  (the names and ideas of CBAM and U-Net++ in `dinoV2_model.py`, and the
  softmax-sigmoid product in Mask2Former postprocessing) are not listed as
  copied third-party code.
- **Demo images:** the sample images in the documentation are AI-generated and are
  not covered by the source code license.
