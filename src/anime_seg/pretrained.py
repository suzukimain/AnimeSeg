# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""The segmentation pipelines of ``from_pretrained()``. The entry points of 0.4.1 do not use this."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, SwinConfig

DEFAULT_REPO_ID = "suzukimain/AnimeSeg"
# config.json of the repo counts the downloads of this file, but does not name it.
NEXT_FILENAME = "models/research/anime_seg-next_mask2former_v4.safetensors"

INPUT_SIZE = 768

# Class name -> mask color. The position is the class ID.
# Left and right are the sides of the image, not of the character.
ANIME_SEG_CLASSES = {
    "background": (0, 0, 0),
    "skin": (255, 220, 180),
    "face": (100, 150, 255),
    "hair_main": (255, 0, 0),
    "left_eye": (0, 255, 255),
    "right_eye": (255, 255, 0),
    "left_eyebrow": (150, 255, 0),
    "right_eyebrow": (0, 255, 100),
    "nose": (255, 140, 0),
    "mouth": (255, 0, 150),
    "clothes": (180, 0, 255),
    "accessory": (128, 128, 0),
}

# Left and right are the character's own, unlike in ANIME_SEG_CLASSES.
NEXT_CLASSES = {
    "background": (0, 0, 0),
    "back_hair": (75, 0, 130),
    "bottomwear": (0, 102, 204),
    "ears_left": (100, 180, 220),
    "ears_right": (220, 120, 80),
    "earwear_right": (70, 120, 200),
    "earwear_left": (220, 100, 40),
    "eyebrow_left": (50, 100, 200),
    "eyebrow_right": (200, 80, 30),
    "eyelash_left": (40, 80, 180),
    "eyelash_right": (180, 60, 20),
    "eyewear_left": (100, 160, 240),
    "eyewear_right": (240, 140, 60),
    "eyewhite_left": (200, 240, 255),
    "eyewhite_right": (255, 240, 200),
    "face": (100, 150, 255),
    "footwear": (32, 64, 96),
    "front_hair": (255, 128, 0),
    "handwear": (192, 192, 192),
    "headwear": (200, 100, 50),
    "irides_left": (80, 140, 220),
    "irides_right": (220, 180, 80),
    "legwear": (204, 51, 102),
    "mouth": (255, 0, 150),
    "neck": (210, 170, 140),
    "neckwear": (100, 100, 100),
    "nose": (255, 140, 0),
    "objects": (128, 128, 128),
    "tail": (200, 50, 50),
    "topwear": (0, 128, 0),
    "wings": (255, 255, 0),
    "handwear_right": (180, 100, 255),
    "handwear_left": (255, 140, 100),
    "legwear_right": (100, 200, 255),
    "legwear_left": (255, 200, 100),
    "footwear_right": (100, 255, 180),
    "footwear_left": (255, 100, 160),
}

# Width of the first Swin layer (Base, Large) -> attention heads of each stage.
_SWIN_NUM_HEADS = {128: [4, 8, 16, 32], 192: [6, 12, 24, 48]}


@dataclass
class AnimeSegOutput:
    """Segmentation (+ optional depth) result.

    Attributes:
        segmentation_map: HxW int32 array of class indices.
        color_map: PIL Image with RGB class colors.
        class_names: Ordered list of class label strings.
        id_to_color: Mapping from class index to (R, G, B) tuple.
        depth: HxW float32 depth map in [0, 1], if the model has one.
        source_image: The input image in RGB.
    """

    segmentation_map: np.ndarray
    color_map: Image.Image
    class_names: List[str]
    id_to_color: Dict[int, Tuple[int, int, int]]
    source_image: Image.Image
    depth: Optional[np.ndarray] = None

    @property
    def overlay_map(self) -> Image.Image:
        """The color mask (60%) over the source image."""
        return Image.blend(self.source_image, self.color_map, 0.6)


class _DepthHead(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Mask2Former(Mask2FormerForUniversalSegmentation):
    """The transformers model plus an optional depth head."""

    # Whether a checkpoint has these depends on the transformers version that saved it.
    # The first is computed by the model, the second is not used for inference.
    _depends_on_version = [r"relative_position_index$", r"encoder\.swin\.layernorm\."]
    _keys_to_ignore_on_load_missing = [r"^criterion\.", *_depends_on_version]  # criterion: the training loss
    _keys_to_ignore_on_load_unexpected = _depends_on_version

    def __init__(self, config: Mask2FormerConfig) -> None:
        super().__init__(config)
        self.depth_head = _DepthHead(config.feature_size) if config.has_depth_head else None


def _load_model(path: str, num_labels: int) -> _Mask2Former:
    state_dict = {k: v for k, v in load_file(path).items() if not k.startswith("criterion.")}
    width = next(v.shape[0] for k, v in state_dict.items() if k.endswith("patch_embeddings.projection.weight"))
    # Same model as facebook/mask2former-swin-{base,large}-ade-semantic, written
    # out so that a checkpoint loads without downloading anything else.
    backbone_config = SwinConfig(
        embed_dim=width,
        depths=[2, 2, 18, 2],
        num_heads=_SWIN_NUM_HEADS[width],
        window_size=12,
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    config = Mask2FormerConfig(backbone_config=backbone_config)
    config.num_labels = num_labels
    config.has_depth_head = any(k.startswith("depth_head.") for k in state_dict)
    # transformers also renames the parameters that its versions call differently.
    model, info = _Mask2Former.from_pretrained(None, config=config, state_dict=state_dict, output_loading_info=True)
    # It only warns about these: missing weights stay random and unexpected ones are dropped.
    for problem in ("missing_keys", "unexpected_keys"):
        if info[problem]:
            raise RuntimeError(f"{path}: {len(info[problem])} {problem}, e.g. {sorted(info[problem])[:3]}")
    return model


def _resize(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class _SegmentationPipeline:
    classes: Dict[str, Tuple[int, int, int]]

    def __init__(self, model: _Mask2Former) -> None:
        self.model = model.eval()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path, None] = None,
        *,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        token: Optional[str] = None,
    ):
        """Load a pipeline that returns an :class:`AnimeSegOutput`.

        Args:
            pretrained_model_name_or_path: Hub repo ID or local .safetensors file.
                Default: the released model.
            device: ``"cpu"`` or ``"cuda"``. Defaults to CUDA if available.
            dtype: Default: full precision.
            token: Hugging Face access token.
        """
        source = DEFAULT_REPO_ID if pretrained_model_name_or_path is None else str(pretrained_model_name_or_path)
        if os.path.isfile(source):
            path = source
        else:
            # The Hub counts requests of config.json as downloads.
            config_path = hf_hub_download(source, "config.json", token=token)
            path = hf_hub_download(source, cls._filename_in_repo(config_path), token=token)
        model = _load_model(path, len(cls.classes))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model.to(device=device, dtype=dtype or torch.float32))

    @classmethod
    def _filename_in_repo(cls, config_path: str) -> str:
        raise NotImplementedError

    def _predict(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return BxCxHxW class scores and, if the model has it, Bx1xHxW depth in [0, 1]."""
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    @torch.inference_mode()
    def __call__(self, image: Union[str, Path, Image.Image]) -> AnimeSegOutput:
        """Segment one image. The result has the size of the input."""
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        source = image.convert("RGB")

        x = np.array(source.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        scores, depth = self._predict(torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype))

        segmentation = scores.argmax(dim=1)[0].cpu().numpy().astype(np.int32)
        palette = np.array(list(self.classes.values()), dtype=np.uint8)
        # Resize with PIL: the "nearest" of torch and OpenCV picks different pixels.
        segmentation_map = np.array(Image.fromarray(segmentation).resize(source.size, Image.NEAREST))
        color_map = Image.fromarray(palette[segmentation]).resize(source.size, Image.NEAREST)
        if depth is not None:
            depth = _resize(depth.float(), source.size[::-1])[0, 0].cpu().numpy()
        return AnimeSegOutput(
            segmentation_map=segmentation_map,
            color_map=color_map,
            class_names=list(self.classes),
            id_to_color=dict(enumerate(self.classes.values())),
            source_image=source,
            depth=depth,
        )


def _semantic_scores(class_logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Combine per-query classes and masks into BxCxHxW class scores."""
    return torch.einsum("bqc,bqhw->bchw", class_logits.softmax(dim=-1)[..., :-1], masks)


class AnimeSegMask2FormerPipeline(_SegmentationPipeline):
    """AnimeSeg: 12 classes. Created by ``AnimeSegPipeline.from_pretrained()``."""

    classes = ANIME_SEG_CLASSES

    @classmethod
    def _filename_in_repo(cls, config_path):
        """The newest Mask2Former model in ``models``. Anything else in the file is ignored."""
        with open(config_path, encoding="utf-8") as file:
            entries = json.load(file)["models"]
        entries = [
            entry
            for entry in entries
            if isinstance(entry, dict)
            and str(entry.get("Architecture", "")).lower() == "mask2former"
            and isinstance(entry.get("Version"), int)
            and isinstance(entry.get("FilePath"), str)
        ]
        if not entries:
            raise ValueError(f"No Mask2Former model in {config_path}")
        return max(entries, key=lambda entry: entry["Version"])["FilePath"]

    def _predict(self, pixel_values):
        out = self.model(pixel_values=pixel_values)
        # As in 0.4.1: resize first, then sigmoid.
        masks = _resize(out.masks_queries_logits, pixel_values.shape[-2:]).sigmoid()
        return _semantic_scores(out.class_queries_logits, masks), None


class AnimeSegNextPipeline(_SegmentationPipeline):
    """AnimeSeg-Next: 37 classes and depth::

        pipe = AnimeSegNextPipeline.from_pretrained()
        result = pipe("image.png")
        result.color_map.save("mask.png")
    """

    classes = NEXT_CLASSES

    @classmethod
    def _filename_in_repo(cls, config_path):
        return NEXT_FILENAME

    def _predict(self, pixel_values):
        size = pixel_values.shape[-2:]
        out = self.model(pixel_values=pixel_values)
        # As in training: sigmoid first, then resize.
        masks = _resize(out.masks_queries_logits.sigmoid(), size)
        depth = None
        if self.model.depth_head is not None:
            depth = _resize(self.model.depth_head(out.pixel_decoder_last_hidden_state).sigmoid(), size)
        return _semantic_scores(out.class_queries_logits, masks), depth
