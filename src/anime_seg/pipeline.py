# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------
#
# The preprocessing and inference steps in `AnimeSegImageSegmentationPipeline` are adapted from `get_mask` in
# https://github.com/SkyTNT/anime-segmentation/blob/main/inference.py
# Modifications: rewritten as a transformers pipeline; changed the default input size; removed the AMP
# option; added input checks and checkpoint loading; returns an
# `AnimeSegBackgroundRemovalOutput`.
# See THIRD_PARTY_NOTICES.md in the project root.

"""The pipelines. Each one inherits from ``transformers.Pipeline``."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import Pipeline
from transformers.utils import ModelOutput

from .deprecated import entry_points
from .modeling import (
    AnimeSegForUniversalSegmentation,
    AnimeSegNextForUniversalSegmentation,
    load_isnet,
    load_mask2former,
)

DEFAULT_REPO_ID = "suzukimain/AnimeSeg"
# config.json of the repo counts the downloads of this file, but does not name it.
NEXT_FILENAME = "models/research/anime_seg-next_mask2former_v4.safetensors"
ISNET_FILENAME = "models/remove_bg/BgRemover.safetensors"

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


@dataclass
class AnimeSegOutput(ModelOutput):
    """Result of :class:`AnimeSegPipeline`. All images and arrays have the size of the input.

    Attributes:
        map: HxW int32 array of class IDs. ``pipe.model.config.id2label`` has the names.
    """

    map: np.ndarray = None
    _source: Image.Image = field(default=None, repr=False)

    _classes = ANIME_SEG_CLASSES  # not a field

    @cached_property
    def image(self) -> Image.Image:
        """``map`` in the colors of the classes, in RGB."""
        return Image.fromarray(np.array(list(self._classes.values()), dtype=np.uint8)[self.map])

    @cached_property
    def overlay(self) -> Image.Image:
        """``image`` (60%) over the input image, in RGB."""
        return Image.blend(self._source, self.image, 0.6)


@dataclass
class AnimeSegNextOutput(AnimeSegOutput):
    """Result of :class:`AnimeSegNextPipeline`: an :class:`AnimeSegOutput` plus depth.

    Attributes:
        depth: HxW float32 depth map in [0, 1]. Smaller is closer.
    """

    depth: np.ndarray = None

    _classes = NEXT_CLASSES

    @cached_property
    def depth_image(self) -> Image.Image:
        """``depth`` in grayscale: closer is brighter, and the background is black."""
        # The model does not learn the depth of the background.
        return Image.fromarray(((1.0 - self.depth) * (self.map != 0) * 255).astype(np.uint8))


@dataclass
class AnimeSegBackgroundRemovalOutput(ModelOutput):
    """Result of :class:`AnimeSegImageSegmentationPipeline`.

    Attributes:
        map: HxW float32 foreground mask in [0, 1].
    """

    map: np.ndarray = None
    _source: Image.Image = field(default=None, repr=False)

    @cached_property
    def image(self) -> Image.Image:
        """The input image with a transparent background, in RGBA."""
        image = self._source.copy()
        image.putalpha(Image.fromarray((self.map * 255).astype(np.uint8)))
        return image


def _find_checkpoint(source, filename, *, token=None, local_files_only=False) -> str:
    """Return ``source`` if it is a local file. Otherwise get ``filename`` from that Hub repo.

    ``filename`` can also be a function that reads it from the path of config.json.
    """
    source = DEFAULT_REPO_ID if source is None else str(source)
    if os.path.isfile(source):
        return source
    hub = {"token": token, "local_files_only": local_files_only}
    # The Hub counts requests of config.json as downloads.
    config_path = hf_hub_download(source, "config.json", **hub)
    return hf_hub_download(source, filename(config_path) if callable(filename) else filename, **hub)


def _newest_mask2former(config_path: str) -> str:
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


def _resize(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _open_image(image: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif not isinstance(image, Image.Image):
        raise ValueError(f"Input must be a PIL Image or a file path: {type(image)}")
    return image.convert("RGB")


def _preprocess(image: Union[str, Path, Image.Image]) -> dict:
    source = _open_image(image)
    x = np.array(source.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    return {"pixel_values": torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0), "source": source}


def _segment(class_logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Combine per-query classes and masks into a BxHxW map of class IDs."""
    return torch.einsum("bqc,bqhw->bchw", class_logits.softmax(dim=-1)[..., :-1], masks).argmax(dim=1)


def _class_map(outputs: dict) -> np.ndarray:
    segmentation = Image.fromarray(outputs["segmentation"][0].numpy().astype(np.int32))
    # Resize with PIL: the "nearest" of torch and OpenCV picks different pixels.
    return np.array(segmentation.resize(outputs["source"].size, Image.NEAREST))


class AnimeSegPipeline(Pipeline):
    """AnimeSeg: 12 classes::

        pipe = AnimeSegPipeline.from_pretrained()
        result = pipe("image.png")
        result.image.save("mask.png")
    """

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path, None] = None,
        *,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        token: Optional[str] = None,
        local_files_only: bool = False,
    ) -> AnimeSegPipeline:
        """Load the pipeline. A call of it returns an :class:`AnimeSegOutput`.

        Args:
            pretrained_model_name_or_path: Hub repo ID or local .safetensors file.
                Default: the released model.
            device: ``"cpu"`` or ``"cuda"``. Defaults to the GPU if there is one.
            dtype: Default: full precision.
            token: Hugging Face access token.
            local_files_only: Only use files that are already downloaded.
        """
        path = _find_checkpoint(
            pretrained_model_name_or_path, _newest_mask2former, token=token, local_files_only=local_files_only
        )
        model = load_mask2former(AnimeSegForUniversalSegmentation, path, list(ANIME_SEG_CLASSES), dtype)
        return cls(model, device=device)

    def _sanitize_parameters(self):
        return {}, {}, {}

    def preprocess(self, image):
        return _preprocess(image)

    def _forward(self, inputs):
        pixel_values = inputs["pixel_values"].to(self.dtype)
        out = self.model(pixel_values=pixel_values)
        # As in 0.4.1: resize first, then sigmoid.
        masks = _resize(out.masks_queries_logits, pixel_values.shape[-2:]).sigmoid()
        return {"segmentation": _segment(out.class_queries_logits, masks), "source": inputs["source"]}

    def postprocess(self, outputs):
        return AnimeSegOutput(map=_class_map(outputs), _source=outputs["source"])

    # Deprecated. The implementations are in `deprecated`.
    from_dinoV2 = classmethod(entry_points.from_dinoV2)
    from_mask2former = classmethod(entry_points.from_mask2former)
    from_bg_remover = classmethod(entry_points.from_bg_remover)


class AnimeSegNextPipeline(Pipeline):
    """AnimeSeg-Next: 37 classes and depth::

        pipe = AnimeSegNextPipeline.from_pretrained()
        result = pipe("image.png")
        result.image.save("mask.png")
    """

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path, None] = None,
        *,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        token: Optional[str] = None,
        local_files_only: bool = False,
    ) -> AnimeSegNextPipeline:
        """Load the pipeline. A call of it returns an :class:`AnimeSegNextOutput`.

        See :meth:`AnimeSegPipeline.from_pretrained` for the arguments.
        """
        path = _find_checkpoint(
            pretrained_model_name_or_path, NEXT_FILENAME, token=token, local_files_only=local_files_only
        )
        model = load_mask2former(AnimeSegNextForUniversalSegmentation, path, list(NEXT_CLASSES), dtype)
        return cls(model, device=device)

    def _sanitize_parameters(self):
        return {}, {}, {}

    def preprocess(self, image):
        return _preprocess(image)

    def _forward(self, inputs):
        pixel_values = inputs["pixel_values"].to(self.dtype)
        size = pixel_values.shape[-2:]
        out = self.model(pixel_values=pixel_values)
        # As in training: sigmoid first, then resize. The depth is the other way round.
        masks = _resize(out.masks_queries_logits.sigmoid(), size)
        depth = _resize(self.model.depth_head(self.model.get_pixel_features(out)), size).sigmoid()
        return {
            "segmentation": _segment(out.class_queries_logits, masks),
            "depth": depth,
            "source": inputs["source"],
        }

    def postprocess(self, outputs):
        depth = _resize(outputs["depth"].float(), outputs["source"].size[::-1])[0, 0].numpy()
        return AnimeSegNextOutput(map=_class_map(outputs), _source=outputs["source"], depth=depth)


class AnimeSegImageSegmentationPipeline(Pipeline):
    """Removes the background of an image::

        pipe = AnimeSegImageSegmentationPipeline.from_pretrained()
        result = pipe("image.png")
        result.image.save("output.png")
    """

    input_size = 1024  # longer side; the rest is padded

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path, None] = None,
        *,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        token: Optional[str] = None,
        local_files_only: bool = False,
    ) -> AnimeSegImageSegmentationPipeline:
        """Load the pipeline. A call of it returns an :class:`AnimeSegBackgroundRemovalOutput`.

        See :meth:`AnimeSegPipeline.from_pretrained` for the arguments.
        """
        path = _find_checkpoint(
            pretrained_model_name_or_path, ISNET_FILENAME, token=token, local_files_only=local_files_only
        )
        return cls(load_isnet(path, dtype), device=device)

    def _sanitize_parameters(self):
        return {}, {}, {}

    # Adapted from https://github.com/SkyTNT/anime-segmentation/blob/main/inference.py (get_mask)
    def preprocess(self, image):
        source = _open_image(image)
        s, (w0, h0) = self.input_size, source.size
        h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
        top, left = (s - h) // 2, (s - w) // 2
        x = np.zeros([s, s, 3], dtype=np.float32)
        x[top:top + h, left:left + w] = cv2.resize((np.array(source) / 255.0).astype(np.float32), (w, h))
        box = (top, top + h, left, left + w)
        return {"pixel_values": torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0), "source": source, "box": box}

    def _forward(self, inputs):
        mask = self.model(inputs["pixel_values"].to(self.dtype)).logits.sigmoid()
        return {"mask": mask.float(), "source": inputs["source"], "box": inputs["box"]}

    def postprocess(self, outputs):
        source = outputs["source"]
        top, bottom, left, right = outputs["box"]
        mask = cv2.resize(outputs["mask"][0, 0].numpy()[top:bottom, left:right], source.size)
        return AnimeSegBackgroundRemovalOutput(map=mask, _source=source)
