# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------
#
# The preprocessing and inference steps in `AnimeSegImageSegmentationPipeline` are adapted from `get_mask` in
# https://github.com/SkyTNT/anime-segmentation/blob/main/inference.py
# Modifications: rewritten as a transformers pipeline; changed the default input size and AMP handling; added
# input checks, checkpoint loading, mask and overlay output, and background compositing.
# See THIRD_PARTY_NOTICES.md in the project root.

"""The pipelines. Each one inherits from ``transformers.Pipeline``."""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import Pipeline

from .deprecated.dinoV2.dinoV2_pipeline import DinoV2AnimeSegPipeline
from .deprecated.mask2former.mask2former_pipeline import Mask2FormerAnimeSegPipeline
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


def _preprocess(image: Union[str, Path, Image.Image]) -> dict:
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    source = image.convert("RGB")
    x = np.array(source.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    return {"pixel_values": torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0), "source": source}


def _segment(class_logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Combine per-query classes and masks into a BxHxW map of class IDs."""
    return torch.einsum("bqc,bqhw->bchw", class_logits.softmax(dim=-1)[..., :-1], masks).argmax(dim=1)


def _to_output(outputs: dict, classes: Dict[str, Tuple[int, int, int]]) -> AnimeSegOutput:
    source, depth = outputs["source"], outputs.get("depth")
    segmentation = outputs["segmentation"][0].numpy().astype(np.int32)
    palette = np.array(list(classes.values()), dtype=np.uint8)
    if depth is not None:
        depth = _resize(depth.float(), source.size[::-1])[0, 0].numpy()
    return AnimeSegOutput(
        # Resize with PIL: the "nearest" of torch and OpenCV picks different pixels.
        segmentation_map=np.array(Image.fromarray(segmentation).resize(source.size, Image.NEAREST)),
        color_map=Image.fromarray(palette[segmentation]).resize(source.size, Image.NEAREST),
        class_names=list(classes),
        id_to_color=dict(enumerate(classes.values())),
        source_image=source,
        depth=depth,
    )


class AnimeSegPipeline(Pipeline):
    """AnimeSeg: 12 classes::

        pipe = AnimeSegPipeline.from_pretrained()
        result = pipe("image.png")
        result.color_map.save("mask.png")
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
        model = load_mask2former(AnimeSegForUniversalSegmentation, path, len(ANIME_SEG_CLASSES), dtype)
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
        return _to_output(outputs, ANIME_SEG_CLASSES)

    @classmethod
    def from_dinoV2(
        cls,
        repo_id: str = "suzukimain/AnimeSeg",
        filename: str = "",
        token: Optional[str] = None,
        device: Optional[str] = None,
        config_name: str = "config.json",
        remove_bg: bool = False,
    ) -> DinoV2AnimeSegPipeline:
        warnings.warn(
            "from_dinoV2() is deprecated and will be removed in a future release. "
            "AnimeSegPipeline.from_pretrained() loads the current model, whose classes and output differ.",
            FutureWarning,
            stacklevel=2,
        )
        pipe = DinoV2AnimeSegPipeline(
            repo_id=repo_id,
            filename=filename,
            token=token,
            device=None,
            config_name=config_name,
            remove_bg=remove_bg,
        )
        if device is not None:
            pipe.to(device)
        return pipe

    @classmethod
    def from_mask2former(
        cls,
        repo_id: str = "suzukimain/AnimeSeg",
        filename: str = "",
        token: Optional[str] = None,
        device: Optional[str] = None,
        base_model: str = "facebook/mask2former-swin-base-ade-semantic",
        config_name: str = "config.json",
        remove_bg: bool = False,
    ) -> Mask2FormerAnimeSegPipeline:
        warnings.warn(
            "from_mask2former() is deprecated and will be removed in a future release. "
            "Use AnimeSegPipeline.from_pretrained() and read color_map from the result.",
            FutureWarning,
            stacklevel=2,
        )
        pipe = Mask2FormerAnimeSegPipeline(
            repo_id=repo_id,
            filename=filename,
            token=token,
            device=None,
            base_model=base_model,
            config_name=config_name,
            remove_bg=remove_bg,
        )
        if device is not None:
            pipe.to(device)
        return pipe

    @classmethod
    def from_bg_remover(
        cls,
        repo_id: str = "suzukimain/AnimeSeg",
        filename: str = "models/remove_bg/BgRemover.safetensors",
        token: Optional[str] = None,
        device: Optional[str] = None,
    ) -> BgRemover:
        warnings.warn(
            "from_bg_remover() is deprecated and will be removed in a future release. "
            "Use AnimeSegImageSegmentationPipeline.from_pretrained().",
            FutureWarning,
            stacklevel=2,
        )
        if filename and os.path.isfile(filename):
            ckpt_path = filename
        else:
            ckpt_path = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
        return BgRemover.from_pretrained(ckpt_path, device=device or "cpu")


class AnimeSegNextPipeline(Pipeline):
    """AnimeSeg-Next: 37 classes and depth::

        pipe = AnimeSegNextPipeline.from_pretrained()
        result = pipe("image.png")
        result.color_map.save("mask.png")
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
        """See :meth:`AnimeSegPipeline.from_pretrained` for the arguments."""
        path = _find_checkpoint(
            pretrained_model_name_or_path, NEXT_FILENAME, token=token, local_files_only=local_files_only
        )
        model = load_mask2former(AnimeSegNextForUniversalSegmentation, path, len(NEXT_CLASSES), dtype)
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
        return _to_output(outputs, NEXT_CLASSES)


class AnimeSegImageSegmentationPipeline(Pipeline):
    """Removes the background of an image::

        pipe = AnimeSegImageSegmentationPipeline.from_pretrained()
        pipe("image.png").save("output.png")

    Arguments of a call:
        s: Size of the model input.
        use_amp: Mixed precision on CUDA. Faster, but less exact.
        return_type: ``"pil"`` or ``"numpy"``.
        bg_color: RGB color of the new background.
        return_mask: Return the mask instead of the image.
        output_overlay: Return the mask (60%) over the image.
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
    ) -> AnimeSegImageSegmentationPipeline:
        """See :meth:`AnimeSegPipeline.from_pretrained` for the arguments."""
        path = _find_checkpoint(
            pretrained_model_name_or_path, ISNET_FILENAME, token=token, local_files_only=local_files_only
        )
        return cls(load_isnet(path, dtype), device=device)

    def _sanitize_parameters(
        self, s=None, use_amp=None, return_type=None, bg_color=None, return_mask=None, output_overlay=None
    ):
        def given(**parameters):
            return {name: value for name, value in parameters.items() if value is not None}

        return (
            given(s=s),
            given(use_amp=use_amp),
            given(return_type=return_type, bg_color=bg_color, return_mask=return_mask, output_overlay=output_overlay),
        )

    # Adapted from https://github.com/SkyTNT/anime-segmentation/blob/main/inference.py (get_mask)
    def preprocess(self, image, s=1024):
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        elif not isinstance(image, Image.Image):
            raise ValueError(f"Input must be a PIL Image or a file path: {type(image)}")
        source = np.array(image.convert("RGB"))
        h0, w0 = source.shape[:2]
        h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
        top, left = (s - h) // 2, (s - w) // 2
        x = np.zeros([s, s, 3], dtype=np.float32)
        x[top:top + h, left:left + w] = cv2.resize((source / 255.0).astype(np.float32), (w, h))
        box = (top, top + h, left, left + w)
        return {"pixel_values": torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0), "source": source, "box": box}

    def _forward(self, inputs, use_amp=False):
        with torch.autocast("cuda", enabled=use_amp and self.device.type == "cuda"):
            mask = self.model(inputs["pixel_values"].to(self.dtype)).logits.sigmoid()
        return {"mask": mask.float(), "source": inputs["source"], "box": inputs["box"]}

    def postprocess(
        self, outputs, return_type="pil", bg_color=(255, 255, 255), return_mask=False, output_overlay=False
    ):
        source = outputs["source"]
        top, bottom, left, right = outputs["box"]
        mask = outputs["mask"][0, 0].numpy()[top:bottom, left:right]
        mask = cv2.resize(mask, source.shape[1::-1])[:, :, np.newaxis]

        if return_mask:
            return Image.fromarray((mask[:, :, 0] * 255).astype(np.uint8)) if return_type == "pil" else mask
        if output_overlay:
            gray = Image.fromarray((mask[:, :, 0] * 255).astype(np.uint8)).convert("RGB")
            result = Image.blend(Image.fromarray(source), gray, 0.6)
        else:
            result = Image.fromarray((mask * source + (1 - mask) * np.array(bg_color)).astype(np.uint8))
        return result if return_type == "pil" else np.array(result)


class BgRemover(AnimeSegImageSegmentationPipeline):
    """Deprecated name of :class:`AnimeSegImageSegmentationPipeline`."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "BgRemover is deprecated and will be removed in a future release. "
            "Use AnimeSegImageSegmentationPipeline.",
            FutureWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)

    @classmethod
    def from_single_file(cls, ckpt_path=None, device=None):
        return cls.from_pretrained(ckpt_path, device=device)

    def to(self, device):
        self.device = torch.device(device)
        self.model.to(self.device)
        return self
