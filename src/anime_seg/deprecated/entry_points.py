# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""The ``from_*()`` methods of ``AnimeSegPipeline`` in 0.4.x."""
from __future__ import annotations

import os
import warnings
from typing import Optional

from huggingface_hub import hf_hub_download

from .bg_remover import BgRemover
from .dinoV2.dinoV2_pipeline import DinoV2AnimeSegPipeline
from .mask2former.mask2former_pipeline import Mask2FormerAnimeSegPipeline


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
        "Use AnimeSegPipeline.from_pretrained() and read image from the result.",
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
    return BgRemover.from_single_file(ckpt_path, device=device or "cpu")
