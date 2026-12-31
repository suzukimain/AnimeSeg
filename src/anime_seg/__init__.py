# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""AnimeSeg - Anime Character Segmentation using DINOv2 + U-Net++"""

from .deprecated.bg_remover import BgRemover
from .modeling import (
    AnimeSegForUniversalSegmentation,
    AnimeSegNextForUniversalSegmentation,
    ISNetForImageSegmentation,
)
from .pipeline import (
    AnimeSegBackgroundRemovalOutput,
    AnimeSegImageSegmentationPipeline,
    AnimeSegNextOutput,
    AnimeSegNextPipeline,
    AnimeSegOutput,
    AnimeSegPipeline,
)

__version__ = "0.4.2"

__all__ = [
    "AnimeSegForUniversalSegmentation",
    "AnimeSegNextForUniversalSegmentation",
    "ISNetForImageSegmentation",
    "AnimeSegPipeline",
    "AnimeSegNextPipeline",
    "AnimeSegImageSegmentationPipeline",
    "AnimeSegOutput",
    "AnimeSegNextOutput",
    "AnimeSegBackgroundRemovalOutput",
    "BgRemover",
]
