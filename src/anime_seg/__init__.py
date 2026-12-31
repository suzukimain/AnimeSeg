# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""AnimeSeg - Anime Character Segmentation using DINOv2 + U-Net++"""

from .modeling import (
    AnimeSegForUniversalSegmentation,
    AnimeSegNextForUniversalSegmentation,
    ISNetForImageSegmentation,
)
from .pipeline import (
    AnimeSegImageSegmentationPipeline,
    AnimeSegNextPipeline,
    AnimeSegPipeline,
    BgRemover,
)

__version__ = "0.4.2"

__all__ = [
    "AnimeSegForUniversalSegmentation",
    "AnimeSegNextForUniversalSegmentation",
    "ISNetForImageSegmentation",
    "AnimeSegPipeline",
    "AnimeSegNextPipeline",
    "AnimeSegImageSegmentationPipeline",
    "BgRemover",
]
