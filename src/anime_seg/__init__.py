# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""AnimeSeg - Anime Character Segmentation using DINOv2 + U-Net++"""

from .pipeline import AnimeSegPipeline
from .pretrained import AnimeSegNextPipeline
from .remove_bg.bg_remover_pipeline import BgRemover

__version__ = "0.4.1"

__all__ = ["AnimeSegPipeline", "AnimeSegNextPipeline", "BgRemover"]
