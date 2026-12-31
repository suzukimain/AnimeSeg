# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""``BgRemover`` of 0.4.x: runs the current pipeline and turns its result into what 0.4.x returned."""
import warnings

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import PreTrainedConfig


class BgRemover:
    def __init__(self, model, device="cuda"):
        # Here, because `anime_seg.remove_bg` exports this class and `modeling` imports `anime_seg.remove_bg`.
        from ..modeling import ISNetForImageSegmentation
        from ..pipeline import AnimeSegImageSegmentationPipeline

        warnings.warn(
            "BgRemover is deprecated and will be removed in a future release. "
            "Use AnimeSegImageSegmentationPipeline, which returns an AnimeSegBackgroundRemovalOutput.",
            FutureWarning,
            stacklevel=2,
        )
        wrapper = ISNetForImageSegmentation(PreTrainedConfig())
        wrapper.net = model
        self.model = model
        self.device = device
        self.pipe = AnimeSegImageSegmentationPipeline(wrapper.eval(), device=device)

    @classmethod
    def from_single_file(cls, ckpt_path=None, device="cuda"):
        from ..modeling import load_isnet

        if ckpt_path is None:
            ckpt_path = hf_hub_download(repo_id="suzukimain/AnimeSeg", filename="models/remove_bg/BgRemover.safetensors")
        return cls(load_isnet(ckpt_path).net, device)

    def to(self, device):
        self.device = str(device)
        self.model.to(self.device)
        self.pipe.device = torch.device(self.device)
        return self

    def __call__(
        self,
        image,
        use_amp=True,
        s=1024,
        return_type="pil",
        bg_color=(255, 255, 255),
        return_mask=False,
        output_overlay=False,
    ):
        self.pipe.input_size = s
        with torch.autocast("cuda", enabled=use_amp and self.device == "cuda"):
            result = self.pipe(image)
        mask, source = result.map[:, :, np.newaxis], result._source
        mask_image = Image.fromarray((result.map * 255).astype(np.uint8))

        if return_mask:
            return mask_image if return_type == "pil" else mask
        if output_overlay:
            output = Image.blend(source, mask_image.convert("RGB"), 0.6)
        else:
            output = Image.fromarray((mask * np.array(source) + (1 - mask) * np.array(bg_color)).astype(np.uint8))
        return output if return_type == "pil" else np.array(output)
