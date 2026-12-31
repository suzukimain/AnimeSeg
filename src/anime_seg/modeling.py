# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""The models. Each one inherits from transformers and is loaded from a single .safetensors file."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import (
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
    PreTrainedConfig,
    PreTrainedModel,
    SwinConfig,
)
from transformers.modeling_outputs import SemanticSegmenterOutput

from .remove_bg.isnet import ISNetDIS

# Width of the first Swin layer (Base, Large) -> attention heads of each stage.
_SWIN_NUM_HEADS = {128: [4, 8, 16, 32], 192: [6, 12, 24, 48]}


class AnimeSegForUniversalSegmentation(Mask2FormerForUniversalSegmentation):
    """Mask2Former of transformers."""

    # Whether a checkpoint has these depends on the transformers version that saved it.
    # The first is computed by the model, the second is not used for inference.
    _depends_on_version = [r"relative_position_index$", r"encoder\.swin\.layernorm\."]
    _keys_to_ignore_on_load_missing = [r"^criterion\.", *_depends_on_version]  # criterion: the training loss
    _keys_to_ignore_on_load_unexpected = _depends_on_version


class AnimeSegNextForUniversalSegmentation(AnimeSegForUniversalSegmentation):
    """AnimeSeg plus a depth head."""

    def __init__(self, config: Mask2FormerConfig) -> None:
        super().__init__(config)
        hidden = 128
        net = nn.Sequential(
            nn.Conv2d(config.feature_size, hidden, 3, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )
        self.depth_head = nn.Sequential(OrderedDict(net=net))  # the checkpoint calls it depth_head.net

    def get_pixel_features(self, outputs) -> torch.Tensor:
        """The features that extra heads such as ``depth_head`` use, from the output of one forward pass."""
        return outputs.pixel_decoder_last_hidden_state


class ISNetForImageSegmentation(PreTrainedModel):
    """ISNetDIS as a transformers model."""

    config_class = PreTrainedConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config: PreTrainedConfig) -> None:
        super().__init__(config)
        self.net = ISNetDIS()
        self.post_init()

    def forward(self, pixel_values: torch.Tensor) -> SemanticSegmenterOutput:
        return SemanticSegmenterOutput(logits=self.net(pixel_values)[0][0])


def _load(model_class, path: str, config: PreTrainedConfig, state_dict: Dict[str, torch.Tensor]):
    # transformers also renames the parameters that its versions call differently.
    model, info = model_class.from_pretrained(None, config=config, state_dict=state_dict, output_loading_info=True)
    # It only warns about these: missing weights stay random and unexpected ones are dropped.
    for problem in ("missing_keys", "unexpected_keys"):
        if info[problem]:
            raise RuntimeError(f"{path}: {len(info[problem])} {problem}, e.g. {sorted(info[problem])[:3]}")
    return model


def load_mask2former(model_class, path: str, labels: List[str], dtype: Optional[torch.dtype] = None):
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
    config = Mask2FormerConfig(
        backbone_config=backbone_config,
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
    )
    return _load(model_class, path, config, state_dict).to(dtype=dtype or torch.float32)


def load_isnet(path: str, dtype: Optional[torch.dtype] = None) -> ISNetForImageSegmentation:
    state_dict = load_file(path)
    prefixes = ("net.", "module.net.", "module.", "model.", "")
    prefix = next((p for p in prefixes if p + "conv_in.weight" in state_dict), "")
    # The rest of the file is only used for training.
    state_dict = {"net." + k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    model = _load(ISNetForImageSegmentation, path, PreTrainedConfig(), state_dict)
    # Only the convolutions: the statistics of BatchNorm do not fit in float16.
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.to(dtype=dtype or torch.float32)
    return model
