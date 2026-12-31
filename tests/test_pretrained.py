# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""What 0.5.0 guarantees, checked without downloading weights."""
import dataclasses
import json
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import transformers
from PIL import Image
from safetensors.torch import save_file
from torch import nn

import anime_seg.deprecated.entry_points as entry_points
import anime_seg.pipeline as pipeline
from anime_seg import (
    AnimeSegBackgroundRemovalOutput,
    AnimeSegForUniversalSegmentation,
    AnimeSegImageSegmentationPipeline,
    AnimeSegNextForUniversalSegmentation,
    AnimeSegNextOutput,
    AnimeSegNextPipeline,
    AnimeSegOutput,
    AnimeSegPipeline,
    BgRemover,
    ISNetForImageSegmentation,
)
from anime_seg.modeling import load_isnet
from anime_seg.remove_bg import BgRemover as BgRemoverOfRemoveBg
from anime_seg.remove_bg import ISNetDIS

V4 = "models/anime_seg_mask2former_v4.safetensors"
ISNET = "models/remove_bg/BgRemover.safetensors"
MODELS = [
    {"FilePath": "models/anime_seg_dinov2_v2.safetensors", "Version": 2, "Architecture": "dinov2"},
    {"FilePath": "models/anime_seg_mask2former_v3.safetensors", "Version": 3, "Architecture": "mask2former"},
    {"FilePath": V4, "Version": 4, "Architecture": "mask2former"},
]


def newer(**changes):
    """An entry that would win over v4 if it counted."""
    entry = {"FilePath": "models/other.safetensors", "Version": 99, "Architecture": "mask2former", **changes}
    return {key: value for key, value in entry.items() if value != "<missing>"}


ROOT_KEYS = [
    {"defaults": {"mask2former": "models/other.safetensors"}},
    {"families": {"next": [newer()]}},
    {"format_version": 2},
    {"next": [newer()]},
    {"description": "text"},
    {"status": {"count": 3}},
    {"default": "models/other.safetensors"},
    {"unknown": None},
]
NOT_DICTS = [None, "", "models/other.safetensors", 99, 1.5, True, False, [], [newer()], ["a", None]]
OTHER_ARCHITECTURES = [
    newer(Architecture=name) for name in ("next", "dinov2", "anime_seg-next", "mask2former_large", "", None, 5)
]
MISSING_KEYS = [
    {},
    newer(Architecture="<missing>"),
    newer(Version="<missing>"),
    newer(FilePath="<missing>"),
    newer(Version="<missing>", FilePath="<missing>"),
    newer(Architecture="<missing>", FilePath="<missing>"),
    newer(Architecture="<missing>", Version="<missing>"),
]
PATTERNS = [(root, []) for root in ROOT_KEYS] + [({}, [item]) for item in NOT_DICTS + OTHER_ARCHITECTURES + MISSING_KEYS]


def test_there_are_32_patterns():
    assert len(PATTERNS) == 32


@pytest.mark.parametrize("root, items", PATTERNS)
def test_unknown_content_of_config_json_is_ignored(tmp_path, root, items):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**root, "models": items + MODELS + items}), encoding="utf-8")
    assert pipeline._newest_mask2former(str(config)) == V4


PIPELINES = [AnimeSegPipeline, AnimeSegNextPipeline, AnimeSegImageSegmentationPipeline]


class TinyModel(transformers.PreTrainedModel):
    config_class = transformers.PreTrainedConfig

    def __init__(self):
        super().__init__(transformers.PreTrainedConfig())
        self.layer = nn.Linear(1, 1)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hub: records what is requested and returns a file in tmp_path."""
    requests = []
    files = {"config.json": json.dumps({"models": MODELS})}

    def download(repo_id, filename, token=None, local_files_only=False):
        requests.append((repo_id, filename, local_files_only))
        path = tmp_path / filename.replace("/", "_")
        path.write_text(files.get(filename, ""), encoding="utf-8")
        return str(path)

    monkeypatch.setattr(pipeline, "hf_hub_download", download)
    monkeypatch.setattr(pipeline, "load_mask2former", lambda *args: TinyModel())
    monkeypatch.setattr(pipeline, "load_isnet", lambda *args: TinyModel())
    return requests, files


def test_every_class_inherits_from_transformers():
    assert issubclass(AnimeSegForUniversalSegmentation, transformers.Mask2FormerForUniversalSegmentation)
    assert issubclass(AnimeSegNextForUniversalSegmentation, AnimeSegForUniversalSegmentation)
    assert issubclass(ISNetForImageSegmentation, transformers.PreTrainedModel)
    assert all(issubclass(cls, transformers.Pipeline) for cls in PIPELINES)
    assert not issubclass(BgRemover, transformers.Pipeline)
    assert BgRemoverOfRemoveBg is BgRemover


@pytest.mark.parametrize("local_files_only", [False, True])
@pytest.mark.parametrize("cls, filename", zip(PIPELINES, [V4, pipeline.NEXT_FILENAME, ISNET]))
def test_config_json_is_requested_before_the_weights(hub, cls, filename, local_files_only):
    requests, _ = hub
    cls.from_pretrained(device="cpu", local_files_only=local_files_only)
    cls.from_pretrained("suzukimain/AnimeSeg", device="cpu", local_files_only=local_files_only)
    expected = [("suzukimain/AnimeSeg", name, local_files_only) for name in ("config.json", filename)]
    assert requests == expected * 2


@pytest.mark.parametrize("cls", PIPELINES[1:])
def test_only_anime_seg_reads_config_json(hub, cls):
    hub[1]["config.json"] = "not JSON"
    cls.from_pretrained(device="cpu")


@pytest.mark.parametrize("cls", PIPELINES)
def test_a_local_file_needs_no_hub(hub, tmp_path, cls):
    requests, _ = hub
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"")
    cls.from_pretrained(str(weights), device="cpu")
    assert requests == []


@pytest.mark.parametrize("cls", PIPELINES)
def test_hub_errors_are_passed_on(monkeypatch, cls):
    error = OSError("from the Hub")
    monkeypatch.setattr(pipeline, "hf_hub_download", MagicMock(side_effect=error))
    with pytest.raises(OSError) as raised:
        cls.from_pretrained("no/such-repo")
    assert raised.value is error


@pytest.mark.parametrize("cls", PIPELINES)
def test_other_arguments_are_rejected(hub, cls):
    with pytest.raises(TypeError):
        cls.from_pretrained(filename=V4)
    with pytest.raises(TypeError):
        cls.from_pretrained(device="cpu")(Image.new("RGB", (6, 5)), unknown=1)


def test_each_output_has_only_its_own_fields():
    def fields(cls):
        return [field.name for field in dataclasses.fields(cls)]

    assert fields(AnimeSegOutput) == fields(AnimeSegBackgroundRemovalOutput) == ["map", "_source"]
    assert fields(AnimeSegNextOutput) == ["map", "_source", "depth"]
    assert issubclass(AnimeSegNextOutput, AnimeSegOutput)
    assert not issubclass(AnimeSegBackgroundRemovalOutput, AnimeSegOutput)
    for cls in (AnimeSegOutput, AnimeSegNextOutput, AnimeSegBackgroundRemovalOutput):
        assert issubclass(cls, transformers.utils.ModelOutput)
        assert "_source" not in repr(cls(map=np.zeros((1, 1)), _source=Image.new("RGB", (1, 1))))


@pytest.mark.parametrize(
    "output, classes", [(AnimeSegOutput, pipeline.ANIME_SEG_CLASSES), (AnimeSegNextOutput, pipeline.NEXT_CLASSES)]
)
def test_images_are_made_from_the_map(output, classes):
    ids = np.arange(len(classes), dtype=np.int32)[np.newaxis]
    result = output(map=ids, _source=Image.new("RGB", (len(classes), 1), (100, 100, 100)))
    assert [result.image.getpixel((i, 0)) for i in range(len(classes))] == list(classes.values())
    assert result.overlay.getpixel((0, 0)) == pytest.approx((40, 40, 40), abs=1)
    assert result.image is result.image and result.overlay is result.overlay


def test_depth_image_is_brighter_where_it_is_closer():
    ids = np.int32([[1, 1, 1, 0]])
    depth = np.float32([[0.0, 0.5, 1.0, 0.0]])
    result = AnimeSegNextOutput(map=ids, _source=Image.new("RGB", (4, 1)), depth=depth)
    assert (result.depth_image.mode, result.depth_image.size) == ("L", (4, 1))
    assert np.array(result.depth_image).tolist() == [[255, 127, 0, 0]]  # the last one is background
    assert result.depth_image is result.depth_image
    assert not hasattr(AnimeSegOutput(map=ids), "depth_image")


@pytest.mark.parametrize("cls, output", [(AnimeSegPipeline, AnimeSegOutput), (AnimeSegNextPipeline, AnimeSegNextOutput)])
def test_a_pipeline_segments_images(hub, monkeypatch, cls, output):
    # Also fails if torch and numpy cannot work together.
    def forward(self, inputs):
        segmentation = torch.ones(len(inputs["pixel_values"]), 4, 4, dtype=torch.int64)
        return {"segmentation": segmentation, "depth": torch.ones(len(segmentation), 1, 4, 4), "source": inputs["source"]}

    monkeypatch.setattr(cls, "_forward", forward)
    pipe = cls.from_pretrained(device="cpu")
    images = [Image.new("RGB", size) for size in ((6, 5), (3, 8), (7, 7))]
    for results in ([pipe(image) for image in images], pipe(images)):
        assert all(type(result) is output for result in results)
        assert [result.image.size for result in results] == [(6, 5), (3, 8), (7, 7)]
        assert [result.overlay.size for result in results] == [(6, 5), (3, 8), (7, 7)]
        assert all((result.map == 1).all() for result in results)
        if output is AnimeSegNextOutput:
            assert [result.depth.shape for result in results] == [(5, 6), (8, 3), (7, 7)]


@pytest.fixture(scope="module")
def isnet_weights():
    return ISNetDIS().state_dict()


@pytest.mark.parametrize("prefix", ["", "net.", "module.", "model.", "module.net."])
def test_isnet_loads_every_supported_layout(tmp_path, isnet_weights, prefix):
    path = str(tmp_path / "isnet.safetensors")
    save_file({prefix + name: value for name, value in isnet_weights.items()}, path)
    model = load_isnet(path, torch.float16)
    assert not model.training
    assert torch.equal(model.net.conv_in.weight, isnet_weights["conv_in.weight"].half())
    assert model.net.stage1.rebnconvin.bn_s1.running_var.dtype == torch.float32


def test_isnet_with_missing_weights_is_rejected(tmp_path, isnet_weights):
    path = str(tmp_path / "isnet.safetensors")
    save_file({name: value for name, value in isnet_weights.items() if name != "side1.weight"}, path)
    with pytest.raises(RuntimeError, match="missing_keys"):
        load_isnet(path)


class HalfForeground(nn.Module):
    """In place of ISNetDIS: the left half of the input is foreground."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        logits = torch.full_like(x[:, :1], -20.0)
        logits[..., : x.shape[-1] // 2] = 20.0
        return [logits], []


@pytest.fixture
def remover():
    with pytest.warns(FutureWarning, match="AnimeSegImageSegmentationPipeline"):
        return BgRemover(HalfForeground(), device="cpu")


def test_the_background_pipeline_returns_an_output(remover):
    result = remover.pipe(Image.new("RGB", (8, 6), (10, 20, 30)))
    assert type(result) is AnimeSegBackgroundRemovalOutput
    assert (result.map.shape, result.map.dtype) == ((6, 8), np.float32)
    assert (result.image.mode, result.image.size) == ("RGBA", (8, 6))
    assert result.image.getpixel((0, 0)) == (10, 20, 30, 255)
    assert result.image.getpixel((7, 0)) == (10, 20, 30, 0)
    assert result.image is result.image


@pytest.mark.parametrize("cls", PIPELINES)
def test_only_images_and_paths_are_accepted(hub, cls):
    pipe = cls.from_pretrained(device="cpu")
    for wrong in (np.zeros((4, 4, 3), np.uint8), None, 5):
        with pytest.raises(ValueError, match="PIL Image or a file path"):
            pipe(wrong)


def test_bg_remover_returns_what_0_4_returned(remover):
    image = Image.new("RGB", (8, 6), (10, 20, 30))
    assert remover.device == "cpu" and remover.to("cpu") is remover
    result = remover(image)
    assert (result.mode, result.size, result.getpixel((7, 0))) == ("RGB", (8, 6), (255, 255, 255))
    assert remover(image=image, bg_color=(0, 255, 0)).getpixel((7, 0)) == (0, 255, 0)
    assert remover(image, False, 512, "numpy").shape == (6, 8, 3)
    assert remover(image, return_mask=True).mode == "L"
    assert remover(image, return_mask=True, return_type="numpy").shape == (6, 8, 1)
    assert remover(image, output_overlay=True).getpixel((7, 0)) == (4, 8, 12)


@pytest.mark.parametrize("arguments", [{}, {"architecture": "mask2former"}])
def test_the_constructor_of_0_4_is_removed(arguments):
    with pytest.raises(TypeError):
        AnimeSegPipeline(**arguments)


@pytest.mark.parametrize("name", ["from_mask2former", "from_dinoV2", "from_bg_remover"])
def test_entry_points_of_0_4_warn(monkeypatch, name):
    for used in ("Mask2FormerAnimeSegPipeline", "DinoV2AnimeSegPipeline", "BgRemover", "hf_hub_download"):
        monkeypatch.setattr(entry_points, used, MagicMock())
    with pytest.warns(FutureWarning, match=name):
        getattr(AnimeSegPipeline, name)()
