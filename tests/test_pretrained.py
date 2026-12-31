# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""What 0.5.0 guarantees, checked without downloading weights."""
import json
import warnings
from unittest.mock import MagicMock

import pytest
import torch
import transformers
from PIL import Image
from safetensors.torch import save_file
from torch import nn

import anime_seg.pipeline as pipeline
from anime_seg import (
    AnimeSegForUniversalSegmentation,
    AnimeSegImageSegmentationPipeline,
    AnimeSegNextForUniversalSegmentation,
    AnimeSegNextPipeline,
    AnimeSegPipeline,
    BgRemover,
    ISNetForImageSegmentation,
)
from anime_seg.modeling import load_isnet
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
    assert issubclass(BgRemover, AnimeSegImageSegmentationPipeline)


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


def test_a_pipeline_segments_images(hub, monkeypatch):
    # Also fails if torch and numpy cannot work together.
    def forward(self, inputs):
        segmentation = torch.ones(len(inputs["pixel_values"]), 4, 4, dtype=torch.int64)
        return {"segmentation": segmentation, "depth": torch.ones(len(segmentation), 1, 4, 4), "source": inputs["source"]}

    monkeypatch.setattr(AnimeSegNextPipeline, "_forward", forward)
    pipe = AnimeSegNextPipeline.from_pretrained(device="cpu")
    images = [Image.new("RGB", size) for size in ((6, 5), (3, 8), (7, 7))]
    for results in ([pipe(image) for image in images], pipe(images)):
        assert [result.color_map.size for result in results] == [(6, 5), (3, 8), (7, 7)]
        assert [result.depth.shape for result in results] == [(5, 6), (8, 3), (7, 7)]
        assert all((result.segmentation_map == 1).all() for result in results)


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


def test_bg_remover_is_a_deprecated_name(hub):
    with pytest.warns(FutureWarning, match="AnimeSegImageSegmentationPipeline"):
        remover = BgRemover.from_pretrained(device="cpu")
    with pytest.warns(FutureWarning):
        assert BgRemover.from_single_file(device="cpu").to("cpu").device == remover.device
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        AnimeSegImageSegmentationPipeline.from_pretrained(device="cpu")


@pytest.mark.parametrize("arguments", [{}, {"architecture": "mask2former"}])
def test_the_constructor_of_0_4_is_removed(arguments):
    with pytest.raises(TypeError):
        AnimeSegPipeline(**arguments)


@pytest.mark.parametrize("name", ["from_mask2former", "from_dinoV2", "from_bg_remover"])
def test_entry_points_of_0_4_warn(monkeypatch, name):
    monkeypatch.setattr(pipeline, "Mask2FormerAnimeSegPipeline", MagicMock())
    monkeypatch.setattr(pipeline, "DinoV2AnimeSegPipeline", MagicMock())
    monkeypatch.setattr(pipeline, "BgRemover", MagicMock())
    monkeypatch.setattr(pipeline, "hf_hub_download", MagicMock())
    with pytest.warns(FutureWarning, match=name):
        getattr(AnimeSegPipeline, name)()
