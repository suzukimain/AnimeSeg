# ---------------------------------------------------------------------------------------------
# Copyright (c) suzukimain. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.
# ---------------------------------------------------------------------------------------------

"""What 0.5.0 guarantees, checked without downloading weights."""
import json
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image
from torch import nn

import anime_seg.pipeline as pipeline
import anime_seg.pretrained as pretrained
import anime_seg.remove_bg.bg_remover_pipeline as bg_remover_pipeline
from anime_seg import AnimeSegNextPipeline, AnimeSegPipeline, BgRemover

V4 = "models/anime_seg_mask2former_v4.safetensors"
BG = "models/remove_bg/BgRemover.safetensors"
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
    assert pretrained.AnimeSegMask2FormerPipeline._filename_in_repo(str(config)) == V4


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hub: records what is requested and returns a file in tmp_path."""
    requests = []
    files = {"config.json": json.dumps({"models": MODELS})}

    def download(repo_id, filename, token=None):
        requests.append((repo_id, filename))
        path = tmp_path / filename.replace("/", "_")
        path.write_text(files.get(filename, ""), encoding="utf-8")
        return str(path)

    monkeypatch.setattr(pretrained, "hf_hub_download", download)
    monkeypatch.setattr(bg_remover_pipeline, "hf_hub_download", download)
    monkeypatch.setattr(pretrained, "_load_model", lambda path, num_labels: nn.Linear(1, 1))
    monkeypatch.setattr(BgRemover, "from_single_file", classmethod(lambda cls, path, device: cls(nn.Linear(1, 1), device)))
    return requests, files


def test_anime_seg_reads_config_json_and_loads_the_newest_mask2former(hub):
    requests, _ = hub
    AnimeSegPipeline.from_pretrained(device="cpu")
    AnimeSegPipeline.from_pretrained("suzukimain/AnimeSeg", device="cpu")
    assert requests == [("suzukimain/AnimeSeg", "config.json"), ("suzukimain/AnimeSeg", V4)] * 2


def test_next_requests_config_json_but_does_not_read_it(hub):
    requests, files = hub
    files["config.json"] = "not JSON"
    AnimeSegNextPipeline.from_pretrained(device="cpu")
    assert requests == [("suzukimain/AnimeSeg", "config.json"), ("suzukimain/AnimeSeg", pretrained.NEXT_FILENAME)]


def test_bg_remover_loads_in_full_precision(hub):
    requests, _ = hub
    remover = BgRemover.from_pretrained(device="cpu")
    assert requests == [("suzukimain/AnimeSeg", BG)]
    assert remover.mixed_precision is False


def test_bg_remover_keeps_batch_norm_in_full_precision(hub, monkeypatch):
    def load(cls, path, device):
        return cls(nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4)), device)

    monkeypatch.setattr(BgRemover, "from_single_file", classmethod(load))
    convolution, batch_norm = BgRemover.from_pretrained(device="cpu", dtype=torch.float16).model
    assert convolution.weight.dtype == torch.float16
    assert batch_norm.running_var.dtype == torch.float32


def test_a_pipeline_segments_an_image(hub, monkeypatch):
    # Also fails if torch and numpy cannot work together.
    def predict(self, pixel_values):
        scores = torch.zeros(1, len(self.classes), 4, 4)
        scores[:, 1] = 1
        return scores, None

    monkeypatch.setattr(pretrained.AnimeSegNextPipeline, "_predict", predict)
    result = AnimeSegNextPipeline.from_pretrained(device="cpu")(Image.new("RGB", (6, 5)))
    assert result.color_map.size == (6, 5)
    assert (result.segmentation_map == 1).all()


@pytest.mark.parametrize("cls", [AnimeSegPipeline, AnimeSegNextPipeline, BgRemover])
def test_a_local_file_needs_no_hub(hub, tmp_path, cls):
    requests, _ = hub
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"")
    cls.from_pretrained(str(weights), device="cpu")
    assert requests == []


@pytest.mark.parametrize("cls", [AnimeSegPipeline, AnimeSegNextPipeline, BgRemover])
def test_hub_errors_are_passed_on(monkeypatch, cls):
    error = OSError("from the Hub")
    monkeypatch.setattr(pretrained, "hf_hub_download", MagicMock(side_effect=error))
    monkeypatch.setattr(bg_remover_pipeline, "hf_hub_download", MagicMock(side_effect=error))
    with pytest.raises(OSError) as raised:
        cls.from_pretrained("no/such-repo")
    assert raised.value is error


@pytest.mark.parametrize("cls", [AnimeSegPipeline, AnimeSegNextPipeline, BgRemover])
def test_other_arguments_are_rejected(cls):
    with pytest.raises(TypeError):
        cls.from_pretrained(filename=V4)


@pytest.mark.parametrize("name", ["from_mask2former", "from_dinoV2", "from_bg_remover"])
def test_entry_points_of_0_4_1_warn(monkeypatch, name):
    monkeypatch.setattr(pipeline, "Mask2FormerAnimeSegPipeline", MagicMock())
    monkeypatch.setattr(pipeline, "DinoV2AnimeSegPipeline", MagicMock())
    monkeypatch.setattr(pipeline, "BgRemover", MagicMock())
    monkeypatch.setattr(pipeline, "hf_hub_download", MagicMock())
    with pytest.warns(FutureWarning, match=name):
        getattr(AnimeSegPipeline, name)()
