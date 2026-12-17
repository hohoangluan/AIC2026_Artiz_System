from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from keyframe_pipeline import siglip
from keyframe_pipeline.__main__ import build_parser
from keyframe_pipeline.exceptions import OutputAlreadyExistsError
from keyframe_pipeline.io import load_siglip_result
from keyframe_pipeline.siglip import extract_siglip_from_dir


class FakeSiglipBackend:
    embedding_dim = 1152

    def encode_paths(self, paths: list[Path], batch_size: int) -> np.ndarray:
        rows = np.zeros((len(paths), self.embedding_dim), dtype=np.float32)
        for index, _ in enumerate(paths):
            rows[index, index] = 3.0
            rows[index, 100 + index] = 4.0
        return rows


@pytest.fixture(autouse=True)
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(siglip, "TransformersSiglipBackend", lambda **_: FakeSiglipBackend())


def _image(path: Path) -> None:
    Image.new("RGB", (2, 2), "white").save(path)


def test_siglip_serializes_normalized_embeddings_in_discovery_order(tmp_path: Path) -> None:
    frames = tmp_path / "K01_V001"
    frames.mkdir()
    _image(frames / "frame_10.jpg")
    _image(frames / "frame_2.jpg")
    _image(frames / "frame_1.jpg")

    result = extract_siglip_from_dir(
        frames, output_dir=tmp_path / "artifacts"
    )
    loaded = load_siglip_result(result.embedding_path, result.ids_path)

    assert loaded.keyframe_ids == ("frame_1", "frame_2", "frame_10")
    assert loaded.embeddings.shape == (3, 1152)
    assert loaded.embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(loaded.embeddings, axis=1), 1.0)
    assert np.isclose(loaded.embeddings[0, 0], 0.6)
    assert np.isclose(loaded.embeddings[0, 100], 0.8)


def test_siglip_refuses_existing_artifacts_without_overwrite(tmp_path: Path) -> None:
    frames = tmp_path / "K01_V001"
    frames.mkdir()
    _image(frames / "frame_1.jpg")
    output_dir = tmp_path / "artifacts"

    extract_siglip_from_dir(frames, output_dir=output_dir)
    with pytest.raises(OutputAlreadyExistsError):
        extract_siglip_from_dir(frames, output_dir=output_dir)
    assert extract_siglip_from_dir(
        frames, output_dir=output_dir, overwrite=True
    ).embedding_path.exists()


def test_cli_only_exposes_siglip_commands() -> None:
    parser = build_parser()
    command_action = next(
        action for action in parser._actions if action.dest == "command"
    )
    assert set(command_action.choices) == {"siglip-video", "siglip-dataset"}
