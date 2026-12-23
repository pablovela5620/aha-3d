from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aha3d.colmap import convert
from aha3d.video_input.fixed_inputs import load_inputs


def test_metric_camera_bundle(tmp_path: Path) -> None:
    Image.new("RGB", (80, 60)).save(tmp_path / "test frame.png")
    (tmp_path / "cameras.txt").write_text("7 PINHOLE 80 60 40 42 39 29\n")
    (tmp_path / "images.txt").write_text(
        "# registered views\n3 0 0 0 1 1 2 -3 7 test frame.png\n\n"
    )
    out = tmp_path / "bundle"
    convert(tmp_path, tmp_path, out, 2)
    data = load_inputs(out / "observations.json", out / "cameras.json")
    np.testing.assert_allclose(data.pose(0)[:3, 3], [2, 4, 6])
    np.testing.assert_allclose(data.K(0)[1], [0, 42, 29])
    assert data.frames[0]["source_frame"] == 3
    with pytest.raises(FileExistsError):
        convert(tmp_path, tmp_path, out, 2)


def test_requires_undistorted_input(tmp_path: Path) -> None:
    (tmp_path / "cameras.txt").write_text("1 SIMPLE_RADIAL 80 60 40 39 29 0.01\n")
    with pytest.raises(ValueError, match="undistort"):
        convert(tmp_path, tmp_path, tmp_path / "bundle", 1)
