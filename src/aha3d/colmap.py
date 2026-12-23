"""Standalone prepared-bundle plugin for undistorted COLMAP text models."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from aha3d.io import write
from aha3d.reference_inputs import intrinsic, rigid


def convert(model: Path, photos: Path, out: Path, meters_per_unit: float) -> None:
    """Keep COLMAP image IDs as source frames and use ascending IDs as slot order."""
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("Expected positive meters per model unit")
    cameras = {}
    for line in (model / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, kind, w, h, *params = line.split()
        if kind == "SIMPLE_PINHOLE":
            params.insert(0, params[0])
        elif kind != "PINHOLE":
            raise ValueError(f"Please undistort {kind} images first")
        fx, fy, cx, cy = map(float, params)
        cameras[key] = (
            (int(w), int(h)),
            intrinsic([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]).tolist(),
        )

    views = {}
    size = None
    with (model / "images.txt").open() as lines:
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            index, qw, qx, qy, qz, tx, ty, tz, camera, name = line.strip().split(
                maxsplit=9
            )
            if next(lines, None) is None:
                raise ValueError("Missing COLMAP points row")
            frame = int(index)
            if frame in views or frame < 0:
                raise ValueError(f"Invalid image ID {frame}")
            path = (photos / name).resolve()
            if not path.is_relative_to(photos.resolve()):
                raise ValueError("Image outside photo directory")
            expected, k = cameras[camera]
            with Image.open(path) as image:
                if image.size != expected or size not in (None, expected):
                    raise ValueError(f"Inconsistent photo dimensions for {name}")
            size = expected
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix().T
            pose[:3, 3] = (
                -pose[:3, :3] @ np.array([tx, ty, tz], float) * meters_per_unit
            )
            views[frame] = (os.path.relpath(path, out), rigid(pose).tolist(), k)
    if not views:
        raise ValueError("No registered photos")
    frames, poses = [], []
    for slot, (frame, (path, pose, k)) in enumerate(sorted(views.items())):
        frames.append(
            dict(slot=slot, timeline_frame=slot + 1, source_frame=frame, path=path)
        )
        poses.append(
            dict(source_frame=frame, c2w=pose, intrinsics=k, intrinsics_source=k)
        )
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "observations.json",
        dict(source_kind="posed_rgb_sequence", size_wh=size, frames=frames),
    )
    write(
        out / "cameras.json",
        dict(
            calibration_mode="per_frame",
            units="m",
            processed_size_wh=size,
            world_transform=np.eye(4).tolist(),
            frames=poses,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--meters-per-unit", type=float, required=True)
    convert(**vars(parser.parse_args()))
