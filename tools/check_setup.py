"""Check the pipeline and the local machine profile without starting agents."""

import subprocess
from pathlib import Path

from aha3d.io import read
from aha3d.oss_config import load_runtime

profile = Path("configs/runtime.local.json")
if not profile.is_file():
    raise SystemExit("Run aha3d init --non-interactive --blender PATH first")
for key in ("sam3", "pi3x"):
    if not read(profile).get(key):
        print(f"{key} disabled. Configure a local runtime and checkpoint to enable it.")
        if key == "sam3":
            print(
                "SAM 3 weights require approved access at https://huggingface.co/facebook/sam3"
            )
runtime = load_runtime(str(profile), Path.cwd(), check_exists=True)
subprocess.run(
    [
        runtime["python"],
        "-c",
        "import aha3d, cv2, embreex, imageio_ffmpeg, PIL, scipy, trimesh",
    ],
    check=True,
)
subprocess.run([runtime["blender"], "-b", "--version"], check=True)
for key, module in (("sam3", "sam3.model_builder"), ("pi3x", "pi3.models.pi3x")):
    spec = runtime.get(key)
    if spec:
        subprocess.run(
            [spec["python"], "-c", f"import {module}"], cwd=spec.get("repo"), check=True
        )
