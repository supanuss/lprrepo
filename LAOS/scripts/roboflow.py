import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path = [path for path in sys.path if Path(path or ".").resolve() != SCRIPT_DIR]

from roboflow import Roboflow

API_KEY = "cjMZ4fYC4KVVOiGOsEFh"
WORKSPACE_ID = 'pchtnak'   # เช่นชื่อ workspace ใน URL app.roboflow.com/<workspace-id>/...
PROJECT_ID = "liceloas"
IMAGE_DIR = Path("/Users/supanus/license_plate/LAOS/crop_laos")

def main() -> None:
    rf = Roboflow(api_key=API_KEY)
    workspace = rf.workspace(WORKSPACE_ID)
    project = workspace.project(PROJECT_ID)

    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    uploaded = 0

    for image_path in sorted(IMAGE_DIR.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in exts:
            continue

        project.upload(
            image_path=str(image_path),
            split="train",
            batch_name="crop_laos",
            tag_names=["crop_laos"],
            num_retry_uploads=3,
        )
        uploaded += 1
        print("uploaded:", image_path.name)

    print(f"done: {uploaded} images")


if __name__ == "__main__":
    main()
