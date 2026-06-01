"""
Step 1: Dataset Download
========================
Downloads a pre-annotated fish detection dataset from Roboflow Universe.
The dataset is already formatted for YOLO (images + label .txt files + data.yaml).

Dataset used: Fish Detection Dataset (Roboflow Universe)
Link: https://universe.roboflow.com/roboflow-100/aquarium-qlnqy

You can swap this for any other dataset by changing the workspace/project/version below.
"""

import os
from roboflow import Roboflow

# ── Configuration ──────────────────────────────────────────────────────────────
API_KEY      = "YOUR_ROBOFLOW_API_KEY"   # Replace with your free Roboflow API key
WORKSPACE    = "roboflow-100"
PROJECT      = "aquarium-qlnqy"
VERSION      = 1
EXPORT_FMT   = "yolov8"
DATASET_DIR  = "dataset"
# ───────────────────────────────────────────────────────────────────────────────


def download_dataset():
    """Download and export the dataset in YOLOv8 format."""
    print("=" * 60)
    print("  Downloading pre-annotated dataset from Roboflow Universe")
    print("=" * 60)

    rf      = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download(EXPORT_FMT, location=DATASET_DIR)

    print(f"\n✅ Dataset downloaded to: {os.path.abspath(DATASET_DIR)}")
    print(f"   Dataset name : {dataset.name}")
    print(f"   Version      : {dataset.version}")

    # Show folder structure
    for root, dirs, files in os.walk(DATASET_DIR):
        level  = root.replace(DATASET_DIR, "").count(os.sep)
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/")
        sub_indent = "  " * (level + 1)
        for f in files[:5]:          # show first 5 files per folder
            print(f"{sub_indent}{f}")
        if len(files) > 5:
            print(f"{sub_indent}... and {len(files) - 5} more files")

    return dataset


if __name__ == "__main__":
    # ── Alternative: use a local dataset ──────────────────────────────────────
    # If you already have a YOLO-formatted dataset, skip this script and point
    # DATA_YAML in 2_train.py directly to your data.yaml file.
    # ──────────────────────────────────────────────────────────────────────────

    if API_KEY == "YOUR_ROBOFLOW_API_KEY":
        print("⚠️  No API key set.")
        print("   1. Sign up free at https://roboflow.com")
        print("   2. Copy your API key from Settings → API")
        print("   3. Replace YOUR_ROBOFLOW_API_KEY in this file")
        print()
        print("   Alternatively, download any YOLO-format dataset manually from:")
        print("   • https://universe.roboflow.com")
        print("   • https://www.kaggle.com/datasets")
        print("   Then place it in the 'dataset/' folder and update DATA_YAML")
        print("   in 2_train.py to point to your data.yaml file.")
    else:
        download_dataset()
