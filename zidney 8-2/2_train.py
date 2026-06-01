"""
Step 2: Model Training
======================
Trains a YOLOv8 object detection model using a pretrained base model
(yolov8n.pt) and fine-tunes it on the downloaded dataset via transfer learning.

Recorded metrics during training:
  - Training loss (box_loss, cls_loss, dfl_loss)
  - Validation loss
  - Precision
  - Recall
  - mAP50 and mAP50-95
"""

import os
import yaml
import shutil
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_YAML    = "dataset/data.yaml"   # path to your dataset's data.yaml
PRETRAINED   = "yolov8n.pt"          # pretrained model: yolov8n/s/m/l/x.pt
EPOCHS       = 50                    # number of training epochs
IMG_SIZE     = 640                   # input image size (pixels)
BATCH_SIZE   = 16                    # batch size (-1 = auto)
PROJECT_NAME = "runs/train"          # output directory
RUN_NAME     = "fish_detection"      # name for this training run
DEVICE       = "cpu"                 # "cpu" or 0 (GPU index) or "mps" (Apple)
# ───────────────────────────────────────────────────────────────────────────────


def verify_dataset(yaml_path: str) -> dict:
    """Read and display dataset configuration."""
    print("\n📂 Dataset Configuration")
    print("-" * 40)
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    print(f"  Path   : {cfg.get('path', 'N/A')}")
    print(f"  Train  : {cfg.get('train', 'N/A')}")
    print(f"  Val    : {cfg.get('val', 'N/A')}")
    print(f"  Test   : {cfg.get('test', 'N/A')}")
    print(f"  Classes: {cfg.get('nc', 'N/A')}")
    print(f"  Names  : {cfg.get('names', 'N/A')}")
    return cfg


def train_model() -> YOLO:
    """Load pretrained model and fine-tune on the dataset."""
    print("\n" + "=" * 60)
    print("  YOLOv8 Object Detection — Training")
    print("=" * 60)

    # Verify dataset exists
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(
            f"data.yaml not found at '{DATA_YAML}'.\n"
            "Run 1_download_dataset.py first, or update DATA_YAML to point "
            "to your dataset's data.yaml file."
        )

    verify_dataset(DATA_YAML)

    # Load pretrained YOLOv8 model (downloads automatically on first run)
    print(f"\n🔄 Loading pretrained model: {PRETRAINED}")
    model = YOLO(PRETRAINED)

    print(f"\n🚀 Starting training for {EPOCHS} epochs...")
    print(f"   Image size : {IMG_SIZE}px")
    print(f"   Batch size : {BATCH_SIZE}")
    print(f"   Device     : {DEVICE}")
    print(f"   Output dir : {PROJECT_NAME}/{RUN_NAME}\n")

    # ── Train ──────────────────────────────────────────────────────────────────
    results = model.train(
        data      = DATA_YAML,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH_SIZE,
        device    = DEVICE,
        project   = PROJECT_NAME,
        name      = RUN_NAME,
        pretrained= True,          # use pretrained weights (transfer learning)
        optimizer = "AdamW",
        lr0       = 0.001,
        patience  = 15,            # early stopping patience
        save      = True,
        plots     = True,          # save training plots automatically
        verbose   = True,
    )

    print("\n✅ Training complete!")
    return model, results


def display_training_results(run_dir: str):
    """Display and save training metric plots."""
    run_path = Path(run_dir)

    print(f"\n📊 Training Results — saved in: {run_path}")
    print("-" * 40)

    # ── Print metrics from results.csv ────────────────────────────────────────
    csv_path = run_path / "results.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()   # remove whitespace from headers

        print("\nFinal epoch metrics:")
        last = df.iloc[-1]

        metric_map = {
            "train/box_loss"  : "Train Box Loss",
            "train/cls_loss"  : "Train Class Loss",
            "train/dfl_loss"  : "Train DFL Loss",
            "val/box_loss"    : "Val Box Loss",
            "val/cls_loss"    : "Val Class Loss",
            "metrics/precision(B)": "Precision",
            "metrics/recall(B)"   : "Recall",
            "metrics/mAP50(B)"    : "mAP@50",
            "metrics/mAP50-95(B)" : "mAP@50-95",
        }

        for col, label in metric_map.items():
            if col in df.columns:
                print(f"  {label:<20}: {last[col]:.4f}")

        # ── Plot training curves ───────────────────────────────────────────────
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        fig.suptitle("YOLOv8 Training Metrics", fontsize=14, fontweight="bold")

        plots = [
            ("train/box_loss",        "val/box_loss",        "Box Loss"),
            ("train/cls_loss",        "val/cls_loss",        "Class Loss"),
            ("train/dfl_loss",        "val/dfl_loss",        "DFL Loss"),
            ("metrics/precision(B)",  None,                  "Precision"),
            ("metrics/recall(B)",     None,                  "Recall"),
            ("metrics/mAP50(B)",      "metrics/mAP50-95(B)", "mAP"),
        ]

        for ax, (train_col, val_col, title) in zip(axes.flat, plots):
            if train_col in df.columns:
                ax.plot(df["epoch"], df[train_col], label="Train", color="blue")
            if val_col and val_col in df.columns:
                ax.plot(df["epoch"], df[val_col], label="Val", color="orange",
                        linestyle="--")
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = run_path / "training_curves.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"\n  📈 Training curves saved: {out_path}")

    # ── Show confusion matrix and other auto-generated plots ──────────────────
    auto_plots = ["confusion_matrix.png", "PR_curve.png", "F1_curve.png",
                  "results.png"]
    for plot_file in auto_plots:
        p = run_path / plot_file
        if p.exists():
            img = mpimg.imread(str(p))
            plt.figure(figsize=(10, 6))
            plt.imshow(img)
            plt.axis("off")
            plt.title(plot_file.replace(".png", "").replace("_", " ").title())
            plt.tight_layout()
            plt.show()
            print(f"  📊 Displayed: {plot_file}")


if __name__ == "__main__":
    model, results = train_model()

    # Locate the run output directory
    run_dir = Path(PROJECT_NAME) / RUN_NAME
    display_training_results(str(run_dir))

    # Save best model path for use in testing
    best_weights = run_dir / "weights" / "best.pt"
    print(f"\n🏆 Best model weights: {best_weights}")
    print("   Use this path in 3_test.py as MODEL_PATH")
