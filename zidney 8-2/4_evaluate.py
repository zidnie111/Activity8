"""
Step 4: Model Evaluation & Comparative Analysis
================================================
Runs the official YOLO validation loop on the test set and prints/plots:
  - Precision
  - Recall
  - mAP@50
  - mAP@50-95

Also answers the discussion questions required by the activity.
"""

import os
import json
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
from ultralytics import YOLO

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_PATH = "runs/train/fish_detection/weights/best.pt"
DATA_YAML  = "dataset/data.yaml"
IMG_SIZE   = 640
DEVICE     = "cpu"
OUTPUT_DIR = "results/evaluation"
# ───────────────────────────────────────────────────────────────────────────────


def evaluate_model():
    """Run YOLO validation and display performance metrics."""
    print("=" * 60)
    print("  YOLOv8 Model Evaluation")
    print("=" * 60)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at '{MODEL_PATH}'. Run 2_train.py first."
        )

    model   = YOLO(MODEL_PATH)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n🔄 Validating on test split of: {DATA_YAML}")
    metrics = model.val(
        data    = DATA_YAML,
        split   = "test",          # evaluate on the test set
        imgsz   = IMG_SIZE,
        device  = DEVICE,
        project = OUTPUT_DIR,
        name    = "val_results",
        verbose = True,
    )

    # ── Extract and display metrics ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Performance Metrics")
    print("=" * 60)

    precision = float(metrics.box.mp)          # mean precision
    recall    = float(metrics.box.mr)          # mean recall
    map50     = float(metrics.box.map50)       # mAP @ IoU=0.50
    map5095   = float(metrics.box.map)         # mAP @ IoU=0.50:0.95

    print(f"  Precision  (P)  : {precision:.4f}  ({precision*100:.2f}%)")
    print(f"  Recall     (R)  : {recall:.4f}  ({recall*100:.2f}%)")
    print(f"  mAP @ 0.50      : {map50:.4f}  ({map50*100:.2f}%)")
    print(f"  mAP @ 0.50:0.95 : {map5095:.4f}  ({map5095*100:.2f}%)")

    # Per-class metrics
    print("\n  Per-class metrics:")
    print(f"  {'Class':<20} {'Precision':>10} {'Recall':>10} {'mAP50':>10}")
    print("  " + "-" * 54)
    class_names = model.names
    for i, (p, r, ap50) in enumerate(
        zip(metrics.box.p, metrics.box.r, metrics.box.ap50)
    ):
        name = class_names.get(i, f"cls{i}")
        print(f"  {name:<20} {p:>10.4f} {r:>10.4f} {ap50:>10.4f}")

    # Save metrics to JSON
    metrics_dict = {
        "precision" : precision,
        "recall"    : recall,
        "mAP50"     : map50,
        "mAP50-95"  : map5095,
        "per_class" : {
            class_names.get(i, f"cls{i}"): {
                "precision": float(p),
                "recall"   : float(r),
                "mAP50"    : float(ap50),
            }
            for i, (p, r, ap50) in enumerate(
                zip(metrics.box.p, metrics.box.r, metrics.box.ap50)
            )
        },
    }
    json_path = os.path.join(OUTPUT_DIR, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"\n  💾 Metrics saved: {json_path}")

    # ── Bar chart of key metrics ───────────────────────────────────────────────
    labels = ["Precision", "Recall", "mAP@50", "mAP@50-95"]
    values = [precision, recall, map50, map5095]
    colours = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colours, edgecolor="black", width=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("YOLOv8 Object Detection — Performance Metrics", fontweight="bold")
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="0.5 baseline")

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontweight="bold")

    ax.legend()
    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "metrics_bar_chart.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  📊 Bar chart saved: {chart_path}")

    return metrics_dict


def print_discussion():
    """Print answers to the required discussion questions."""
    print("\n" + "=" * 60)
    print("  Comparative Analysis — Discussion Questions")
    print("=" * 60)

    qa = [
        (
            "1. What is object detection?",
            """Object detection is a computer vision task that identifies WHAT objects
   are present in an image and WHERE they are located. Unlike image
   classification (which assigns a single label to the whole image),
   object detection outputs both a class label and a bounding box for
   every detected object. This allows multiple objects of different
   classes to be found simultaneously in one image."""
        ),
        (
            "2. How does YOLO perform object detection?",
            """YOLO (You Only Look Once) divides the input image into an S×S grid.
   Each grid cell predicts B bounding boxes (with x, y, w, h, confidence)
   and C class probabilities in a single forward pass through a CNN.
   Because the entire image is processed once — rather than using a
   region-proposal step — YOLO is extremely fast and suitable for
   real-time detection. YOLOv8 further improves accuracy with an
   anchor-free head, a CSP backbone, and a decoupled detection head."""
        ),
        (
            "3. What is the role of a pre-annotated dataset?",
            """A pre-annotated dataset provides images that already have ground-truth
   bounding boxes and class labels. This eliminates the time-consuming
   manual labelling step, letting students focus on model training and
   evaluation. The annotations are used as supervision signals during
   training: the model learns to minimise the difference between its
   predicted boxes/classes and the ground-truth annotations."""
        ),
        (
            "4. What do Precision, Recall, and mAP measure?",
            """• Precision — of all detections the model made, what fraction were
     correct? High precision means few false positives.
     Formula: TP / (TP + FP)

   • Recall — of all actual objects in the images, what fraction did
     the model find? High recall means few missed detections.
     Formula: TP / (TP + FN)

   • mAP (Mean Average Precision) — the area under the Precision-Recall
     curve, averaged over all classes and IoU thresholds.
     mAP@50 uses IoU ≥ 0.50; mAP@50-95 averages over IoU 0.50–0.95
     in steps of 0.05, giving a stricter overall quality score."""
        ),
        (
            "5. What challenges were encountered during training?",
            """Common challenges include:
   • Class imbalance — some object classes have far fewer images,
     causing the model to under-detect minority classes.
   • Small objects — tiny objects are harder to detect because they
     occupy few pixels and may be missed at lower feature-map scales.
   • Overfitting — with small datasets the model may memorise training
     images and perform poorly on unseen data.
   • Hyperparameter tuning — learning rate, batch size, and augmentation
     settings all affect convergence and final accuracy.
   • Hardware constraints — training on CPU is slow; GPU acceleration
     (CUDA) is strongly recommended for larger datasets."""
        ),
        (
            "6. How can object detection performance be improved?",
            """Several strategies can boost performance:
   • Use more training data — collect and annotate additional images,
     especially for under-represented classes.
   • Data augmentation — apply flips, rotations, mosaic, colour jitter,
     and mixup to artificially expand the dataset.
   • Use a larger model — upgrade from yolov8n to yolov8s/m/l/x for
     higher capacity at the cost of speed.
   • Longer training — increase epochs and use early stopping to find
     the best checkpoint.
   • Hyperparameter optimisation — use Ultralytics' built-in tuning
     (model.tune()) to search for optimal learning rate, momentum, etc.
   • Transfer learning — always start from a pretrained model rather
     than training from scratch.
   • Improve annotation quality — ensure bounding boxes are tight and
     all instances are labelled consistently."""
        ),
    ]

    for question, answer in qa:
        print(f"\n{'─'*60}")
        print(f"  {question}")
        print(f"{'─'*60}")
        print(f"  {answer}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    metrics = evaluate_model()
    print_discussion()
    print("\n✅ Evaluation complete. Check the 'results/evaluation/' folder.")
