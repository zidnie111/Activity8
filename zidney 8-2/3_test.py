"""
Step 3: Image Testing
=====================
Tests the trained YOLOv8 model on unseen images.

For each test image the script:
  - Detects objects present in the image
  - Draws bounding boxes around detected objects
  - Displays predicted class labels
  - Displays confidence scores
  - Saves annotated output images to the results/ folder
"""

import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from ultralytics import YOLO

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_PATH   = "runs/train/fish_detection/weights/best.pt"
TEST_DIR     = "dataset/test/images"   # folder with unseen test images
OUTPUT_DIR   = "results/detections"    # where annotated images are saved
CONF_THRESH  = 0.25                    # minimum confidence to show a detection
IOU_THRESH   = 0.45                    # NMS IoU threshold
IMG_SIZE     = 640
DEVICE       = "cpu"
# ───────────────────────────────────────────────────────────────────────────────

# Colour palette for bounding boxes (one colour per class, cycling if needed)
COLOURS = [
    (255,  56,  56), (255, 157,  51), ( 51, 255, 255), ( 51, 255,  51),
    (255,  51, 255), ( 51,  51, 255), (255, 255,  51), (128,   0, 255),
    (  0, 128, 255), (255,   0, 128),
]


def load_model(model_path: str) -> YOLO:
    """Load the trained YOLO model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'.\n"
            "Run 2_train.py first, or update MODEL_PATH to your best.pt file."
        )
    print(f"✅ Model loaded: {model_path}")
    model = YOLO(model_path)
    return model


def get_test_images(test_dir: str) -> list:
    """Collect all image paths from the test directory."""
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    images = []
    for ext in extensions:
        images.extend(glob.glob(os.path.join(test_dir, ext)))
        images.extend(glob.glob(os.path.join(test_dir, ext.upper())))
    images = sorted(set(images))

    if not images:
        raise FileNotFoundError(
            f"No images found in '{test_dir}'.\n"
            "Place test images there, or update TEST_DIR."
        )
    print(f"📷 Found {len(images)} test image(s) in '{test_dir}'")
    return images


def draw_detections(image: np.ndarray, result, class_names: list) -> np.ndarray:
    """
    Draw bounding boxes, class labels, and confidence scores on the image.
    Returns the annotated image (BGR numpy array).
    """
    annotated = image.copy()

    if result.boxes is None or len(result.boxes) == 0:
        return annotated

    for box in result.boxes:
        # Bounding box coordinates (xyxy format)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        # Class index, name, and confidence
        cls_id     = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        label      = class_names[cls_id] if cls_id < len(class_names) else f"cls{cls_id}"

        colour = COLOURS[cls_id % len(COLOURS)]   # BGR

        # Draw filled rectangle for label background
        text       = f"{label}  {confidence:.2f}"
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness  = 2
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)

        # Label background
        label_y = max(y1 - 5, th + 5)
        cv2.rectangle(annotated,
                      (x1, label_y - th - baseline - 4),
                      (x1 + tw + 4, label_y + baseline - 2),
                      colour, cv2.FILLED)

        # Label text (white)
        cv2.putText(annotated, text,
                    (x1 + 2, label_y - 2),
                    font, font_scale, (255, 255, 255), thickness,
                    cv2.LINE_AA)

    return annotated


def run_inference(model: YOLO, image_paths: list, output_dir: str):
    """Run detection on all test images and save annotated outputs."""
    os.makedirs(output_dir, exist_ok=True)
    class_names = model.names   # dict {0: 'fish', 1: 'shark', ...}

    print(f"\n🔍 Running inference on {len(image_paths)} image(s)...")
    print(f"   Confidence threshold : {CONF_THRESH}")
    print(f"   IoU threshold        : {IOU_THRESH}")
    print(f"   Output directory     : {output_dir}\n")

    all_results = []

    for idx, img_path in enumerate(image_paths, 1):
        # Read image
        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            print(f"  ⚠️  Could not read image: {img_path}")
            continue

        # Run YOLO inference
        results = model.predict(
            source    = img_path,
            conf      = CONF_THRESH,
            iou       = IOU_THRESH,
            imgsz     = IMG_SIZE,
            device    = DEVICE,
            verbose   = False,
        )
        result = results[0]

        # Draw detections
        annotated = draw_detections(image_bgr, result, class_names)

        # Save annotated image
        filename    = Path(img_path).stem
        output_path = os.path.join(output_dir, f"{filename}_detected.jpg")
        cv2.imwrite(output_path, annotated)

        # Collect detection summary
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id     = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                label      = class_names.get(cls_id, f"cls{cls_id}")
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append({
                    "class"     : label,
                    "confidence": confidence,
                    "bbox"      : (x1, y1, x2, y2),
                })

        all_results.append({
            "image"     : img_path,
            "output"    : output_path,
            "detections": detections,
        })

        # Print per-image summary
        print(f"  [{idx}/{len(image_paths)}] {Path(img_path).name}")
        if detections:
            for d in detections:
                print(f"       • {d['class']:<15} conf={d['confidence']:.2f}  "
                      f"bbox={d['bbox']}")
        else:
            print("       • No objects detected above threshold")

    return all_results


def visualise_results(all_results: list, max_display: int = 9):
    """Display a grid of annotated detection images using matplotlib."""
    display_items = all_results[:max_display]
    n = len(display_items)
    if n == 0:
        print("No results to display.")
        return

    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    fig.suptitle("Object Detection Results", fontsize=16, fontweight="bold")

    # Flatten axes for easy iteration
    if n == 1:
        axes = [axes]
    elif rows == 1:
        axes = list(axes)
    else:
        axes = [ax for row in axes for ax in row]

    for ax, item in zip(axes, display_items):
        img_bgr = cv2.imread(item["output"])
        if img_bgr is None:
            ax.axis("off")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(Path(item["image"]).name, fontsize=9)
        ax.axis("off")

        # Annotation count
        n_det = len(item["detections"])
        ax.set_xlabel(f"{n_det} detection(s)", fontsize=8)

    # Hide unused axes
    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    grid_path = "results/detection_grid.png"
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n📸 Detection grid saved: {grid_path}")


def print_summary(all_results: list):
    """Print an overall detection summary."""
    print("\n" + "=" * 60)
    print("  Detection Summary")
    print("=" * 60)

    total_images     = len(all_results)
    total_detections = sum(len(r["detections"]) for r in all_results)
    class_counts     = {}

    for r in all_results:
        for d in r["detections"]:
            class_counts[d["class"]] = class_counts.get(d["class"], 0) + 1

    print(f"  Images processed : {total_images}")
    print(f"  Total detections : {total_detections}")
    if class_counts:
        print("\n  Detections per class:")
        for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"    {cls:<20}: {count}")

    avg_conf_all = []
    for r in all_results:
        avg_conf_all.extend(d["confidence"] for d in r["detections"])
    if avg_conf_all:
        print(f"\n  Average confidence : {sum(avg_conf_all)/len(avg_conf_all):.4f}")
        print(f"  Min confidence     : {min(avg_conf_all):.4f}")
        print(f"  Max confidence     : {max(avg_conf_all):.4f}")


if __name__ == "__main__":
    model       = load_model(MODEL_PATH)
    image_paths = get_test_images(TEST_DIR)
    all_results = run_inference(model, image_paths, OUTPUT_DIR)
    visualise_results(all_results)
    print_summary(all_results)
    print(f"\n✅ All annotated images saved to: {os.path.abspath(OUTPUT_DIR)}")
