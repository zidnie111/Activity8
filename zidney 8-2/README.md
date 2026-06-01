# Object Detection with YOLOv8
### Activity — Computer Vision | Fish Detection

---

## Dataset
**Source:** [Aquarium Dataset — Roboflow Universe](https://universe.roboflow.com/roboflow-100/aquarium-qlnqy)  
**Format:** YOLOv8 (images + `.txt` label files + `data.yaml`)  
**Splits:** train / valid / test

> You can swap this for any other YOLO-format dataset (fruit, vehicle, helmet, etc.)
> by updating `DATA_YAML` in `2_train.py` and `4_evaluate.py`.

---

## Project Structure

```
.
├── 1_download_dataset.py   # Download pre-annotated dataset from Roboflow
├── 2_train.py              # Train YOLOv8 on the dataset
├── 3_test.py               # Run inference on test images
├── 4_evaluate.py           # Evaluate metrics + answer discussion questions
├── 5_webcam_demo.py        # (Bonus) Real-time webcam detection
├── requirements.txt        # Python dependencies
├── dataset/                # Downloaded dataset (auto-created)
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
└── results/
    ├── detections/         # Annotated output images
    └── evaluation/         # Metrics JSON + bar chart
```

---

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

---

## How to Run

### Step 1 — Download Dataset
```bash
python 1_download_dataset.py
```
> Get a free API key at https://roboflow.com → Settings → API  
> Replace `YOUR_ROBOFLOW_API_KEY` in the script.

### Step 2 — Train the Model
```bash
python 2_train.py
```
- Uses `yolov8n.pt` (pretrained on COCO) as the starting point
- Fine-tunes via transfer learning on the fish dataset
- Saves best weights to `runs/train/fish_detection/weights/best.pt`
- Plots training/validation loss, precision, recall, mAP curves

### Step 3 — Test on Images
```bash
python 3_test.py
```
- Runs inference on all images in `dataset/test/images/`
- Saves annotated images (bounding boxes + labels + confidence) to `results/detections/`
- Displays a detection grid

### Step 4 — Evaluate & Discussion
```bash
python 4_evaluate.py
```
- Runs official YOLO validation on the test split
- Prints Precision, Recall, mAP@50, mAP@50-95
- Saves `results/evaluation/metrics.json` and a bar chart
- Prints answers to all 6 discussion questions

### Step 5 (Bonus) — Webcam Demo
```bash
python 5_webcam_demo.py
```
Press `q` to quit.

---

## Performance Metrics Explained

| Metric | Description |
|--------|-------------|
| **Precision** | Of all predicted detections, what fraction were correct? (TP / (TP+FP)) |
| **Recall** | Of all actual objects, what fraction were detected? (TP / (TP+FN)) |
| **mAP@50** | Mean Average Precision at IoU threshold 0.50 |
| **mAP@50-95** | mAP averaged over IoU thresholds 0.50–0.95 (stricter) |

---

## Model

| Setting | Value |
|---------|-------|
| Base model | `yolov8n.pt` (pretrained on COCO) |
| Training strategy | Transfer learning (fine-tuning) |
| Epochs | 50 |
| Image size | 640 × 640 |
| Optimizer | AdamW |

---

## References
- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com)
- [Roboflow Universe](https://universe.roboflow.com)
- [Aquarium Dataset](https://universe.roboflow.com/roboflow-100/aquarium-qlnqy)
