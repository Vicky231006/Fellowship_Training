import zipfile
from pathlib import Path

import numpy as np
import requests
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# DATASET (Zenodo apple orchard, YOLO format annotations)

BASE_DIR = Path("apple_detection")
DATA_DIR = BASE_DIR / "dataset"

if not any(DATA_DIR.rglob("*.txt")):
    RECORD_ID = "17552872"
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    record = requests.get(
        f"https://zenodo.org/api/records/{RECORD_ID}",
        timeout=60
    ).json()

    print("Dataset:", record["metadata"]["title"])

    for filename in ["images.zip", "annotation.zip"]:
        file_info = next(
            f for f in record["files"] if f["key"] == filename
        )

        archive_path = BASE_DIR / filename

        if not archive_path.exists():
            print("Downloading:", filename)
            with requests.get(
                file_info["links"]["self"],
                stream=True,
                timeout=120
            ) as response:
                response.raise_for_status()
                with open(archive_path, "wb") as f:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)

        print("Extracting:", filename)
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(DATA_DIR)

image_files = [
    p for p in DATA_DIR.rglob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    and not p.name.startswith("._")
]

annotation_files = [
    p for p in DATA_DIR.rglob("*.txt")
    if not p.name.startswith("._")
]

image_stems = {p.stem for p in image_files}
annotation_stems = {p.stem for p in annotation_files}

print("Images:", len(image_files))
print("Annotations:", len(annotation_files))
print("Matching pairs:", len(image_stems & annotation_stems))

# READ APPLE BOXES FROM ONE IMAGE

sample_name = sorted(image_stems & annotation_stems)[0]
image_path = next(
    p for p in image_files if p.stem == sample_name
)
annotation_path = next(
    p for p in annotation_files if p.stem == sample_name
)

image = Image.open(image_path).convert("RGB")
print("Selected image:", sample_name)
print("Image dimensions:", image.size)

apple_boxes = []

for line in annotation_path.read_text().splitlines():
    values = list(map(float, line.split()))
    if int(values[0]) == 0:
        cx, cy, w, h = values[1:5]
        apple_boxes.append([
            (cx - w / 2) * image.width,
            (cy - h / 2) * image.height,
            (cx + w / 2) * image.width,
            (cy + h / 2) * image.height
        ])

apple_boxes = np.array(apple_boxes, dtype=np.float32)
print("Total annotated apples:", len(apple_boxes))

# PICK THREE APPLES FAR APART

centers = np.column_stack((
    (apple_boxes[:, 0] + apple_boxes[:, 2]) / 2,
    (apple_boxes[:, 1] + apple_boxes[:, 3]) / 2
))

normalized_centers = centers / np.array(
    [image.width, image.height]
)

first_idx = np.argmin(
    np.linalg.norm(
        normalized_centers - np.array([0.5, 0.5]),
        axis=1
    )
)

selected_indices = [int(first_idx)]

while len(selected_indices) < 3:
    distances = np.linalg.norm(
        normalized_centers[:, None, :] -
        normalized_centers[selected_indices][None, :, :],
        axis=2
    )
    min_distances = distances.min(axis=1)
    min_distances[selected_indices] = -1
    selected_indices.append(int(np.argmax(min_distances)))

ground_truth_boxes = torch.tensor(
    apple_boxes[selected_indices],
    dtype=torch.float32
)

print("Selected annotation indices:", selected_indices)
print("Ground-truth boxes:")
print(ground_truth_boxes)

# IoU FUNCTION

def calculate_iou(box1, box2):
    x1 = torch.maximum(box1[0], box2[0])
    y1 = torch.maximum(box1[1], box2[1])
    x2 = torch.minimum(box1[2], box2[2])
    y2 = torch.minimum(box1[3], box2[3])

    inter_width = torch.clamp(x2 - x1, min=0)
    inter_height = torch.clamp(y2 - y1, min=0)
    intersection = inter_width * inter_height

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return torch.where(
        union > 0,
        intersection / union,
        torch.zeros_like(union)
    )


# SIMULATE NINE CANDIDATE DETECTIONS

confidence_values = [
    [0.96, 0.84, 0.77],
    [0.93, 0.86, 0.75],
    [0.98, 0.83, 0.72]
]

shifts = [
    (0.00, 0.00),
    (0.08, 0.05),
    (-0.10, -0.08)
]

predicted_boxes = []
scores = []

for i, gt in enumerate(ground_truth_boxes):
    x1, y1, x2, y2 = gt.tolist()
    width = x2 - x1
    height = y2 - y1

    for j, (dx, dy) in enumerate(shifts):
        shift_x = dx * width
        shift_y = dy * height

        predicted_boxes.append([
            x1 + shift_x,
            y1 + shift_y,
            x2 + shift_x,
            y2 + shift_y
        ])
        scores.append(confidence_values[i][j])

boxes = torch.tensor(predicted_boxes, dtype=torch.float32)
scores = torch.tensor(scores, dtype=torch.float32)

print("Candidate detections:", len(boxes))
print("Confidence scores:", scores.tolist())

# PLOT BEFORE NMS

def visualize_detections(image, boxes, scores, title, color):
    fig, ax = plt.subplots(figsize=(12, 16))
    ax.imshow(image)

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.tolist()

        ax.add_patch(patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor=color,
            facecolor="none"
        ))

        ax.text(
            x1,
            max(0, y1 - 8),
            f"{scores[i].item():.2f}",
            color="black",
            fontsize=8,
            backgroundcolor="yellow"
        )

    ax.set_title(title)
    ax.axis("off")
    return fig, ax


fig, ax = visualize_detections(
    image,
    boxes,
    scores,
    "Before NMS - 9 Candidate Detections",
    "red"
)
plt.savefig("day14_before_nms.png")
plt.show()

# NMS FROM SCRATCH

def nms(boxes, scores, thr=0.5):
    order = scores.argsort(descending=True).tolist()
    keep = []

    while order:
        i = order.pop(0)
        keep.append(i)

        remaining = []

        for j in order:
            overlap = calculate_iou(boxes[i], boxes[j])
            if overlap.item() < thr:
                remaining.append(j)

        order = remaining

    return keep


kept_indices = nms(boxes, scores, thr=0.5)
kept_boxes = boxes[kept_indices]
kept_scores = scores[kept_indices]

print("Before NMS:", len(boxes))
print("After NMS:", len(kept_boxes))
print("Selected detections:")

for i in kept_indices:
    print(
        f"Detection {i} | Confidence: {scores[i].item():.2f}"
    )

fig, ax = visualize_detections(
    image,
    kept_boxes,
    kept_scores,
    "After NMS - Final Detections",
    "lime"
)
plt.savefig("day14_after_nms.png")
plt.show()

# THRESHOLD SWEEP

for threshold in [0.1, 0.3, 0.5, 0.7, 0.9]:
    selected = nms(boxes, scores, thr=threshold)
    print(
        f"IoU threshold: {threshold:.1f} | "
        f"Remaining detections: {len(selected)}"
    )

fig, axes = plt.subplots(1, 3, figsize=(20, 9))

for ax, threshold in zip(axes, [0.1, 0.5, 0.9]):
    selected = nms(boxes, scores, thr=threshold)
    ax.imshow(image)

    for i in selected:
        x1, y1, x2, y2 = boxes[i].tolist()
        ax.add_patch(patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor="lime",
            facecolor="none"
        ))

    ax.set_title(
        f"IoU threshold: {threshold}\n"
        f"Remaining: {len(selected)}"
    )
    ax.axis("off")

plt.tight_layout()
plt.savefig("day14_thresholds.png")
plt.show()
