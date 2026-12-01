import zipfile
from collections import Counter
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

# MATCH IMAGES WITH ANNOTATIONS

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
print("Images without annotations:", len(image_stems - annotation_stems))
print("Annotations without images:", len(annotation_stems - image_stems))

# CLASS DISTRIBUTION (0 = apple, 1 = tree polygon)

class_counts = Counter()

for file in annotation_files:
    for line in file.read_text().splitlines():
        values = line.split()
        if values:
            class_counts[int(values[0])] += 1

for class_id, count in sorted(class_counts.items()):
    print("Class", class_id, ":", count, "annotations")

print("Total annotated objects:", sum(class_counts.values()))

# READ APPLE BOXES FROM ONE IMAGE

sample_annotation = sorted(
    p for p in annotation_files if p.stem in image_stems
)[0]

sample_image = next(
    p for p in image_files if p.stem == sample_annotation.stem
)

image = Image.open(sample_image).convert("RGB")
image_width, image_height = image.size

print("Selected image:", sample_image.name)
print("Image dimensions:", image.size)

apple_boxes = []

for line in sample_annotation.read_text().splitlines():
    values = list(map(float, line.split()))
    if int(values[0]) == 0:
        apple_boxes.append(values[1:5])

print("Apple bounding boxes:", len(apple_boxes))
print("First 3 apple boxes:")
for box in apple_boxes[:3]:
    print(box)

# CONVERT NORMALISED CENTRE BOXES TO PIXEL CORNERS

apple_boxes_pixels = []

for cx, cy, w, h in apple_boxes:
    cx *= image_width
    cy *= image_height
    w *= image_width
    h *= image_height
    apple_boxes_pixels.append([
        cx - w / 2,
        cy - h / 2,
        cx + w / 2,
        cy + h / 2
    ])

apple_boxes_pixels = np.array(apple_boxes_pixels)

print("Total apple boxes:", len(apple_boxes_pixels))
print("First 5 pixel boxes:")
for box in apple_boxes_pixels[:5]:
    print(np.round(box, 2))

# PLOT GROUND TRUTH

fig, ax = plt.subplots(figsize=(12, 16))
ax.imshow(image)

for box in apple_boxes_pixels:
    x1, y1, x2, y2 = box
    ax.add_patch(patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=1.5,
        edgecolor="lime",
        facecolor="none"
    ))

ax.set_title(
    f"Ground Truth Apple Boxes ({len(apple_boxes_pixels)})"
)
ax.axis("off")
plt.savefig("day13_ground_truth.png")
plt.show()

# SIMULATED PREDICTIONS

selected_boxes = apple_boxes_pixels[:6].copy()
predicted_boxes = selected_boxes[:4].copy()

for index, shift in [(1, 0.1), (2, 0.6)]:
    box = selected_boxes[index]
    width = box[2] - box[0]
    height = box[3] - box[1]
    predicted_boxes[index][0] += shift * width
    predicted_boxes[index][1] += shift * height
    predicted_boxes[index][2] += shift * width
    predicted_boxes[index][3] += shift * height

predicted_boxes[3] += 500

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


ground_truth = torch.tensor(
    selected_boxes[:4], dtype=torch.float32
)

predictions = torch.tensor(
    predicted_boxes, dtype=torch.float32
)

IOU_THRESHOLD = 0.5

for i in range(len(ground_truth)):
    score = calculate_iou(
        ground_truth[i], predictions[i]
    ).item()

    result = "MATCH" if score >= IOU_THRESHOLD else "NO MATCH"

    print(
        f"Apple {i+1}: IoU = {score:.4f} | {result}"
    )

# PLOT GROUND TRUTH VS PREDICTIONS

fig, ax = plt.subplots(figsize=(12, 16))
ax.imshow(image)

for i in range(4):
    x1, y1, x2, y2 = ground_truth[i].numpy()

    ax.add_patch(patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor="lime",
        facecolor="none"
    ))

    px1, py1, px2, py2 = predictions[i].numpy()

    ax.add_patch(patches.Rectangle(
        (px1, py1),
        px2 - px1,
        py2 - py1,
        linewidth=2,
        edgecolor="red",
        facecolor="none"
    ))

    ax.text(
        x1, y1 - 10, f"Apple {i+1}",
        color="yellow",
        fontsize=9,
        backgroundcolor="black"
    )

ax.set_title("Ground Truth (Green) vs Predictions (Red)")
ax.axis("off")
plt.savefig("day13_iou_comparison.png")
plt.show()

# HOW IoU FALLS AS THE BOX SHIFTS

box = selected_boxes[0].copy()

for shift_percentage in [0.1, 0.2, 0.3, 0.5]:
    width = box[2] - box[0]
    height = box[3] - box[1]

    custom_prediction = box.copy()
    custom_prediction[0] += shift_percentage * width
    custom_prediction[1] += shift_percentage * height
    custom_prediction[2] += shift_percentage * width
    custom_prediction[3] += shift_percentage * height

    score = calculate_iou(
        torch.tensor(box, dtype=torch.float32),
        torch.tensor(custom_prediction, dtype=torch.float32)
    )

    print(
        f"Shift {shift_percentage * 100:.0f}%: "
        f"IoU = {score.item():.4f}"
    )
