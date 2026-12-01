import subprocess
import sys
from collections import Counter
from pathlib import Path

import requests
import torch
import matplotlib.pyplot as plt
from PIL import Image

# INSTALL ULTRALYTICS

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "ultralytics"
])

import ultralytics
from ultralytics import YOLO

print("Ultralytics version:", ultralytics.__version__)

# CHECK THE DEVICE

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("GPU unavailable")

device = 0 if torch.cuda.is_available() else "cpu"

# DOWNLOAD A FARM IMAGE

IMAGE_PATH = Path("farm.jpg")

url = (
    "https://commons.wikimedia.org/wiki/Special:Redirect/file/"
    "Cattle_in_a_Pasture.jpg?width=1280"
)

response = requests.get(
    url,
    headers={"User-Agent": "Day15-YOLO-Learning/1.0"},
    timeout=60
)

response.raise_for_status()
IMAGE_PATH.write_bytes(response.content)

farm_image = Image.open(IMAGE_PATH).convert("RGB")

print("Image downloaded successfully.")
print("Dimensions:", farm_image.size)

# LOAD THE MODEL

model = YOLO("yolov8n.pt")

print("YOLOv8 Nano loaded successfully.")
print("Number of COCO classes:", len(model.names))

for class_id, class_name in model.names.items():
    if class_name in ["cow", "sheep", "truck", "horse", "bird"]:
        print(class_id, ":", class_name)

# RUN INFERENCE

results = model.predict(
    source=str(IMAGE_PATH),
    imgsz=640,
    conf=0.25,
    device=device,
    save=True,
    project="day15",
    name="farm_detection",
    exist_ok=True
)

print("Inference completed!")

# PLOT THE ANNOTATED IMAGE

result = results[0]

# Ultralytics plot() returns a BGR image

annotated_image = result.plot()
annotated_image = annotated_image[:, :, ::-1]

plt.figure(figsize=(14, 9))
plt.imshow(annotated_image)
plt.title("YOLOv8n: Object Detection")
plt.axis("off")
plt.savefig("day15_detections.png")
plt.show()

# INSPECT THE BOXES

boxes = result.boxes

print("Total detections:", len(boxes))

for i, box in enumerate(boxes):
    coordinates = box.xyxy[0].tolist()
    confidence = float(box.conf[0])
    class_id = int(box.cls[0])
    class_name = result.names[class_id]

    print("\nDetection", i + 1)
    print("Class:", class_name)
    print("Confidence:", round(confidence, 4))
    print("Bounding box:", coordinates)

# SUMMARY BY CLASS

detected_classes = [
    result.names[int(class_id)]
    for class_id in boxes.cls
]

class_counts = Counter(detected_classes)

print("Object detection summary:")

for class_name, count in class_counts.items():
    print(class_name, ":", count)

# CONFIDENCE THRESHOLD SWEEP

for threshold in [0.10, 0.25, 0.50, 0.75]:
    threshold_results = model.predict(
        source=str(IMAGE_PATH),
        conf=threshold,
        imgsz=640,
        device=device,
        verbose=False
    )

    count = len(threshold_results[0].boxes)

    print(
        f"Confidence threshold: {threshold:.2f} "
        f"| Detections: {count}"
    )
