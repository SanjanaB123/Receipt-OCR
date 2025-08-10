import json
import cv2
import torch
import os
import numpy as np
from torchvision import transforms
from models.crnn import CRNN
from utils.dataset import char_to_idx, idx_to_char
from utils.postprocess import decode_ctc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Modify these paths ===
image_path = "data/sroie/test/img/X51005677336.jpg"  # 👈 your image path
input_json = "inference_results/X51008099041.json"  # 👈 your bbox json (with empty text)
output_json = "inference_results/filled_output.json"

# === Load CRNN Model ===
model = CRNN(num_classes=len(char_to_idx) + 1).to(device)
model.load_state_dict(torch.load("experiments/checkpoints/crnn_epoch3.pth", map_location=device))
model.eval()

transform = transforms.ToTensor()
image = cv2.imread(image_path)
assert image is not None, f"Image not found: {image_path}"

# === Load bounding boxes from JSON ===
with open(input_json, "r", encoding="utf-8") as f:
    data = json.load(f)

# === Process each bbox ===
for item in data:
    x1, y1, x2, y2 = item["bbox"]
    crop = image[y1:y2, x1:x2]

    try:
        crop = cv2.resize(crop, (128, 32))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        crop_tensor = transform(crop).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(crop_tensor)

        decoded = decode_ctc(output, idx_to_char)[0]
        item["text"] = decoded

    except Exception as e:
        print(f"Failed on bbox {item['bbox']}: {e}")
        item["text"] = ""

# === Save output JSON ===
os.makedirs("inference_results", exist_ok=True)
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

print(f"Structured output saved to {output_json}")
