from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import cv2
import os
import json
import torch

# Load pretrained TrOCR model
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def parse_box_file(box_path):
    """Parse annotation file"""
    crops_and_texts = []
    if not os.path.exists(box_path):
        return crops_and_texts
        
    with open(box_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 9:
                coords = [int(float(x)) for x in parts[:8]]
                text = ','.join(parts[8:]).strip()
                
                if text and len(text) > 0:
                    x_coords = coords[::2]
                    y_coords = coords[1::2]
                    x1, y1 = min(x_coords), min(y_coords)
                    x2, y2 = max(x_coords), max(y_coords)
                    
                    crops_and_texts.append({
                        'bbox': (x1, y1, x2, y2),
                        'text': text
                    })
    return crops_and_texts

def predict_text(image_crop):
    """Predict text using TrOCR"""
    # Convert to PIL Image
    if isinstance(image_crop, np.ndarray):
        if len(image_crop.shape) == 3:
            image_crop = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_crop)
    else:
        image_pil = image_crop
    
    # Process with TrOCR
    pixel_values = processor(image_pil, return_tensors="pt").pixel_values.to(device)
    
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
    
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return generated_text

# Test on images
img_dir = "data/sroie/test/img"
box_dir = "data/sroie/test/box"
output_dir = "inference_results"
os.makedirs(output_dir, exist_ok=True)

results = []
test_count = 0
success_count = 0

print("🚀 Testing with TrOCR Pretrained Model")
print("=" * 50)

import numpy as np

for filename in sorted(os.listdir(img_dir))[:5]:  # Test first 5 images
    if not filename.endswith((".jpg", ".png")):
        continue

    print(f"\nProcessing: {filename}")
    
    img_path = os.path.join(img_dir, filename)
    box_path = os.path.join(box_dir, filename.replace(".jpg", ".txt").replace(".png", ".txt"))
    
    image = cv2.imread(img_path)
    if image is None:
        continue

    if not os.path.exists(box_path):
        continue

    crops_and_texts = parse_box_file(box_path)
    
    for i, item in enumerate(crops_and_texts):
        test_count += 1
        
        try:
            x1, y1, x2, y2 = item['bbox']
            ground_truth = item['text']
            
            # Extract crop
            crop = image[y1:y2, x1:x2]
            
            if crop.size == 0:
                continue
            
            # Predict with TrOCR
            predicted_text = predict_text(crop)
            
            # Count success
            if predicted_text.strip():
                success_count += 1
            
            print(f"  Box {i}: '{predicted_text}' (GT: '{ground_truth}')")
            
            results.append({
                "image": filename,
                "box_id": i,
                "bbox": [x1, y1, x2, y2],
                "predicted": predicted_text,
                "ground_truth": ground_truth
            })
            
        except Exception as e:
            print(f"  ❌ Error processing box {i}: {e}")

print(f"\n📊 TrOCR RESULTS")
print("=" * 50)
print(f"Total boxes processed: {test_count}")
print(f"Successful predictions: {success_count}")
print(f"Success rate: {success_count/max(test_count,1)*100:.1f}%")

# Save results
with open(os.path.join(output_dir, "trocr_predictions.json"), 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Results saved to {output_dir}/trocr_predictions.json")