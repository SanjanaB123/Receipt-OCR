import torch
import cv2
import os
import numpy as np
import json
from models.crnn import CRNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_trained_model(checkpoint_path):
    """Load the trained model with proper character mapping"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Use the model's own character mappings
    char_to_idx = checkpoint['char_to_idx']
    idx_to_char = checkpoint['idx_to_char']
    
    print(f"✓ Loaded character mapping: {len(char_to_idx)} characters")
    print(f"Characters: {''.join(char_to_idx.keys())}")
    
    # Get model config
    config = checkpoint['model_config']
    
    # Create model
    model = CRNN(
        num_classes=config['num_classes'],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers']
    ).to(device)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, char_to_idx, idx_to_char

def preprocess_crop(crop):
    """Preprocess crop exactly like training"""
    # Convert to grayscale
    if len(crop.shape) == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    
    # Resize to fixed height, maintain aspect ratio
    height = 32
    h, w = crop.shape
    new_width = int(w * height / h)
    new_width = max(new_width, 32)
    new_width = min(new_width, 256)
    
    crop = cv2.resize(crop, (new_width, height))
    
    # Pad to fixed width
    target_width = 128
    if new_width < target_width:
        pad_width = target_width - new_width
        crop = cv2.copyMakeBorder(crop, 0, 0, 0, pad_width, cv2.BORDER_CONSTANT, value=255)
    elif new_width > target_width:
        crop = crop[:, :target_width]
    
    # Normalize
    crop = crop.astype(np.float32) / 255.0
    crop = torch.tensor(crop).unsqueeze(0).unsqueeze(0).to(device)
    
    return crop

def decode_ctc(pred_indices, idx_to_char):
    """CTC decoding exactly like training"""
    decoded = []
    prev = -1
    for idx in pred_indices:
        if idx != prev and idx != 0:
            decoded.append(idx_to_char.get(idx, ''))
        prev = idx
    return ''.join(decoded)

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

# Load trained model
print("Loading trained model...")
model, char_to_idx, idx_to_char = load_trained_model("experiments/checkpoints/best_model.pth")

# Test on images
img_dir = "data/sroie/test/img"
box_dir = "data/sroie/test/box"
output_dir = "inference_results"
os.makedirs(output_dir, exist_ok=True)

results = []
test_count = 0
success_count = 0

print("\n🔍 Testing on real images...")
print("=" * 50)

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
            
            # Preprocess
            crop_tensor = preprocess_crop(crop)
            
            # Predict
            with torch.no_grad():
                logits = model(crop_tensor)
                pred_indices = torch.argmax(logits, dim=2).squeeze(0).cpu().numpy()
                predicted_text = decode_ctc(pred_indices, idx_to_char)
            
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
            print(f" Error processing box {i}: {e}")

print(f"\n📊 INFERENCE RESULTS")
print("=" * 50)
print(f"Total boxes processed: {test_count}")
print(f"Successful predictions: {success_count}")
print(f"Success rate: {success_count/max(test_count,1)*100:.1f}%")

# Save results
with open(os.path.join(output_dir, "predictions.json"), 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Results saved to {output_dir}/predictions.json")

# Show sample predictions
print(f"\n📝 SAMPLE PREDICTIONS")
print("=" * 50)
for i, result in enumerate(results[:10]):
    pred = result['predicted']
    gt = result['ground_truth']
    match = "✓" if pred.strip() == gt.strip() else "✗"
    print(f"{match} Pred: '{pred}' | GT: '{gt}'")