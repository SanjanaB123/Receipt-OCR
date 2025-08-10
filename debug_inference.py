import torch
import cv2
import os
import numpy as np
from models.crnn import CRNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load checkpoint
checkpoint_path = "experiments/checkpoints/best_model.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)

print("🔍 DETAILED MODEL DEBUGGING")
print("=" * 50)

# Extract character mappings
char_to_idx = checkpoint['char_to_idx']
idx_to_char = checkpoint['idx_to_char']

print(f"Character mapping loaded: {len(char_to_idx)} characters")
print(f"Sample characters: {list(char_to_idx.keys())[:10]}")

# Load model
config = checkpoint['model_config']
model = CRNN(
    num_classes=config['num_classes'],
    hidden_size=config['hidden_size'],
    num_layers=config['num_layers']
).to(device)

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Model loaded with {config['num_classes']} classes")

# Test 1: Check with different types of input
print("\n🧪 TEST 1: DIFFERENT INPUT TYPES")
print("-" * 30)

test_inputs = [
    ("zeros", torch.zeros(1, 1, 32, 128)),
    ("ones", torch.ones(1, 1, 32, 128)),
    ("random", torch.randn(1, 1, 32, 128)),
    ("text-like", torch.ones(1, 1, 32, 128) * 0.5)  # Mid-gray
]

for name, test_input in test_inputs:
    test_input = test_input.to(device)
    
    with torch.no_grad():
        output = model(test_input)
        
        print(f"\n{name.upper()} INPUT:")
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min():.3f}, {output.max():.3f}]")
        
        # Get raw predictions
        pred_indices = torch.argmax(output, dim=2).cpu().numpy()[0]
        unique_preds = np.unique(pred_indices)
        
        print(f"  Unique predictions: {unique_preds}")
        print(f"  Most common prediction: {np.bincount(pred_indices).argmax()}")
        
        # Count non-blank predictions
        non_blank_count = np.sum(pred_indices != 0)
        print(f"  Non-blank predictions: {non_blank_count}/{len(pred_indices)}")
        
        # Try to decode
        if non_blank_count > 0:
            decoded_chars = []
            prev = -1
            for idx in pred_indices:
                if idx != prev and idx != 0:
                    char = idx_to_char.get(idx, f'UNK_{idx}')
                    decoded_chars.append(char)
                prev = idx
            
            decoded_text = ''.join(decoded_chars)
            print(f"  Decoded: '{decoded_text}'")
        else:
            print(f"  Decoded: '' (all blanks)")

# Test 2: Check with real image crop
print("\n🧪 TEST 2: REAL IMAGE CROP")
print("-" * 30)

# Load a real image
img_dir = "data/sroie/test/img"
box_dir = "data/sroie/test/box"

img_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
if img_files:
    filename = img_files[0]
    img_path = os.path.join(img_dir, filename)
    box_path = os.path.join(box_dir, filename.replace('.jpg', '.txt'))
    
    print(f"Testing with: {filename}")
    
    image = cv2.imread(img_path)
    
    # Parse first bounding box
    if os.path.exists(box_path):
        with open(box_path, 'r') as f:
            line = f.readline().strip()
            parts = line.split(',')
            if len(parts) >= 9:
                coords = [int(float(x)) for x in parts[:8]]
                ground_truth = ','.join(parts[8:]).strip()
                
                x_coords = coords[::2]
                y_coords = coords[1::2]
                x1, y1 = min(x_coords), min(y_coords)
                x2, y2 = max(x_coords), max(y_coords)
                
                print(f"Ground truth: '{ground_truth}'")
                print(f"Bounding box: ({x1}, {y1}) to ({x2}, {y2})")
                
                # Extract crop
                crop = image[y1:y2, x1:x2]
                print(f"Crop shape: {crop.shape}")
                
                # Save crop for visual inspection
                cv2.imwrite("debug_crop.png", crop)
                print("✓ Saved crop as debug_crop.png")
                
                # Preprocess step by step
                print("\nPreprocessing steps:")
                
                # Step 1: Grayscale
                if len(crop.shape) == 3:
                    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                else:
                    gray_crop = crop
                print(f"  1. Grayscale: {gray_crop.shape}, range [{gray_crop.min()}, {gray_crop.max()}]")
                
                # Step 2: Resize
                height = 32
                h, w = gray_crop.shape
                new_width = int(w * height / h)
                new_width = max(new_width, 32)
                new_width = min(new_width, 256)
                
                resized_crop = cv2.resize(gray_crop, (new_width, height))
                print(f"  2. Resized: {resized_crop.shape}")
                
                # Step 3: Pad
                target_width = 128
                if new_width < target_width:
                    pad_width = target_width - new_width
                    padded_crop = cv2.copyMakeBorder(resized_crop, 0, 0, 0, pad_width, cv2.BORDER_CONSTANT, value=255)
                elif new_width > target_width:
                    padded_crop = resized_crop[:, :target_width]
                else:
                    padded_crop = resized_crop
                
                print(f"  3. Padded: {padded_crop.shape}")
                
                # Step 4: Normalize
                normalized_crop = padded_crop.astype(np.float32) / 255.0
                print(f"  4. Normalized: range [{normalized_crop.min():.3f}, {normalized_crop.max():.3f}]")
                
                # Save preprocessed crop for inspection
                cv2.imwrite("debug_preprocessed.png", (normalized_crop * 255).astype(np.uint8))
                print("✓ Saved preprocessed crop as debug_preprocessed.png")
                
                # Convert to tensor
                crop_tensor = torch.tensor(normalized_crop).unsqueeze(0).unsqueeze(0).to(device)
                print(f"  5. Tensor: {crop_tensor.shape}")
                
                # Model prediction
                with torch.no_grad():
                    output = model(crop_tensor)
                    print(f"\nModel output: {output.shape}")
                    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
                    
                    # Check output probabilities
                    probabilities = torch.softmax(output, dim=2)
                    max_probs = torch.max(probabilities, dim=2)[0].cpu().numpy()[0]
                    print(f"Max probabilities: [{max_probs.min():.3f}, {max_probs.max():.3f}]")
                    
                    # Get predictions
                    pred_indices = torch.argmax(output, dim=2).cpu().numpy()[0]
                    print(f"Raw predictions: {pred_indices}")
                    
                    # Detailed analysis
                    unique_preds, counts = np.unique(pred_indices, return_counts=True)
                    print(f"Prediction distribution:")
                    for pred, count in zip(unique_preds, counts):
                        char = idx_to_char.get(pred, f'BLANK' if pred == 0 else f'UNK_{pred}')
                        print(f"  Index {pred} ('{char}'): {count} times")

print("\n🎯 DIAGNOSIS:")
print("-" * 30)
print("Check the debug_crop.png and debug_preprocessed.png files.")
print("If the model only predicts index 0 (blank), the training may not have converged properly.")
print("Look at the prediction distribution above to see what's happening.")