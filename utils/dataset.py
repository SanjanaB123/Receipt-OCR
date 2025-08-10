# utils/dataset.py
import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

# EXACT character mapping from your Colab training
ALL_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:;-_"
char_to_idx = {c: i + 1 for i, c in enumerate(ALL_CHARS)}  # 0 = CTC blank
idx_to_char = {i + 1: c for i, c in enumerate(ALL_CHARS)}

print(f"Local character set loaded: {len(char_to_idx)} characters")

class ReceiptDataset(Dataset):
    def __init__(self, image_dir, box_dir, char_map, max_samples=None):
        self.image_dir = image_dir
        self.box_dir = box_dir
        self.char_to_idx = char_map
        self.img_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
        
        if max_samples:
            self.img_files = self.img_files[:max_samples]
        
        print(f"Dataset initialized with {len(self.img_files)} images")

    def parse_box_file(self, box_path):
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

    def preprocess_crop(self, crop):
        # Convert to grayscale
        if len(crop.shape) == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Resize to fixed height, maintain aspect ratio
        height = 32
        h, w = crop.shape
        new_width = int(w * height / h)
        new_width = max(new_width, 32)  # Minimum width
        new_width = min(new_width, 256)  # Maximum width
        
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
        crop = torch.tensor(crop).unsqueeze(0)  # Add channel dimension
        
        return crop

    def encode_text(self, text):
        return torch.tensor([self.char_to_idx.get(c, 0) for c in text], dtype=torch.long)

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        filename = self.img_files[idx]
        img_path = os.path.join(self.image_dir, filename)
        box_path = os.path.join(self.box_dir, filename.replace('.jpg', '.txt'))
        
        image = cv2.imread(img_path)
        crops_and_texts = self.parse_box_file(box_path)
        
        crops, labels = [], []
        for item in crops_and_texts:
            x1, y1, x2, y2 = item['bbox']
            if y2 > y1 and x2 > x1:  # Valid bbox
                crop = image[y1:y2, x1:x2]
                
                if crop.size > 0:
                    crop = self.preprocess_crop(crop)
                    label = self.encode_text(item['text'])
                    
                    crops.append(crop)
                    labels.append(label)
        
        # Return at least one dummy sample if no valid crops
        if not crops:
            crops = [torch.zeros(1, 32, 128)]
            labels = [torch.tensor([1])]
            
        return crops, labels
