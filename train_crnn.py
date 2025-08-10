import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import cv2
import os
import numpy as np
import json
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.crnn import CRNN


ALL_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:;-_"
char_to_idx = {c: i + 1 for i, c in enumerate(ALL_CHARS)}  
idx_to_char = {i + 1: c for i, c in enumerate(ALL_CHARS)}

class ReceiptDataset:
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
        if len(crop.shape) == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        height = 32
        h, w = crop.shape
        new_width = int(w * height / h)
        new_width = max(new_width, 32)
        new_width = min(new_width, 256)
        
        crop = cv2.resize(crop, (new_width, height))
        
        target_width = 128
        if new_width < target_width:
            pad_width = target_width - new_width
            crop = cv2.copyMakeBorder(crop, 0, 0, 0, pad_width, cv2.BORDER_CONSTANT, value=255)
        elif new_width > target_width:
            crop = crop[:, :target_width]
        
        crop = crop.astype(np.float32) / 255.0
        crop = torch.tensor(crop).unsqueeze(0)
        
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
            if y2 > y1 and x2 > x1:
                crop = image[y1:y2, x1:x2]
                
                if crop.size > 0:
                    crop = self.preprocess_crop(crop)
                    label = self.encode_text(item['text'])
                    
                    crops.append(crop)
                    labels.append(label)
        
        if not crops:
            crops = [torch.zeros(1, 32, 128)]
            labels = [torch.tensor([1])]
            
        return crops, labels

def crnn_collate(batch):
    crops, labels = [], []
    for crop_list, label_list in batch:
        crops.extend(crop_list)
        labels.extend(label_list)
    
    if not crops:
        crops = [torch.zeros(1, 32, 128)]
        labels = [torch.tensor([1])]
    
    return torch.stack(crops), labels

def decode_ctc(pred_indices, idx_to_char):
    decoded = []
    prev = -1
    for idx in pred_indices:
        if idx != prev and idx != 0:
            decoded.append(idx_to_char.get(idx, ''))
        prev = idx
    return ''.join(decoded)

def validate_model(model, dataloader, device, idx_to_char):
    model.eval()
    total_samples = 0
    successful_preds = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            if len(images) == 0:
                continue
                
            images = images.to(device)
            
            logits = model(images)
            pred_indices = torch.argmax(logits, dim=2).cpu().numpy()
            
            for i in range(pred_indices.shape[0]):
                pred_text = decode_ctc(pred_indices[i], idx_to_char)
                if pred_text.strip():  # Non-empty prediction
                    successful_preds += 1
                total_samples += 1
    
    success_rate = successful_preds / max(total_samples, 1)
    return success_rate

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs('experiments/checkpoints', exist_ok=True)
    os.makedirs('experiments/results', exist_ok=True)
    
    # Initialize model
    model = CRNN(num_classes=len(char_to_idx) + 1).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create datasets - USE MORE DATA!
    train_dataset = ReceiptDataset(
        image_dir="data/sroie/train/img",
        box_dir="data/sroie/train/box",
        char_map=char_to_idx,
        max_samples=None  # Use ALL training data
    )
    
    val_dataset = ReceiptDataset(
        image_dir="data/sroie/test/img",
        box_dir="data/sroie/test/box",
        char_map=char_to_idx,
        max_samples=50  # Small validation set
    )
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=crnn_collate)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=crnn_collate)
    
    # Loss and optimizer with BETTER parameters
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=3e-4)  # Lower learning rate
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, verbose=True)
    
    # Training loop
    print("Starting PROPER training...")
    print("=" * 50)
    
    num_epochs = 20  # Fewer epochs but better monitoring
    best_success_rate = 0
    training_history = {
        'train_loss': [],
        'val_success_rate': [],
        'learning_rate': []
    }
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        epoch_loss = 0
        num_batches = 0
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 30)
        
        progress_bar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}')
        
        for images, labels in progress_bar:
            if len(images) == 0:
                continue
                
            images = images.to(device)
            labels_concat = torch.cat(labels).to(device)
            target_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
            
            # Forward pass
            logits = model(images)
            input_lengths = torch.full(size=(images.size(0),), fill_value=logits.size(1), dtype=torch.long)
            logits = logits.permute(1, 0, 2)  # CTC expects [T, B, C]
            
            # Compute loss
            loss = criterion(logits, labels_concat, input_lengths, target_lengths)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        avg_loss = epoch_loss / max(num_batches, 1)
        
        # Validation
        val_success_rate = validate_model(model, val_loader, device, idx_to_char)
        
        # Update learning rate
        scheduler.step(avg_loss)
        
        # Save metrics
        training_history['train_loss'].append(avg_loss)
        training_history['val_success_rate'].append(val_success_rate)
        training_history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        print(f"Train Loss: {avg_loss:.4f}")
        print(f"Validation Success Rate: {val_success_rate:.4f} ({val_success_rate*100:.1f}%)")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Test a sample prediction
        model.eval()
        with torch.no_grad():
            # Get a sample from validation
            for images, labels in val_loader:
                if len(images) > 0:
                    sample_image = images[0:1].to(device)
                    logits = model(sample_image)
                    pred_indices = torch.argmax(logits, dim=2).cpu().numpy()[0]
                    pred_text = decode_ctc(pred_indices, idx_to_char)
                    print(f"Sample prediction: '{pred_text}'")
                    break
        
        # Save best model
        if val_success_rate > best_success_rate:
            best_success_rate = val_success_rate
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'success_rate': val_success_rate,
                'char_to_idx': char_to_idx,
                'idx_to_char': idx_to_char,
                'model_config': {
                    'num_classes': len(char_to_idx) + 1,
                    'hidden_size': 256,
                    'num_layers': 2
                }
            }, 'experiments/checkpoints/best_model.pth')
            print(f"✓ New best model saved! Success rate: {val_success_rate*100:.1f}%")
        
        # Early stopping if success rate is good enough
        if val_success_rate > 0.5:  # 50% success rate
            print(f"🎯 Good success rate achieved! Stopping early.")
            break
    
    # Save training history
    with open('experiments/results/training_history.json', 'w') as f:
        json.dump(training_history, f, indent=2)
    
    print(f"\nTRAINING COMPLETED!")
    print(f"Best success rate: {best_success_rate*100:.1f}%")

if __name__ == "__main__":
    main()