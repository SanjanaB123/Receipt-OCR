"""
Training script for DBNet text detection model.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm

from models.dbnet import DBNet
from utils.dataset import DetectionDataset
from utils.metrics import detection_metrics
from configs.config import Config


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    for batch_idx, (images, targets) in enumerate(tqdm(dataloader)):
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if batch_idx % 100 == 0:
            print(f'Batch {batch_idx}, Loss: {loss.item():.4f}')
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser(description='Train DBNet for text detection')
    parser.add_argument('--config', type=str, default='configs/detection_config.yaml')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()
    
    # Load config with fallback to defaults
    try:
        config = Config(args.config)
        print(f"Loaded config from {args.config}")
    except Exception as e:
        print(f"Warning: Could not load config file: {e}")
        print("Using default configuration values")
        config = None
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Configuration values with defaults
    backbone = 'resnet50'
    train_path = 'data/detection/train'
    val_path = 'data/detection/val'
    batch_size = 8
    learning_rate = 0.001
    num_epochs = 100
    
    # Try to override with config values if available
    if config is not None:
        try:
            # Use direct dictionary access instead of attribute access
            config_dict = config.config if hasattr(config, 'config') else {}
            
            if 'model' in config_dict and 'backbone' in config_dict['model']:
                backbone = str(config_dict['model']['backbone'])
            if 'data' in config_dict:
                if 'train_path' in config_dict['data']:
                    train_path = str(config_dict['data']['train_path'])
                if 'val_path' in config_dict['data']:
                    val_path = str(config_dict['data']['val_path'])
            if 'training' in config_dict:
                if 'batch_size' in config_dict['training']:
                    batch_size = int(config_dict['training']['batch_size'])
                if 'learning_rate' in config_dict['training']:
                    learning_rate = float(config_dict['training']['learning_rate'])
                if 'num_epochs' in config_dict['training']:
                    num_epochs = int(config_dict['training']['num_epochs'])
        except Exception as e:
            print(f"Warning: Error reading config values: {e}")
            print("Using default values")
    
    print(f"Training configuration:")
    print(f"  - backbone: {backbone}")
    print(f"  - batch_size: {batch_size}")
    print(f"  - learning_rate: {learning_rate}")
    print(f"  - num_epochs: {num_epochs}")
    print(f"  - train_path: {train_path}")
    print(f"  - val_path: {val_path}")
    
    # Model
    model = DBNet(backbone=backbone).to(device)
    
    # Dataset and DataLoader
    train_dataset = DetectionDataset(train_path)
    val_dataset = DetectionDataset(val_path)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()  # TODO: Replace with DB loss
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        
        print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, f'experiments/best_detection_model.pth')
    
    print('Training completed!')


if __name__ == '__main__':
    main()
