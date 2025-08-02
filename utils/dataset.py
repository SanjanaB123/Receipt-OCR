"""
Dataset classes for text detection and recognition.
"""

import os
import cv2
import torch
import json
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from typing import List, Tuple, Dict


class DetectionDataset(Dataset):
    """
    Dataset for text detection training.
    Loads images and corresponding text detection annotations.
    """
    
    def __init__(self, data_path: str, transform=None, target_size=(640, 640)):
        self.data_path = data_path
        self.transform = transform
        self.target_size = target_size
        
        # Load image paths and annotations
        self.image_paths = []
        self.annotations = []
        self._load_data()
    
    def _load_data(self):
        """Load image paths and corresponding annotations."""
        images_dir = os.path.join(self.data_path, 'images')
        annotations_dir = os.path.join(self.data_path, 'annotations')
        
        for filename in os.listdir(images_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_path = os.path.join(images_dir, filename)
                
                # Look for corresponding annotation file
                base_name = os.path.splitext(filename)[0]
                annotation_path = os.path.join(annotations_dir, f"{base_name}.json")
                
                if os.path.exists(annotation_path):
                    self.image_paths.append(image_path)
                    
                    with open(annotation_path, 'r') as f:
                        annotation = json.load(f)
                    self.annotations.append(annotation)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = cv2.imread(self.image_paths[idx])
        if image is None:
            raise FileNotFoundError(f"Image not found or cannot be read: {self.image_paths[idx]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load annotation
        annotation = self.annotations[idx]
        
        # Create ground truth maps for DBNet
        gt_maps = self._create_gt_maps(image, annotation)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, gt_maps
    
    def _create_gt_maps(self, image, annotation):
        """
        Create ground truth maps for DBNet training.
        
        Returns:
            dict: Contains probability map, threshold map, and mask
        """
        height, width = image.shape[:2]
        
        # Create binary mask for text regions
        gt_map = np.zeros((height, width), dtype=np.float32)
        
        # Fill text regions
        for text_region in annotation.get('text_regions', []):
            points = np.array(text_region['points'], dtype=np.int32)
            cv2.fillPoly(gt_map, [points], 1.0)
        
        # Create threshold map (for differentiable binarization)
        threshold_map = np.ones((height, width), dtype=np.float32) * 0.5
        
        # Create training mask
        training_mask = np.ones((height, width), dtype=np.float32)
        
        return {
            'gt_map': torch.from_numpy(gt_map),
            'threshold_map': torch.from_numpy(threshold_map),
            'training_mask': torch.from_numpy(training_mask)
        }


class RecognitionDataset(Dataset):
    """
    Dataset for text recognition training.
    Loads cropped text images and corresponding transcriptions.
    """
    
    def __init__(self, data_path: str, transform=None, target_size=(128, 32)):
        self.data_path = data_path
        self.transform = transform
        self.target_size = target_size
        
        # Character vocabulary
        self.chars = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ '
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.chars)}  # +1 for CTC blank
        self.char_to_idx['<blank>'] = 0
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        
        # Load data
        self.image_paths = []
        self.transcriptions = []
        self._load_data()
    
    def _load_data(self):
        """Load image paths and transcriptions."""
        images_dir = os.path.join(self.data_path, 'images')
        transcriptions_file = os.path.join(self.data_path, 'transcriptions.txt')
        
        if os.path.exists(transcriptions_file):
            with open(transcriptions_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        image_name = parts[0]
                        transcription = parts[1]
                        
                        image_path = os.path.join(images_dir, image_name)
                        if os.path.exists(image_path):
                            self.image_paths.append(image_path)
                            self.transcriptions.append(transcription)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        
        # Resize to target size (OpenCV expects (width, height))
        if image is None:
            raise FileNotFoundError(f"Image not found or cannot be read: {self.image_paths[idx]}")
        image = cv2.resize(image, (self.target_size[0], self.target_size[1]))
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        # Add channel dimension
        image = np.expand_dims(image, axis=0)
        
        # Convert to tensor
        image = torch.from_numpy(image)
        
        # Encode transcription
        transcription = self.transcriptions[idx]
        encoded_text = self._encode_text(transcription)
        
        return image, torch.LongTensor(encoded_text), len(encoded_text)
    
    def _encode_text(self, text: str) -> List[int]:
        """Encode text string to list of character indices."""
        encoded = []
        for char in text:
            if char in self.char_to_idx:
                encoded.append(self.char_to_idx[char])
            # Skip unknown characters
        return encoded
    
    def decode_text(self, indices: List[int]) -> str:
        """Decode list of indices back to text string."""
        decoded = ""
        prev_idx = -1
        
        for idx in indices:
            # CTC decoding: skip repeated characters and blank tokens
            if idx != prev_idx and idx != 0:  # 0 is blank token
                if idx in self.idx_to_char:
                    decoded += self.idx_to_char[idx]
            prev_idx = idx
        
        return decoded


class ReceiptDataset(Dataset):
    """
    Combined dataset for receipt processing.
    Includes both detection and recognition data.
    """
    
    def __init__(self, data_path: str, mode='detection', transform=None):
        self.data_path = data_path
        self.mode = mode
        self.transform = transform
        
        if mode == 'detection':
            self.dataset = DetectionDataset(data_path, transform)
        elif mode == 'recognition':
            self.dataset = RecognitionDataset(data_path, transform)
        else:
            raise ValueError("Mode must be 'detection' or 'recognition'")
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        return self.dataset[idx]


def collate_fn_detection(batch):
    """Custom collate function for detection dataset."""
    images = []
    gt_maps = []
    threshold_maps = []
    training_masks = []
    
    for image, targets in batch:
        images.append(image)
        gt_maps.append(targets['gt_map'])
        threshold_maps.append(targets['threshold_map'])
        training_masks.append(targets['training_mask'])
    
    return {
        'images': torch.stack(images),
        'gt_maps': torch.stack(gt_maps),
        'threshold_maps': torch.stack(threshold_maps),
        'training_masks': torch.stack(training_masks)
    }


def collate_fn_recognition(batch):
    """Custom collate function for recognition dataset."""
    images = []
    targets = []
    target_lengths = []
    
    for image, target, target_length in batch:
        images.append(image)
        targets.extend(target)
        target_lengths.append(target_length)
    
    return (
        torch.stack(images),
        torch.LongTensor(targets),
        torch.LongTensor(target_lengths)
    )


# Data loading utilities
def create_data_loaders(config):
    """Create data loaders for training and validation."""
    from torch.utils.data import DataLoader
    
    if config.task == 'detection':
        train_dataset = DetectionDataset(
            config.data.train_path,
            transform=config.train_transform
        )
        val_dataset = DetectionDataset(
            config.data.val_path,
            transform=config.val_transform
        )
        collate_fn = collate_fn_detection
    
    elif config.task == 'recognition':
        train_dataset = RecognitionDataset(
            config.data.train_path,
            transform=config.train_transform
        )
        val_dataset = RecognitionDataset(
            config.data.val_path,
            transform=config.val_transform
        )
        collate_fn = collate_fn_recognition
    
    else:
        raise ValueError("Task must be 'detection' or 'recognition'")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.val.batch_size,
        shuffle=False,
        num_workers=config.val.num_workers,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset creation
    print("Testing dataset classes...")
    
    # Test recognition dataset
    try:
        # This would work if you have actual data
        # dataset = RecognitionDataset('data/recognition/train')
        # print(f"Recognition dataset loaded with {len(dataset)} samples")
        print("Dataset classes defined successfully")
    except:
        print("Dataset classes defined (no test data available)")
