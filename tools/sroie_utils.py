"""
SROIE Dataset Utilities
Tools for working with the SROIE (Scanned Receipts OCR and Information Extraction) dataset.
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import requests
import zipfile
from tqdm import tqdm


class SROIEDataset:
    """
    SROIE Dataset handler for receipt OCR and information extraction.
    
    The SROIE dataset contains:
    - Receipt images
    - Text detection annotations (bounding boxes)
    - Text recognition annotations (transcriptions)
    - Information extraction annotations (structured entities)
    """
    
    def __init__(self, data_root: str):
        self.data_root = Path(data_root)
        self.images_dir = self.data_root / "images"
        self.annotations_dir = self.data_root / "annotations"
        self.entities_dir = self.data_root / "entities"
        
        # Create directories if they don't exist
        for dir_path in [self.images_dir, self.annotations_dir, self.entities_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def download_dataset(self, download_url: Optional[str] = None):
        """
        Download SROIE dataset from official source.
        Note: You need to register and get the download link from the official SROIE website.
        """
        if download_url is None:
            print("Please download SROIE dataset manually from:")
            print("https://rrc.cvc.uab.es/?ch=13&com=downloads")
            print("And extract it to:", self.data_root)
            return
        
        print("Downloading SROIE dataset...")
        # Implementation for automatic download would go here
        # This requires handling the official dataset registration process
        pass
    
    def load_annotations(self, split: str = "train") -> List[Dict]:
        """
        Load SROIE annotations for a specific split.
        
        Args:
            split: Dataset split ('train', 'test')
            
        Returns:
            List of annotation dictionaries
        """
        annotations = []
        split_dir = self.data_root / split
        
        if not split_dir.exists():
            print(f"Split directory {split_dir} does not exist")
            return annotations
        
        # Load text detection annotations
        for img_file in (split_dir / "images").glob("*.jpg"):
            ann_file = split_dir / "annotations" / f"{img_file.stem}.txt"
            entity_file = split_dir / "entities" / f"{img_file.stem}.txt"
            
            if ann_file.exists():
                annotation = self._load_single_annotation(img_file, ann_file, entity_file)
                if annotation:
                    annotations.append(annotation)
        
        return annotations
    
    def _load_single_annotation(self, img_path: Path, ann_path: Path, entity_path: Path) -> Optional[Dict]:
        """Load annotation for a single image."""
        try:
            # Load image info
            image = cv2.imread(str(img_path))
            if image is None:
                return None
            
            height, width = image.shape[:2]
            
            annotation = {
                'image_path': str(img_path),
                'image_id': img_path.stem,
                'width': width,
                'height': height,
                'text_regions': [],
                'entities': {}
            }
            
            # Load text detection annotations
            if ann_path.exists():
                with open(ann_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        
                        # SROIE format: x1,y1,x2,y2,x3,y3,x4,y4,transcription
                        parts = line.split(',')
                        if len(parts) >= 9:
                            coords = [int(float(x)) for x in parts[:8]]
                            transcription = ','.join(parts[8:])
                            
                            # Convert 4-point polygon to bounding box
                            x_coords = coords[::2]
                            y_coords = coords[1::2]
                            x1, y1 = min(x_coords), min(y_coords)
                            x2, y2 = max(x_coords), max(y_coords)
                            
                            text_region = {
                                'bbox': [x1, y1, x2, y2],
                                'polygon': [[x_coords[i], y_coords[i]] for i in range(4)],
                                'transcription': transcription.strip('"')
                            }
                            annotation['text_regions'].append(text_region)
            
            # Load entity annotations
            if entity_path.exists():
                with open(entity_path, 'r', encoding='utf-8') as f:
                    entity_data = json.load(f)
                    annotation['entities'] = entity_data
            
            return annotation
            
        except Exception as e:
            print(f"Error loading annotation for {img_path}: {e}")
            return None
    
    def get_statistics(self, split: str = "train") -> Dict:
        """Get dataset statistics."""
        annotations = self.load_annotations(split)
        
        stats = {
            'num_images': len(annotations),
            'num_text_regions': 0,
            'avg_text_regions_per_image': 0,
            'entity_types': set(),
            'transcription_lengths': []
        }
        
        for ann in annotations:
            stats['num_text_regions'] += len(ann['text_regions'])
            
            for region in ann['text_regions']:
                stats['transcription_lengths'].append(len(region['transcription']))
            
            # Collect entity types
            for entity_type in ann['entities'].keys():
                stats['entity_types'].add(entity_type)
        
        if stats['num_images'] > 0:
            stats['avg_text_regions_per_image'] = stats['num_text_regions'] / stats['num_images']
        
        stats['entity_types'] = list(stats['entity_types'])
        
        return stats
    
    def convert_to_detection_format(self, split: str = "train", output_dir: Optional[str] = None):
        """
        Convert SROIE annotations to detection training format.
        """
        if output_dir is None:
            output_path = self.data_root / "detection_format" / split
        else:
            output_path = Path(output_dir)
        
        output_path.mkdir(parents=True, exist_ok=True)
        images_out = output_path / "images"
        annotations_out = output_path / "annotations"
        images_out.mkdir(exist_ok=True)
        annotations_out.mkdir(exist_ok=True)
        
        annotations = self.load_annotations(split)
        
        for ann in tqdm(annotations, desc=f"Converting {split} to detection format"):
            # Copy image
            img_src = Path(ann['image_path'])
            img_dst = images_out / img_src.name
            if img_src.exists():
                import shutil
                shutil.copy2(img_src, img_dst)
            
            # Create detection annotation
            detection_ann = {
                'image_id': ann['image_id'],
                'width': ann['width'],
                'height': ann['height'],
                'text_regions': []
            }
            
            for region in ann['text_regions']:
                detection_region = {
                    'bbox': region['bbox'],
                    'polygon': region['polygon']
                }
                detection_ann['text_regions'].append(detection_region)
            
            # Save annotation
            ann_file = annotations_out / f"{ann['image_id']}.json"
            with open(ann_file, 'w') as f:
                json.dump(detection_ann, f, indent=2)
    
    def convert_to_recognition_format(self, split: str = "train", output_dir: Optional[str] = None):
        """
        Convert SROIE annotations to recognition training format.
        Creates cropped text images with transcriptions.
        """
        if output_dir is None:
            output_path = self.data_root / "recognition_format" / split
        else:
            output_path = Path(output_dir)
        
        output_path.mkdir(parents=True, exist_ok=True)
        crops_out = output_path / "images"
        crops_out.mkdir(exist_ok=True)
        
        annotations = self.load_annotations(split)
        transcriptions = []
        
        crop_id = 0
        for ann in tqdm(annotations, desc=f"Converting {split} to recognition format"):
            image = cv2.imread(ann['image_path'])
            if image is None:
                continue
            
            for region in ann['text_regions']:
                transcription = region['transcription']
                if not transcription or transcription.lower() in ['###', 'none']:
                    continue
                
                # Extract text crop
                x1, y1, x2, y2 = region['bbox']
                
                # Add some padding
                padding = 5
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(image.shape[1], x2 + padding)
                y2 = min(image.shape[0], y2 + padding)
                
                crop = image[y1:y2, x1:x2]
                
                if crop.shape[0] > 0 and crop.shape[1] > 0:
                    crop_name = f"crop_{crop_id:06d}.jpg"
                    crop_path = crops_out / crop_name
                    cv2.imwrite(str(crop_path), crop)
                    
                    transcriptions.append(f"{crop_name}\t{transcription}")
                    crop_id += 1
        
        # Save transcriptions file
        transcriptions_file = output_path / "transcriptions.txt"
        with open(transcriptions_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(transcriptions))


def setup_sroie_dataset(data_root: str):
    """Setup SROIE dataset for training."""
    dataset = SROIEDataset(data_root)
    
    print("Setting up SROIE dataset...")
    
    # Check if dataset exists
    if not (Path(data_root) / "train").exists():
        print("SROIE dataset not found. Please download it manually from:")
        print("https://rrc.cvc.uab.es/?ch=13&com=downloads")
        print(f"Extract to: {data_root}")
        return dataset
    
    # Convert to training formats
    for split in ["train", "test"]:
        print(f"\nProcessing {split} split...")
        
        # Get statistics
        stats = dataset.get_statistics(split)
        print(f"Statistics for {split}:")
        print(f"  - Images: {stats['num_images']}")
        print(f"  - Text regions: {stats['num_text_regions']}")
        print(f"  - Avg regions per image: {stats['avg_text_regions_per_image']:.2f}")
        print(f"  - Entity types: {stats['entity_types']}")
        
        # Convert formats
        dataset.convert_to_detection_format(split)
        dataset.convert_to_recognition_format(split)
    
    print("\nSROIE dataset setup complete!")
    return dataset


if __name__ == "__main__":
    # Setup SROIE dataset
    sroie_root = "data/sroie"
    dataset = setup_sroie_dataset(sroie_root)
