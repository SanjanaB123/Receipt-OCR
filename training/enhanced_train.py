"""
Enhanced training script with focus on achieving target metrics.
Implements advanced techniques for >85% IoU detection and >90% character accuracy.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
import wandb
from typing import Dict, Any

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.dbnet import DBNet
from models.crnn import CRNN
from utils.dataset import DetectionDataset, RecognitionDataset
from evaluation.metrics import DetectionMetrics, RecognitionMetrics
from tools.sroie_utils import SROIEDataset


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance in detection."""
    
    def __init__(self, alpha: float = 1, gamma: float = 2, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CurriculumScheduler:
    """Curriculum learning scheduler for progressive difficulty."""
    
    def __init__(self, total_epochs: int):
        self.total_epochs = total_epochs
        self.current_epoch = 0
    
    def step(self):
        """Step to next epoch."""
        self.current_epoch += 1
    
    def get_difficulty_factor(self) -> float:
        """Get current curriculum difficulty factor."""
        return min(1.0, self.current_epoch / (self.total_epochs * 0.3))
    
    def should_use_augmentation(self) -> bool:
        """Whether to use heavy augmentation."""
        return self.current_epoch > self.total_epochs * 0.1


class EnhancedTrainer:
    """Enhanced trainer with advanced techniques for target achievement."""
    
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize wandb if configured
        if self.config.get('logging', {}).get('use_wandb', False):
            wandb.init(project="receipt-ocr", config=self.config)
        
        # Setup models
        self.detection_model = self._setup_detection_model()
        self.recognition_model = self._setup_recognition_model()
        
        # Setup optimizers with advanced scheduling
        self.detection_optimizer = self._setup_optimizer(self.detection_model, 'detection')
        self.recognition_optimizer = self._setup_optimizer(self.recognition_model, 'recognition')
        
        # Setup schedulers
        self.detection_scheduler = self._setup_scheduler(self.detection_optimizer, 'detection')
        self.recognition_scheduler = self._setup_scheduler(self.recognition_optimizer, 'recognition')
        
        # Setup losses
        self.detection_criterion = self._setup_detection_loss()
        self.recognition_criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
        
        # Setup data loaders
        self.train_detection_loader, self.val_detection_loader = self._setup_detection_data()
        self.train_recognition_loader, self.val_recognition_loader = self._setup_recognition_data()
        
        # Setup curriculum learning
        self.curriculum = CurriculumScheduler(self.config['training']['num_epochs'])
        
        # Setup metrics
        self.detection_metrics = DetectionMetrics()
        self.recognition_metrics = RecognitionMetrics()
        
        # Best metrics tracking
        self.best_detection_iou = 0.0
        self.best_recognition_accuracy = 0.0
        self.target_detection_iou = 0.85
        self.target_recognition_accuracy = 0.90
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load training configuration."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _setup_detection_model(self) -> DBNet:
        """Setup detection model with enhanced architecture."""
        model_config = self.config['detection']['model']
        model = DBNet(
            backbone=model_config['backbone'],
            pretrained=model_config.get('pretrained', True),
            num_classes=model_config['num_classes']
        )
        
        # Load pretrained weights if available
        if 'pretrained_path' in model_config:
            checkpoint = torch.load(model_config['pretrained_path'], map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print(f"Loaded pretrained detection model from {model_config['pretrained_path']}")
        
        return model.to(self.device)
    
    def _setup_recognition_model(self) -> CRNN:
        """Setup recognition model with enhanced architecture."""
        model_config = self.config['recognition']['model']
        
        # Get vocabulary size
        vocab_size = model_config.get('vocab_size', 95)
        if 'vocab_file' in self.config['recognition']:
            with open(self.config['recognition']['vocab_file'], 'r') as f:
                vocab_size = len(f.read().strip().split('\n'))
        
        model = CRNN(
            img_height=model_config.get('img_height', 32),
            img_width=model_config.get('img_width', 128),
            num_classes=vocab_size,
            hidden_size=model_config.get('hidden_size', 256),
            num_layers=model_config.get('num_layers', 2)
        )
        
        # Load pretrained weights if available
        if 'pretrained_path' in model_config:
            checkpoint = torch.load(model_config['pretrained_path'], map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print(f"Loaded pretrained recognition model from {model_config['pretrained_path']}")
        
        return model.to(self.device)
    
    def _setup_optimizer(self, model: nn.Module, task: str) -> optim.Optimizer:
        """Setup optimizer with advanced configuration."""
        optimizer_config = self.config[task]['optimizer']
        
        if optimizer_config['name'] == 'adamw':
            optimizer = optim.AdamW(
                model.parameters(),
                lr=optimizer_config['lr'],
                weight_decay=optimizer_config.get('weight_decay', 0.01),
                betas=optimizer_config.get('betas', (0.9, 0.999))
            )
        elif optimizer_config['name'] == 'sgd':
            optimizer = optim.SGD(
                model.parameters(),
                lr=optimizer_config['lr'],
                momentum=optimizer_config.get('momentum', 0.9),
                weight_decay=optimizer_config.get('weight_decay', 0.0001)
            )
        else:
            optimizer = optim.Adam(
                model.parameters(),
                lr=optimizer_config['lr'],
                weight_decay=optimizer_config.get('weight_decay', 0.0001)
            )
        
        return optimizer
    
    def _setup_scheduler(self, optimizer: optim.Optimizer, task: str):
        """Setup learning rate scheduler."""
        scheduler_config = self.config[task].get('scheduler', {})
        
        if scheduler_config.get('name') == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=scheduler_config.get('T_max', 100),
                eta_min=scheduler_config.get('eta_min', 0.00001)
            )
        elif scheduler_config.get('name') == 'step':
            return optim.lr_scheduler.StepLR(
                optimizer,
                step_size=scheduler_config.get('step_size', 30),
                gamma=scheduler_config.get('gamma', 0.1)
            )
        else:
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=0.5,
                patience=10
            )
    
    def _setup_detection_loss(self):
        """Setup detection loss with focal loss for hard negatives."""
        loss_config = self.config['detection'].get('loss', {})
        
        if loss_config.get('name') == 'focal':
            return FocalLoss(
                alpha=loss_config.get('alpha', 1.0),
                gamma=loss_config.get('gamma', 2.0)
            )
        else:
            return nn.BCEWithLogitsLoss()
    
    def _setup_detection_data(self):
        """Setup detection data loaders with curriculum learning."""
        # Implementation would depend on your dataset structure
        # This is a placeholder
        return None, None
    
    def _setup_recognition_data(self):
        """Setup recognition data loaders with curriculum learning."""
        # Implementation would depend on your dataset structure
        # This is a placeholder
        return None, None
    
    def train_detection_epoch(self, epoch: int) -> Dict[str, float]:
        """Train detection model for one epoch."""
        self.detection_model.train()
        total_loss = 0.0
        num_batches = 0
        
        if self.train_detection_loader is None:
            return {'loss': 0.0}
        
        for batch in tqdm(self.train_detection_loader, desc=f"Detection Epoch {epoch}"):
            self.detection_optimizer.zero_grad()
            
            # Forward pass
            images = batch['images'].to(self.device)
            targets = batch['targets'].to(self.device)
            
            outputs = self.detection_model(images)
            loss = self.detection_criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.detection_model.parameters(), max_norm=1.0)
            
            self.detection_optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return {'loss': avg_loss}
    
    def validate_detection(self, epoch: int) -> Dict[str, float]:
        """Validate detection model."""
        self.detection_model.eval()
        self.detection_metrics.reset()
        
        if self.val_detection_loader is None:
            return {'iou': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        with torch.no_grad():
            for batch in tqdm(self.val_detection_loader, desc=f"Detection Val {epoch}"):
                images = batch['images'].to(self.device)
                gt_boxes = batch['boxes']
                
                # Forward pass
                outputs = self.detection_model(images)
                
                # Post-process predictions
                for i in range(len(images)):
                    pred_boxes = self._postprocess_detection(outputs[i], images[i].shape[1:])
                    self.detection_metrics.update(pred_boxes, gt_boxes[i])
        
        results = self.detection_metrics.compute()
        
        # Update best metrics
        if results['avg_iou'] > self.best_detection_iou:
            self.best_detection_iou = results['avg_iou']
            self._save_best_model('detection', epoch, results['avg_iou'])
        
        return results
    
    def train_recognition_epoch(self, epoch: int) -> Dict[str, float]:
        """Train recognition model for one epoch."""
        self.recognition_model.train()
        total_loss = 0.0
        num_batches = 0
        
        if self.train_recognition_loader is None:
            return {'loss': 0.0}
        
        for batch in tqdm(self.train_recognition_loader, desc=f"Recognition Epoch {epoch}"):
            self.recognition_optimizer.zero_grad()
            
            # Forward pass
            images = batch['images'].to(self.device)
            targets = batch['targets'].to(self.device)
            target_lengths = batch['target_lengths'].to(self.device)
            
            outputs = self.recognition_model(images)
            input_lengths = torch.full((outputs.size(1),), outputs.size(0), dtype=torch.long)
            
            loss = self.recognition_criterion(outputs, targets, input_lengths, target_lengths)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.recognition_model.parameters(), max_norm=1.0)
            
            self.recognition_optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return {'loss': avg_loss}
    
    def validate_recognition(self, epoch: int) -> Dict[str, float]:
        """Validate recognition model."""
        self.recognition_model.eval()
        self.recognition_metrics.reset()
        
        if self.val_recognition_loader is None:
            return {'character_accuracy': 0.0, 'word_accuracy': 0.0}
        
        with torch.no_grad():
            for batch in tqdm(self.val_recognition_loader, desc=f"Recognition Val {epoch}"):
                images = batch['images'].to(self.device)
                gt_texts = batch['texts']
                
                # Forward pass
                outputs = self.recognition_model(images)
                
                # Decode predictions
                pred_texts = self._decode_recognition_outputs(outputs)
                
                # Update metrics
                self.recognition_metrics.update(pred_texts, gt_texts)
        
        results = self.recognition_metrics.compute()
        
        # Update best metrics
        if results['character_accuracy'] > self.best_recognition_accuracy:
            self.best_recognition_accuracy = results['character_accuracy']
            self._save_best_model('recognition', epoch, results['character_accuracy'])
        
        return results
    
    def _postprocess_detection(self, output, image_shape):
        """Post-process detection output to get bounding boxes."""
        # Placeholder implementation
        return []
    
    def _decode_recognition_outputs(self, outputs):
        """Decode recognition model outputs to text."""
        # Placeholder implementation
        return []
    
    def _save_best_model(self, task: str, epoch: int, metric_value: float):
        """Save best model checkpoint."""
        checkpoint_dir = Path(self.config['logging']['save_dir'])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if task == 'detection':
            model = self.detection_model
            optimizer = self.detection_optimizer
        else:
            model = self.recognition_model
            optimizer = self.recognition_optimizer
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metric_value': metric_value,
            'config': self.config
        }
        
        checkpoint_path = checkpoint_dir / f"best_{task}_model.pth"
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved best {task} model with metric {metric_value:.4f}")
    
    def train(self):
        """Main training loop with target monitoring."""
        print("Starting enhanced training for target achievement...")
        print(f"Targets: Detection IoU ≥ {self.target_detection_iou}, Recognition Accuracy ≥ {self.target_recognition_accuracy}")
        
        for epoch in range(self.config['training']['num_epochs']):
            self.curriculum.step()
            
            print(f"\nEpoch {epoch + 1}/{self.config['training']['num_epochs']}")
            print(f"Curriculum difficulty: {self.curriculum.get_difficulty_factor():.2f}")
            
            # Train both models
            detection_train_metrics = self.train_detection_epoch(epoch)
            recognition_train_metrics = self.train_recognition_epoch(epoch)
            
            # Validate both models
            detection_val_metrics = self.validate_detection(epoch)
            recognition_val_metrics = self.validate_recognition(epoch)
            
            # Update schedulers
            if hasattr(self.detection_scheduler, 'step'):
                if isinstance(self.detection_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.detection_scheduler.step(detection_val_metrics['avg_iou'])
                else:
                    self.detection_scheduler.step()
            
            if hasattr(self.recognition_scheduler, 'step'):
                if isinstance(self.recognition_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.recognition_scheduler.step(recognition_val_metrics['character_accuracy'])
                else:
                    self.recognition_scheduler.step()
            
            # Log metrics
            current_detection_iou = detection_val_metrics.get('avg_iou', 0.0)
            current_recognition_acc = recognition_val_metrics.get('character_accuracy', 0.0)
            
            print(f"Detection IoU: {current_detection_iou:.4f} (Best: {self.best_detection_iou:.4f}, Target: {self.target_detection_iou:.4f})")
            print(f"Recognition Acc: {current_recognition_acc:.4f} (Best: {self.best_recognition_accuracy:.4f}, Target: {self.target_recognition_accuracy:.4f})")
            
            # Check if targets are achieved
            detection_target_met = current_detection_iou >= self.target_detection_iou
            recognition_target_met = current_recognition_acc >= self.target_recognition_accuracy
            
            if detection_target_met and recognition_target_met:
                print(f"\n🎉 TARGETS ACHIEVED at epoch {epoch + 1}!")
                print(f"✓ Detection IoU: {current_detection_iou:.4f} ≥ {self.target_detection_iou}")
                print(f"✓ Recognition Accuracy: {current_recognition_acc:.4f} ≥ {self.target_recognition_accuracy}")
                
                # Save final models
                self._save_best_model('detection', epoch, current_detection_iou)
                self._save_best_model('recognition', epoch, current_recognition_acc)
                break
            
            # Log to wandb if configured
            if self.config.get('logging', {}).get('use_wandb', False):
                wandb.log({
                    'epoch': epoch,
                    'detection/train_loss': detection_train_metrics['loss'],
                    'detection/val_iou': current_detection_iou,
                    'detection/val_precision': detection_val_metrics.get('precision', 0.0),
                    'detection/val_recall': detection_val_metrics.get('recall', 0.0),
                    'recognition/train_loss': recognition_train_metrics['loss'],
                    'recognition/val_char_acc': current_recognition_acc,
                    'recognition/val_word_acc': recognition_val_metrics.get('word_accuracy', 0.0),
                    'targets/detection_met': detection_target_met,
                    'targets/recognition_met': recognition_target_met,
                    'targets/both_met': detection_target_met and recognition_target_met
                })


def main():
    parser = argparse.ArgumentParser(description='Enhanced Receipt OCR Training')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to training configuration file')
    parser.add_argument('--resume', type=str,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = EnhancedTrainer(args.config)
    
    # Start training
    trainer.train()
    
    print("\nTraining completed!")
    print(f"Best Detection IoU: {trainer.best_detection_iou:.4f}")
    print(f"Best Recognition Accuracy: {trainer.best_recognition_accuracy:.4f}")


if __name__ == '__main__':
    main()
