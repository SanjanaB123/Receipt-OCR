"""
Evaluation metrics for receipt OCR system.
Implements IoU for detection and character/word accuracy for recognition.
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Any
from collections import defaultdict
import editdistance
import torch
import torch.nn.functional as F


class DetectionMetrics:
    """Metrics for text detection evaluation."""
    
    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.true_positives = 0
        self.false_positives = 0
        self.false_negatives = 0
        self.ious = []
    
    def calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """
        Calculate IoU between two bounding boxes.
        
        Args:
            box1, box2: [x1, y1, x2, y2] format
            
        Returns:
            IoU score
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def update(self, pred_boxes: List[List[float]], gt_boxes: List[List[float]]):
        """
        Update metrics with predictions and ground truth.
        
        Args:
            pred_boxes: List of predicted bounding boxes
            gt_boxes: List of ground truth bounding boxes
        """
        if len(pred_boxes) == 0 and len(gt_boxes) == 0:
            return
        
        if len(gt_boxes) == 0:
            self.false_positives += len(pred_boxes)
            return
        
        if len(pred_boxes) == 0:
            self.false_negatives += len(gt_boxes)
            return
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)))
        for i, pred_box in enumerate(pred_boxes):
            for j, gt_box in enumerate(gt_boxes):
                iou_matrix[i, j] = self.calculate_iou(pred_box, gt_box)
        
        # Match predictions to ground truth using greedy assignment
        matched_gt = set()
        matched_pred = set()
        
        # Sort by IoU in descending order
        matches = []
        for i in range(len(pred_boxes)):
            for j in range(len(gt_boxes)):
                if iou_matrix[i, j] >= self.iou_threshold:
                    matches.append((iou_matrix[i, j], i, j))
        
        matches.sort(reverse=True)
        
        for iou, pred_idx, gt_idx in matches:
            if pred_idx not in matched_pred and gt_idx not in matched_gt:
                matched_pred.add(pred_idx)
                matched_gt.add(gt_idx)
                self.true_positives += 1
                self.ious.append(iou)
        
        # Count false positives and false negatives
        self.false_positives += len(pred_boxes) - len(matched_pred)
        self.false_negatives += len(gt_boxes) - len(matched_gt)
    
    def compute(self) -> Dict[str, float]:
        """Compute final metrics."""
        precision = self.true_positives / (self.true_positives + self.false_positives) if (self.true_positives + self.false_positives) > 0 else 0.0
        recall = self.true_positives / (self.true_positives + self.false_negatives) if (self.true_positives + self.false_negatives) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        avg_iou = np.mean(self.ious) if self.ious else 0.0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'avg_iou': float(avg_iou),
            'num_matches': self.true_positives
        }


class RecognitionMetrics:
    """Metrics for text recognition evaluation."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.total_chars = 0
        self.correct_chars = 0
        self.total_words = 0
        self.correct_words = 0
        self.edit_distances = []
        self.word_edit_distances = []
    
    def calculate_character_accuracy(self, pred: str, gt: str) -> Tuple[int, int]:
        """
        Calculate character-level accuracy.
        
        Returns:
            (correct_chars, total_chars)
        """
        # Align strings and count correct characters
        edit_dist = editdistance.eval(pred, gt)
        max_len = max(len(pred), len(gt))
        correct = max_len - edit_dist
        
        return correct, len(gt)
    
    def calculate_word_accuracy(self, pred: str, gt: str) -> Tuple[int, int]:
        """
        Calculate word-level accuracy.
        
        Returns:
            (correct_words, total_words)
        """
        pred_words = pred.split()
        gt_words = gt.split()
        
        # Simple word matching (could be enhanced with fuzzy matching)
        correct = 0
        for i, gt_word in enumerate(gt_words):
            if i < len(pred_words) and pred_words[i] == gt_word:
                correct += 1
        
        return correct, len(gt_words)
    
    def update(self, predictions: List[str], ground_truths: List[str]):
        """
        Update metrics with predictions and ground truth.
        
        Args:
            predictions: List of predicted text strings
            ground_truths: List of ground truth text strings
        """
        for pred, gt in zip(predictions, ground_truths):
            # Character accuracy
            correct_chars, total_chars = self.calculate_character_accuracy(pred, gt)
            self.correct_chars += correct_chars
            self.total_chars += total_chars
            
            # Word accuracy
            correct_words, total_words = self.calculate_word_accuracy(pred, gt)
            self.correct_words += correct_words
            self.total_words += total_words
            
            # Edit distances
            char_edit_dist = editdistance.eval(pred, gt)
            self.edit_distances.append(char_edit_dist)
            
            pred_words = pred.split()
            gt_words = gt.split()
            word_edit_dist = editdistance.eval(pred_words, gt_words)
            self.word_edit_distances.append(word_edit_dist)
    
    def compute(self) -> Dict[str, float]:
        """Compute final metrics."""
        char_accuracy = self.correct_chars / self.total_chars if self.total_chars > 0 else 0.0
        word_accuracy = self.correct_words / self.total_words if self.total_words > 0 else 0.0
        
        avg_char_edit_dist = np.mean(self.edit_distances) if self.edit_distances else 0.0
        avg_word_edit_dist = np.mean(self.word_edit_distances) if self.word_edit_distances else 0.0
        
        return {
            'character_accuracy': char_accuracy,
            'word_accuracy': word_accuracy,
            'avg_char_edit_distance': float(avg_char_edit_dist),
            'avg_word_edit_distance': float(avg_word_edit_dist),
            'total_characters': self.total_chars,
            'total_words': self.total_words
        }


class EntityMetrics:
    """Metrics for entity-level evaluation (receipt-specific)."""
    
    def __init__(self):
        self.entity_types = ['company', 'date', 'address', 'total']
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.entity_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    
    def update(self, pred_entities: Dict[str, str], gt_entities: Dict[str, str]):
        """
        Update entity-level metrics.
        
        Args:
            pred_entities: Dictionary of predicted entities
            gt_entities: Dictionary of ground truth entities
        """
        for entity_type in self.entity_types:
            pred_value = pred_entities.get(entity_type, '').strip().lower()
            gt_value = gt_entities.get(entity_type, '').strip().lower()
            
            if gt_value:  # Ground truth exists
                if pred_value == gt_value:
                    self.entity_stats[entity_type]['tp'] += 1
                else:
                    self.entity_stats[entity_type]['fn'] += 1
                    if pred_value:  # Prediction exists but wrong
                        self.entity_stats[entity_type]['fp'] += 1
            elif pred_value:  # Prediction exists but no ground truth
                self.entity_stats[entity_type]['fp'] += 1
    
    def compute(self) -> Dict[str, Dict[str, float]]:
        """Compute entity-level metrics."""
        results = {}
        
        for entity_type in self.entity_types:
            stats = self.entity_stats[entity_type]
            tp, fp, fn = stats['tp'], stats['fp'], stats['fn']
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            results[entity_type] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': tp + fn
            }
        
        # Macro average
        precisions = [results[et]['precision'] for et in self.entity_types]
        recalls = [results[et]['recall'] for et in self.entity_types]
        f1s = [results[et]['f1'] for et in self.entity_types]
        
        results['macro_avg'] = {
            'precision': np.mean(precisions),
            'recall': np.mean(recalls),
            'f1': np.mean(f1s)
        }
        
        return results


class EndToEndMetrics:
    """End-to-end evaluation combining detection and recognition."""
    
    def __init__(self, iou_threshold: float = 0.5):
        self.detection_metrics = DetectionMetrics(iou_threshold)
        self.recognition_metrics = RecognitionMetrics()
        self.entity_metrics = EntityMetrics()
    
    def reset(self):
        """Reset all metrics."""
        self.detection_metrics.reset()
        self.recognition_metrics.reset()
        self.entity_metrics.reset()
    
    def update(self, batch_predictions: Dict[str, Any], batch_ground_truth: Dict[str, Any]):
        """
        Update all metrics with batch predictions.
        
        Args:
            batch_predictions: Dictionary containing detection boxes, recognition texts, entities
            batch_ground_truth: Dictionary containing ground truth data
        """
        # Detection metrics
        if 'detection_boxes' in batch_predictions and 'gt_boxes' in batch_ground_truth:
            for pred_boxes, gt_boxes in zip(batch_predictions['detection_boxes'], batch_ground_truth['gt_boxes']):
                self.detection_metrics.update(pred_boxes, gt_boxes)
        
        # Recognition metrics
        if 'recognition_texts' in batch_predictions and 'gt_texts' in batch_ground_truth:
            for pred_texts, gt_texts in zip(batch_predictions['recognition_texts'], batch_ground_truth['gt_texts']):
                self.recognition_metrics.update(pred_texts, gt_texts)
        
        # Entity metrics
        if 'entities' in batch_predictions and 'gt_entities' in batch_ground_truth:
            for pred_entities, gt_entities in zip(batch_predictions['entities'], batch_ground_truth['gt_entities']):
                self.entity_metrics.update(pred_entities, gt_entities)
    
    def compute(self) -> Dict[str, Any]:
        """Compute all metrics."""
        detection_results = self.detection_metrics.compute()
        recognition_results = self.recognition_metrics.compute()
        entity_results = self.entity_metrics.compute()
        
        # Check if targets are met
        targets_met = {
            'detection_iou_target': detection_results['avg_iou'] >= 0.85,
            'character_accuracy_target': recognition_results['character_accuracy'] >= 0.90,
            'overall_target': (detection_results['avg_iou'] >= 0.85 and 
                             recognition_results['character_accuracy'] >= 0.90)
        }
        
        return {
            'detection': detection_results,
            'recognition': recognition_results,
            'entities': entity_results,
            'targets_met': targets_met,
            'summary': {
                'detection_iou': detection_results['avg_iou'],
                'character_accuracy': recognition_results['character_accuracy'],
                'word_accuracy': recognition_results['word_accuracy'],
                'entity_f1': entity_results['macro_avg']['f1']
            }
        }


def format_metrics_report(metrics: Dict[str, Any]) -> str:
    """Format metrics into a readable report."""
    report = []
    report.append("=" * 60)
    report.append("RECEIPT OCR EVALUATION REPORT")
    report.append("=" * 60)
    
    # Summary
    summary = metrics['summary']
    report.append(f"\nSUMMARY:")
    report.append(f"Detection IoU:       {summary['detection_iou']:.3f} (Target: ≥0.85)")
    report.append(f"Character Accuracy:  {summary['character_accuracy']:.3f} (Target: ≥0.90)")
    report.append(f"Word Accuracy:       {summary['word_accuracy']:.3f}")
    report.append(f"Entity F1:           {summary['entity_f1']:.3f}")
    
    # Targets
    targets = metrics['targets_met']
    report.append(f"\nTARGET ACHIEVEMENT:")
    report.append(f"Detection IoU ≥85%:     {'✓' if targets['detection_iou_target'] else '✗'}")
    report.append(f"Character Acc ≥90%:     {'✓' if targets['character_accuracy_target'] else '✗'}")
    report.append(f"Overall Target:         {'✓' if targets['overall_target'] else '✗'}")
    
    # Detailed detection metrics
    detection = metrics['detection']
    report.append(f"\nDETECTION METRICS:")
    report.append(f"Precision:     {detection['precision']:.3f}")
    report.append(f"Recall:        {detection['recall']:.3f}")
    report.append(f"F1 Score:      {detection['f1']:.3f}")
    report.append(f"Average IoU:   {detection['avg_iou']:.3f}")
    
    # Detailed recognition metrics
    recognition = metrics['recognition']
    report.append(f"\nRECOGNITION METRICS:")
    report.append(f"Character Accuracy:    {recognition['character_accuracy']:.3f}")
    report.append(f"Word Accuracy:         {recognition['word_accuracy']:.3f}")
    report.append(f"Avg Char Edit Dist:    {recognition['avg_char_edit_distance']:.2f}")
    
    # Entity metrics
    entities = metrics['entities']
    report.append(f"\nENTITY EXTRACTION:")
    for entity_type in ['company', 'date', 'address', 'total']:
        if entity_type in entities:
            ent = entities[entity_type]
            report.append(f"{entity_type.capitalize():12} P:{ent['precision']:.3f} R:{ent['recall']:.3f} F1:{ent['f1']:.3f}")
    
    report.append("=" * 60)
    return "\n".join(report)



def preprocess_image(image: np.ndarray, target_size: Tuple[int, int], grayscale: bool = False) -> np.ndarray:
    """
    Preprocess image for model input.
    
    Args:
        image (numpy.ndarray): Input image
        target_size (tuple): Target size (width, height)
        grayscale (bool): Convert to grayscale
        
    Returns:
        numpy.ndarray: Preprocessed image
    """
    if grayscale and len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Resize image
    image = cv2.resize(image, target_size)
    
    # Normalize to [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Add channel dimension for grayscale
    if grayscale and len(image.shape) == 2:
        image = np.expand_dims(image, axis=0)
    elif not grayscale:
        # Convert BGR to RGB and transpose to CHW format
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = np.transpose(image, (2, 0, 1))
    
    return image