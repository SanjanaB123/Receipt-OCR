"""
Evaluation metrics for text detection and recognition.
"""

import numpy as np
from typing import List, Tuple, Dict
import cv2
from shapely.geometry import Polygon
from sklearn.metrics import precision_recall_fscore_support
from typing import Any

def calculate_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union (IoU) for two bounding boxes.
    
    Args:
        box1: (x1, y1, x2, y2)
        box2: (x1, y1, x2, y2)
        
    Returns:
        float: IoU value
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection area
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union area
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def calculate_polygon_iou(poly1_points: List[Tuple], poly2_points: List[Tuple]) -> float:
    """
    Calculate IoU for two polygons.
    
    Args:
        poly1_points: List of (x, y) points for polygon 1
        poly2_points: List of (x, y) points for polygon 2
        
    Returns:
        float: IoU value
    """
    try:
        poly1 = Polygon(poly1_points)
        poly2 = Polygon(poly2_points)
        
        if not poly1.is_valid or not poly2.is_valid:
            return 0.0
        
        intersection = poly1.intersection(poly2).area
        union = poly1.union(poly2).area
        
        return intersection / union if union > 0 else 0.0
    except:
        return 0.0


class DetectionMetrics:
    """Metrics for text detection evaluation."""
    
    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        self.reset()
    
    def reset(self):
        """Reset metrics state."""
        self.tp = 0  # True positives
        self.fp = 0  # False positives
        self.fn = 0  # False negatives
    
    def update(self, pred_boxes: List[Tuple], gt_boxes: List[Tuple]):
        """
        Update metrics with predictions and ground truth.
        
        Args:
            pred_boxes: List of predicted bounding boxes
            gt_boxes: List of ground truth bounding boxes
        """
        if len(gt_boxes) == 0:
            self.fp += len(pred_boxes)
            return
        
        if len(pred_boxes) == 0:
            self.fn += len(gt_boxes)
            return
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)))
        for i, pred_box in enumerate(pred_boxes):
            for j, gt_box in enumerate(gt_boxes):
                iou_matrix[i, j] = calculate_iou(pred_box, gt_box)
        
        # Match predictions to ground truth
        matched_gt = set()
        matched_pred = set()
        
        # Find matches above threshold
        for i in range(len(pred_boxes)):
            for j in range(len(gt_boxes)):
                if iou_matrix[i, j] >= self.iou_threshold and j not in matched_gt:
                    matched_gt.add(j)
                    matched_pred.add(i)
                    self.tp += 1
                    break
        
        # Count false positives and false negatives
        self.fp += len(pred_boxes) - len(matched_pred)
        self.fn += len(gt_boxes) - len(matched_gt)
    
    def compute(self) -> Dict[str, float]:
        """Compute final metrics."""
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': self.tp,
            'fp': self.fp,
            'fn': self.fn
        }


class RecognitionMetrics:
    """Metrics for text recognition evaluation."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset metrics state."""
        self.total_chars = 0
        self.correct_chars = 0
        self.total_words = 0
        self.correct_words = 0
        self.total_sequences = 0
        self.correct_sequences = 0
    
    def update(self, pred_texts: List[str], gt_texts: List[str]):
        """
        Update metrics with predictions and ground truth.
        
        Args:
            pred_texts: List of predicted text strings
            gt_texts: List of ground truth text strings
        """
        for pred, gt in zip(pred_texts, gt_texts):
            self._update_single(pred, gt)
    
    def _update_single(self, pred_text: str, gt_text: str):
        """Update metrics for a single text pair."""
        # Sequence-level accuracy
        self.total_sequences += 1
        if pred_text == gt_text:
            self.correct_sequences += 1
        
        # Word-level accuracy
        pred_words = pred_text.split()
        gt_words = gt_text.split()
        
        for i in range(max(len(pred_words), len(gt_words))):
            self.total_words += 1
            if i < len(pred_words) and i < len(gt_words) and pred_words[i] == gt_words[i]:
                self.correct_words += 1
        
        # Character-level accuracy
        for i in range(max(len(pred_text), len(gt_text))):
            self.total_chars += 1
            if i < len(pred_text) and i < len(gt_text) and pred_text[i] == gt_text[i]:
                self.correct_chars += 1
    
    def compute(self) -> Dict[str, float]:
        """Compute final metrics."""
        char_accuracy = self.correct_chars / self.total_chars if self.total_chars > 0 else 0.0
        word_accuracy = self.correct_words / self.total_words if self.total_words > 0 else 0.0
        sequence_accuracy = self.correct_sequences / self.total_sequences if self.total_sequences > 0 else 0.0
        
        return {
            'character_accuracy': char_accuracy,
            'word_accuracy': word_accuracy,
            'sequence_accuracy': sequence_accuracy,
            'total_chars': self.total_chars,
            'correct_chars': self.correct_chars,
            'total_words': self.total_words,
            'correct_words': self.correct_words,
            'total_sequences': self.total_sequences,
            'correct_sequences': self.correct_sequences
        }


def edit_distance(s1: str, s2: str) -> int:
    """
    Calculate edit distance (Levenshtein distance) between two strings.
    
    Args:
        s1: First string
        s2: Second string
        
    Returns:
        int: Edit distance
    """
    m, n = len(s1), len(s2)
    
    # Create DP table
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    # Initialize base cases
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    # Fill DP table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(
                    dp[i-1][j],    # deletion
                    dp[i][j-1],    # insertion
                    dp[i-1][j-1]   # substitution
                )
    
    return dp[m][n]


def normalized_edit_distance(pred_text: str, gt_text: str) -> float:
    """
    Calculate normalized edit distance.
    
    Args:
        pred_text: Predicted text
        gt_text: Ground truth text
        
    Returns:
        float: Normalized edit distance (0 = perfect match, 1 = completely different)
    """
    ed = edit_distance(pred_text, gt_text)
    max_len = max(len(pred_text), len(gt_text))
    return ed / max_len if max_len > 0 else 0.0


class EndToEndMetrics:
    """End-to-end evaluation metrics for complete OCR pipeline."""
    
    def __init__(self, detection_threshold: float = 0.5):
        self.detection_metrics = DetectionMetrics(detection_threshold)
        self.recognition_metrics = RecognitionMetrics()
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.detection_metrics.reset()
        self.recognition_metrics.reset()
        self.total_edit_distance = 0
        self.total_comparisons = 0
    
    def update(self, 
               pred_boxes: List[Tuple], 
               pred_texts: List[str],
               gt_boxes: List[Tuple], 
               gt_texts: List[str]):
        """
        Update end-to-end metrics.
        
        Args:
            pred_boxes: Predicted bounding boxes
            pred_texts: Predicted text strings
            gt_boxes: Ground truth bounding boxes
            gt_texts: Ground truth text strings
        """
        # Update detection metrics
        self.detection_metrics.update(pred_boxes, gt_boxes)
        
        # Update recognition metrics (for matched detections)
        # This is a simplified approach - in practice, you'd need to match
        # detected boxes to ground truth boxes first
        if len(pred_texts) > 0 and len(gt_texts) > 0:
            self.recognition_metrics.update(pred_texts, gt_texts)
            
            # Calculate edit distance
            for pred, gt in zip(pred_texts, gt_texts):
                self.total_edit_distance += edit_distance(pred, gt)
                self.total_comparisons += 1
    

    def compute(self) -> Dict[str, Any]:
        """Compute all metrics."""
        detection_results = self.detection_metrics.compute()
        recognition_results = self.recognition_metrics.compute()
        
        avg_edit_distance = (self.total_edit_distance / self.total_comparisons 
                           if self.total_comparisons > 0 else 0.0)
        
        return {
            'detection': detection_results,
            'recognition': recognition_results,
            'average_edit_distance': avg_edit_distance,
            'end_to_end_f1': (detection_results['f1'] + recognition_results['sequence_accuracy']) / 2
        }


# Utility functions for evaluation
def detection_metrics(pred_boxes: List[Tuple], gt_boxes: List[Tuple], iou_threshold: float = 0.5) -> Dict:
    """Quick function to calculate detection metrics."""
    metrics = DetectionMetrics(iou_threshold)
    metrics.update(pred_boxes, gt_boxes)
    return metrics.compute()


def recognition_metrics(pred_texts: List[str], gt_texts: List[str]) -> Dict:
    """Quick function to calculate recognition metrics."""
    metrics = RecognitionMetrics()
    metrics.update(pred_texts, gt_texts)
    return metrics.compute()


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics calculations...")
    
    # Test detection metrics
    pred_boxes = [(10, 10, 50, 30), (60, 20, 100, 40)]
    gt_boxes = [(12, 12, 52, 32), (58, 18, 98, 38)]
    det_results = detection_metrics(pred_boxes, gt_boxes)
    print(f"Detection metrics: {det_results}")
    
    # Test recognition metrics
    pred_texts = ["hello world", "test string"]
    gt_texts = ["hello world", "test string"]
    rec_results = recognition_metrics(pred_texts, gt_texts)
    print(f"Recognition metrics: {rec_results}")
    
    print("Metrics testing completed!")
