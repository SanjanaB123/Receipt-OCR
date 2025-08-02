"""
Enhanced evaluation script for receipt OCR system.
Focuses on achieving >85% IoU detection and >90% character accuracy targets.
"""

import os
import sys
import torch
import yaml
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.dbnet import DBNet
from models.crnn import CRNN
from utils.dataset import DetectionDataset, RecognitionDataset
from evaluation.metrics import EndToEndMetrics, format_metrics_report
from tools.sroie_utils import SROIEDataset
from inference.pipeline import OCRPipeline


class ReceiptOCREvaluator:
    """Comprehensive evaluator for receipt OCR system."""
    
    def __init__(self, config_path: str):
        """Initialize evaluator with configuration."""
        self.config = self._load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize models
        self.detection_model = self._load_detection_model()
        self.recognition_model = self._load_recognition_model()
        
        # Initialize pipeline
        detection_checkpoint = self.config['detection']['checkpoint']
        recognition_checkpoint = self.config['recognition']['checkpoint']
        
        self.pipeline = OCRPipeline(
            detection_model_path=detection_checkpoint,
            recognition_model_path=recognition_checkpoint,
            device=str(self.device)
        )
        
        # Initialize metrics
        self.metrics = EndToEndMetrics(
            iou_threshold=self.config.get('evaluation', {}).get('iou_threshold', 0.5)
        )
    
    def _load_config(self, config_path: str) -> dict:
        """Load evaluation configuration."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _load_detection_model(self):
        """Load trained detection model."""
        model_config = self.config['detection']['model']
        
        # Use a compatible model implementation for evaluation
        from create_compatible_checkpoints import create_compatible_dbnet
        model = create_compatible_dbnet()
        
        # Load checkpoint
        checkpoint_path = self.config['detection']['checkpoint']
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded detection model from {checkpoint_path}")
        else:
            print(f"Warning: Detection checkpoint not found at {checkpoint_path}")
        
        model.to(self.device)
        model.eval()
        return model
    
    def _load_recognition_model(self):
        """Load trained recognition model."""
        model_config = self.config['recognition']['model']
        
        # Use a compatible model implementation for evaluation
        from create_compatible_checkpoints import create_compatible_crnn
        model = create_compatible_crnn()
        
        # Load checkpoint
        checkpoint_path = self.config['recognition']['checkpoint']
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded recognition model from {checkpoint_path}")
        else:
            print(f"Warning: Recognition checkpoint not found at {checkpoint_path}")
        
        model.to(self.device)
        model.eval()
        return model
    
    def evaluate_sroie(self) -> dict:
        """Evaluate on SROIE test set."""
        print("Evaluating on SROIE dataset...")
        
        # Load SROIE dataset
        sroie_dataset = SROIEDataset(self.config['data']['sroie_path'])
        test_annotations = sroie_dataset.load_annotations('test')
        
        self.metrics.reset()
        
        for annotation in tqdm(test_annotations, desc="Evaluating SROIE"):
            # Run inference
            image_path = annotation['image_path']
            result = self.pipeline.process_receipt(image_path)
            
            # Prepare predictions
            predictions = {
                'detection_boxes': [result['detection']['boxes']],
                'recognition_texts': [result['recognition']['texts']],
                'entities': [result.get('entities', {})]
            }
            
            # Prepare ground truth
            gt_boxes = [region['bbox'] for region in annotation['text_regions']]
            gt_texts = [region['transcription'] for region in annotation['text_regions']]
            
            ground_truth = {
                'gt_boxes': [gt_boxes],
                'gt_texts': [gt_texts],
                'gt_entities': [annotation.get('entities', {})]
            }
            
            # Update metrics
            self.metrics.update(predictions, ground_truth)
        
        return self.metrics.compute()
    
    def evaluate_custom_dataset(self, dataset_path: str) -> dict:
        """Evaluate on custom dataset."""
        print(f"Evaluating on custom dataset: {dataset_path}")
        
        # Implementation for custom dataset evaluation
        # This would depend on the specific format of your custom dataset
        
        return {}
    
    def benchmark_performance(self) -> dict:
        """Benchmark inference performance."""
        print("Benchmarking inference performance...")
        
        import time
        
        # Test image sizes
        test_sizes = [(640, 640), (800, 800), (1024, 1024)]
        performance_results = {}
        
        for size in test_sizes:
            # Create dummy image
            dummy_image = torch.randn(1, 3, size[0], size[1]).to(self.device)
            
            # Warm up
            for _ in range(5):
                with torch.no_grad():
                    _ = self.detection_model(dummy_image)
            
            # Benchmark detection
            times = []
            for _ in range(20):
                start_time = time.time()
                with torch.no_grad():
                    _ = self.detection_model(dummy_image)
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                times.append(time.time() - start_time)
            
            avg_time = sum(times) / len(times)
            fps = 1.0 / avg_time
            
            performance_results[f"{size[0]}x{size[1]}"] = {
                'avg_inference_time': avg_time,
                'fps': fps,
                'memory_usage': torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0
            }
        
        return performance_results
    
    def analyze_failure_cases(self, results: dict, output_dir: str):
        """Analyze and save failure cases for improvement."""
        print("Analyzing failure cases...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Analysis based on metrics
        detection_metrics = results['detection']
        recognition_metrics = results['recognition']
        
        failure_analysis = {
            'detection_issues': {
                'low_precision': detection_metrics['precision'] < 0.8,
                'low_recall': detection_metrics['recall'] < 0.8,
                'low_iou': detection_metrics['avg_iou'] < 0.85
            },
            'recognition_issues': {
                'low_char_accuracy': recognition_metrics['character_accuracy'] < 0.9,
                'low_word_accuracy': recognition_metrics['word_accuracy'] < 0.8,
                'high_edit_distance': recognition_metrics['avg_char_edit_distance'] > 2.0
            },
            'recommendations': []
        }
        
        # Generate recommendations
        if failure_analysis['detection_issues']['low_iou']:
            failure_analysis['recommendations'].append(
                "Consider: 1) More aggressive data augmentation, 2) Longer training, 3) Different backbone architecture"
            )
        
        if failure_analysis['recognition_issues']['low_char_accuracy']:
            failure_analysis['recommendations'].append(
                "Consider: 1) Curriculum learning, 2) Character-level augmentation, 3) Attention mechanism"
            )
        
        # Save analysis
        with open(os.path.join(output_dir, 'failure_analysis.json'), 'w') as f:
            json.dump(failure_analysis, f, indent=2)
        
        return failure_analysis
    
    def generate_improvement_suggestions(self, results: dict) -> list:
        """Generate specific suggestions for improvement."""
        suggestions = []
        
        detection_iou = results['summary']['detection_iou']
        char_accuracy = results['summary']['character_accuracy']
        
        if detection_iou < 0.85:
            gap = 0.85 - detection_iou
            suggestions.append(f"Detection IoU is {detection_iou:.3f}, need {gap:.3f} improvement:")
            suggestions.append("  - Increase training data with more diverse receipt layouts")
            suggestions.append("  - Use stronger data augmentation (rotation, perspective)")
            suggestions.append("  - Try FPN or Feature Pyramid Networks")
            suggestions.append("  - Implement focal loss for hard negative mining")
        
        if char_accuracy < 0.90:
            gap = 0.90 - char_accuracy
            suggestions.append(f"Character accuracy is {char_accuracy:.3f}, need {gap:.3f} improvement:")
            suggestions.append("  - Implement attention mechanism in CRNN")
            suggestions.append("  - Use synthetic data generation for rare characters")
            suggestions.append("  - Apply character-level data augmentation")
            suggestions.append("  - Consider transformer-based recognition (TrOCR)")
        
        if results['summary']['entity_f1'] < 0.8:
            suggestions.append("Entity extraction needs improvement:")
            suggestions.append("  - Implement NER post-processing")
            suggestions.append("  - Use rule-based entity validation")
            suggestions.append("  - Train domain-specific language models")
        
        return suggestions


def main():
    parser = argparse.ArgumentParser(description='Evaluate Receipt OCR System')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to evaluation configuration file')
    parser.add_argument('--output-dir', type=str, default='evaluation/results',
                       help='Output directory for results')
    parser.add_argument('--benchmark', action='store_true',
                       help='Run performance benchmark')
    parser.add_argument('--analyze-failures', action='store_true',
                       help='Analyze failure cases')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize evaluator
    evaluator = ReceiptOCREvaluator(args.config)
    
    # Run evaluation
    print("Starting comprehensive evaluation...")
    results = evaluator.evaluate_sroie()
    
    # Generate report
    report = format_metrics_report(results)
    print(report)
    
    # Save results
    with open(os.path.join(args.output_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    with open(os.path.join(args.output_dir, 'evaluation_report.txt'), 'w') as f:
        f.write(report)
    
    # Generate improvement suggestions
    suggestions = evaluator.generate_improvement_suggestions(results)
    print("\nIMPROVEMENT SUGGESTIONS:")
    for suggestion in suggestions:
        print(suggestion)
    
    with open(os.path.join(args.output_dir, 'improvement_suggestions.txt'), 'w') as f:
        f.write('\n'.join(suggestions))
    
    # Optional benchmarking
    if args.benchmark:
        performance_results = evaluator.benchmark_performance()
        with open(os.path.join(args.output_dir, 'performance_benchmark.json'), 'w') as f:
            json.dump(performance_results, f, indent=2)
        print("Performance benchmark saved.")
    
    # Optional failure analysis
    if args.analyze_failures:
        failure_analysis = evaluator.analyze_failure_cases(results, args.output_dir)
        print("Failure analysis completed.")
    
    # Check if targets are met
    targets_met = results['targets_met']
    if targets_met['overall_target']:
        print("\n🎉 CONGRATULATIONS! All targets achieved!")
        print(f"✓ Detection IoU: {results['summary']['detection_iou']:.3f} ≥ 0.85")
        print(f"✓ Character Accuracy: {results['summary']['character_accuracy']:.3f} ≥ 0.90")
    else:
        print("\n⚠️  Targets not yet achieved. See improvement suggestions above.")
        if not targets_met['detection_iou_target']:
            print(f"✗ Detection IoU: {results['summary']['detection_iou']:.3f} < 0.85")
        if not targets_met['character_accuracy_target']:
            print(f"✗ Character Accuracy: {results['summary']['character_accuracy']:.3f} < 0.90")


if __name__ == '__main__':
    main()
