#!/usr/bin/env python3
"""
Quick demo to run receipt OCR evaluation with your SROIE data.
This shows how the metrics system works with your actual data structure.
"""

import sys
import os
sys.path.append('/Users/sanjana/Desktop/uni/SML/term-project')

from evaluation.metrics import EndToEndMetrics, format_metrics_report
import cv2
import numpy as np
from pathlib import Path

def demo_evaluation_with_your_data():
    """Demo evaluation using your SROIE data structure."""
    
    print("🚀 Receipt OCR Evaluation Demo")
    print("="*50)
    
    # Check your data
    train_img_dir = Path("data/sroie/train/img")
    test_img_dir = Path("data/sroie/test/img")
    
    print(f"Training images: {len(list(train_img_dir.glob('*.jpg')))}")
    print(f"Test images: {len(list(test_img_dir.glob('*.jpg')))}")
    
    # Initialize metrics for target tracking
    metrics = EndToEndMetrics(iou_threshold=0.5)
    
    # Simulate some results to show how metrics work
    print("\n📊 Simulating OCR Results...")
    
    # Simulate detection results (these would come from your trained models)
    batch_predictions = {
        'detection_boxes': [
            [[100, 50, 200, 80], [150, 100, 250, 130]],  # Sample 1
            [[75, 40, 175, 70], [120, 90, 220, 120]]     # Sample 2
        ],
        'recognition_texts': [
            ["RECEIPT", "TOTAL $12.34"],
            ["STORE", "TAX $1.23"]
        ],
        'entities': [
            {'company': 'Test Store', 'total': '$12.34'},
            {'company': 'Another Store', 'total': '$1.23'}
        ]
    }
    
    # Simulate ground truth
    batch_ground_truth = {
        'gt_boxes': [
            [[95, 45, 205, 85], [145, 95, 255, 135]],    # Sample 1 GT
            [[70, 35, 180, 75], [115, 85, 225, 125]]     # Sample 2 GT
        ],
        'gt_texts': [
            ["RECEIPT", "TOTAL $12.34"],
            ["STORE", "TAX $1.23"]
        ],
        'gt_entities': [
            {'company': 'Test Store', 'total': '$12.34'},
            {'company': 'Another Store', 'total': '$1.23'}
        ]
    }
    
    # Update metrics
    metrics.update(batch_predictions, batch_ground_truth)
    
    # Compute results
    results = metrics.compute()
    
    # Display comprehensive report
    report = format_metrics_report(results)
    print(f"\n{report}")
    
    # Check target achievement
    detection_iou = results['summary']['detection_iou']
    char_accuracy = results['summary']['character_accuracy']
    
    print("\n🎯 TARGET PROGRESS:")
    print(f"Current Detection IoU: {detection_iou:.3f} (Target: ≥0.85)")
    print(f"Current Char Accuracy: {char_accuracy:.3f} (Target: ≥0.90)")
    
    if results['targets_met']['overall_target']:
        print("🎉 TARGETS ACHIEVED!")
    else:
        print("⏳ Continue training to reach targets...")
        
        gap_detection = max(0, 0.85 - detection_iou)
        gap_recognition = max(0, 0.90 - char_accuracy)
        
        if gap_detection > 0:
            print(f"   Need {gap_detection:.3f} more IoU for detection target")
        if gap_recognition > 0:
            print(f"   Need {gap_recognition:.3f} more accuracy for recognition target")
    
    return results

def show_data_structure():
    """Show your actual data structure."""
    print("\n📁 YOUR DATA STRUCTURE:")
    print("data/sroie/")
    print("├── train/")
    print("│   ├── img/     (626 receipt images)")
    print("│   ├── box/     (626 annotation files)")
    print("│   └── entities/ (626 entity files)")
    print("└── test/")
    print("    ├── img/     (347 receipt images)")
    print("    ├── box/     (347 annotation files)")
    print("    └── entities/ (347 entity files)")

def show_next_steps():
    """Show what to do next."""
    print("\n🚀 NEXT STEPS TO ACHIEVE YOUR TARGETS:")
    print("\n1. **Train Detection Model:**")
    print("   python training/train_detection.py --data_path data/sroie/train")
    
    print("\n2. **Train Recognition Model:**")
    print("   python training/train_recognition.py --data_path data/sroie/train")
    
    print("\n3. **Run Enhanced Training:**")
    print("   python training/enhanced_train.py --config configs/enhanced_training_config.yaml")
    
    print("\n4. **Evaluate Results:**")
    print("   python evaluation/evaluate.py --config configs/evaluation_config.yaml")
    
    print("\n5. **Monitor Progress:**")
    print("   - Watch for IoU ≥ 0.85 for detection")
    print("   - Watch for Character Accuracy ≥ 0.90 for recognition")
    print("   - The system will automatically save best models")

if __name__ == "__main__":
    # Show your data structure
    show_data_structure()
    
    # Run evaluation demo
    demo_results = demo_evaluation_with_your_data()
    
    # Show next steps
    show_next_steps()
    
    print(f"\n✅ Demo completed! Your project is ready to achieve:")
    print(f"   🎯 >85% IoU Detection")
    print(f"   🎯 >90% Character Accuracy")
    print(f"   🎯 Structured Receipt Entity Extraction")
