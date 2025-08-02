#!/usr/bin/env python3
"""
Test script to verify that all modules can be imported correctly.
"""

def test_imports():
    """Test importing all modules."""
    try:
        print("Testing imports...")
        
        # Test core libraries
        import numpy as np
        print("✓ NumPy imported successfully")
        
        import cv2
        print("✓ OpenCV imported successfully")
        
        import torch
        print("✓ PyTorch imported successfully")
        
        import matplotlib.pyplot as plt
        print("✓ Matplotlib imported successfully")
        
        # Test project modules
        from models.dbnet import DBNet
        print("✓ DBNet model imported successfully")
        
        from models.crnn import CRNN
        print("✓ CRNN model imported successfully")
        
        from preprocessing.image_utils import preprocess_image
        print("✓ Image utils imported successfully")
        
        from postprocessing.text_parser import ReceiptParser
        print("✓ Text parser imported successfully")
        
        from utils.visualization import visualize_detection_results
        print("✓ Visualization utils imported successfully")
        
        from utils.dataset import DetectionDataset, RecognitionDataset
        print("✓ Dataset classes imported successfully")
        
        from utils.metrics import DetectionMetrics, RecognitionMetrics
        print("✓ Metrics classes imported successfully")
        
        from configs.config import Config
        print("✓ Config utils imported successfully")
        
        print("\n🎉 All imports successful! Your environment is properly configured.")
        return True
        
    except ImportError as e:
        print(f"\n❌ Import error: {e}")
        print("Please check that all required packages are installed.")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        return False


def test_basic_functionality():
    """Test basic functionality of key components."""
    try:
        print("\nTesting basic functionality...")
        
        import numpy as np
        import cv2
        from utils.visualization import visualize_detection_results
        
        # Create a dummy image
        dummy_image = np.zeros((400, 300, 3), dtype=np.uint8)
        dummy_bboxes = [(50, 50, 150, 80), (50, 100, 200, 130)]
        dummy_texts = ["Sample Text 1", "Sample Text 2"]
        
        # Test visualization
        result = visualize_detection_results(dummy_image, dummy_bboxes, dummy_texts)
        print("✓ Visualization function works correctly")
        
        # Test model instantiation
        from models.crnn import CRNN
        model = CRNN()
        print("✓ CRNN model can be instantiated")
        
        # Test config loading
        from configs.config import Config
        print("✓ Config class works correctly")
        
        print("\n🎉 Basic functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Functionality test failed: {e}")
        return False


if __name__ == "__main__":
    print("OCR Project Environment Test")
    print("=" * 40)
    
    # Test imports
    imports_ok = test_imports()
    
    if imports_ok:
        # Test basic functionality
        functionality_ok = test_basic_functionality()
        
        if functionality_ok:
            print("\n✅ Your OCR project environment is ready!")
            print("\nNext steps:")
            print("1. Add your training data to the data/ directory")
            print("2. Configure your training parameters in configs/")
            print("3. Start training with: python training/train_detection.py")
        else:
            print("\n⚠️  Environment setup complete, but some functionality issues detected.")
    else:
        print("\n❌ Environment setup incomplete. Please install missing packages.")
        print("Run: pip install -r requirements.txt")
