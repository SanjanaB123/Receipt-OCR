"""
Main inference pipeline that combines text detection and recognition.
"""

import cv2
import torch
import json
import argparse
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.dbnet import DBNet
from models.crnn import CRNN
from preprocessing.image_utils import preprocess_image
from postprocessing.text_parser import ReceiptParser


class OCRPipeline:
    """Complete OCR pipeline for receipt processing."""
    
    def __init__(self, detection_model_path, recognition_model_path, device='cpu'):
        self.device = torch.device(device)
        
        # Load detection model using compatible implementation
        from create_compatible_checkpoints import create_compatible_dbnet
        self.detection_model = create_compatible_dbnet()
        detection_checkpoint = torch.load(detection_model_path, map_location=device)
        self.detection_model.load_state_dict(detection_checkpoint['model_state_dict'])
        self.detection_model.to(self.device)
        self.detection_model.eval()
        
        # Load recognition model using compatible implementation
        from create_compatible_checkpoints import create_compatible_crnn
        self.recognition_model = create_compatible_crnn()
        recognition_checkpoint = torch.load(recognition_model_path, map_location=device)
        self.recognition_model.load_state_dict(recognition_checkpoint['model_state_dict'])
        self.recognition_model.to(self.device)
        self.recognition_model.eval()
        
        # Initialize parser
        self.parser = ReceiptParser()
    
    def detect_text_regions(self, image):
        """
        Detect text regions in the image using DBNet.
        
        Args:
            image (numpy.ndarray): Input image
            
        Returns:
            list: List of bounding boxes [(x1, y1, x2, y2), ...]
        """
        # Preprocess image for detection
        processed_image = preprocess_image(image, target_size=(640, 640))
        
        with torch.no_grad():
            # Convert to tensor and add batch dimension
            image_tensor = torch.from_numpy(processed_image).unsqueeze(0).to(self.device)
            
            # Get detection results
            detection_output = self.detection_model(image_tensor)
            
            # Post-process to get bounding boxes
            bboxes = self._postprocess_detection(detection_output, image.shape)
        
        return bboxes
    
    def recognize_text(self, image_crops):
        """
        Recognize text in cropped image regions using CRNN.
        
        Args:
            image_crops (list): List of cropped images
            
        Returns:
            list: List of recognized text strings
        """
        recognized_texts = []
        
        with torch.no_grad():
            for crop in image_crops:
                # Preprocess crop for recognition
                processed_crop = preprocess_image(crop, target_size=(128, 32), grayscale=True)
                crop_tensor = torch.from_numpy(processed_crop).unsqueeze(0).to(self.device)
                
                # Get recognition output
                recognition_output = self.recognition_model(crop_tensor)
                
                # Decode CTC output to text
                text = self._decode_ctc_output(recognition_output)
                recognized_texts.append(text)
        
        return recognized_texts
    
    def process_receipt(self, image_path, output_path=None):
        """
        Process a complete receipt image.
        
        Args:
            image_path (str): Path to receipt image
            output_path (str, optional): Path to save results
            
        Returns:
            dict: Structured receipt data
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image at path: {image_path}")
        
        # Step 1: Detect text regions
        print("Detecting text regions...")
        bboxes = self.detect_text_regions(image)
        
        # Step 2: Extract text crops
        text_crops = []
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            crop = image[y1:y2, x1:x2]
            text_crops.append(crop)
        
        # Step 3: Recognize text
        print("Recognizing text...")
        recognized_texts = self.recognize_text(text_crops)
        
        # Step 4: Parse and structure the results
        print("Parsing receipt structure...")
        structured_data = self.parser.parse_receipt(recognized_texts, bboxes)
        
        # Step 5: Save results
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(structured_data, f, indent=2)
        
        return structured_data
    
    def _postprocess_detection(self, detection_output, original_shape):
        """Post-process detection output to get bounding boxes."""
        # TODO: Implement detection post-processing
        # This should convert probability maps to bounding boxes
        # For now, return an empty list to avoid NoneType errors
        return []
    
    def _decode_ctc_output(self, recognition_output):
        """Decode CTC output to text string."""
        # TODO: Implement CTC decoding
        # This should convert logits to readable text
        pass


def main():
    parser = argparse.ArgumentParser(description='OCR Pipeline for Receipt Processing')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--detection_model', type=str, required=True, help='Path to detection model')
    parser.add_argument('--recognition_model', type=str, required=True, help='Path to recognition model')
    parser.add_argument('--output', type=str, help='Output JSON file path')
    parser.add_argument('--device', type=str, default='cpu', help='Device to use (cpu/cuda)')
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = OCRPipeline(
        detection_model_path=args.detection_model,
        recognition_model_path=args.recognition_model,
        device=args.device
    )
    
    # Process receipt
    results = pipeline.process_receipt(args.image, args.output)
    
    # Print results
    print("\nRecognized Receipt Data:")
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
