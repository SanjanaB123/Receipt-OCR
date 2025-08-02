"""
Image preprocessing utilities for OCR pipeline.
"""
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms


def preprocess_image(image, target_size=(640, 640), grayscale=False):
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


def augment_image(image, augmentation_config):
    """
    Apply data augmentation to image.
    
    Args:
        image (numpy.ndarray): Input image
        augmentation_config (dict): Augmentation parameters
        
    Returns:
        numpy.ndarray: Augmented image
    """
    # TODO: Implement data augmentation
    # - Random rotation
    # - Random brightness/contrast
    # - Random noise
    # - Perspective transformation
    pass


def crop_text_regions(image, bboxes):
    """
    Crop text regions from image based on bounding boxes.
    
    Args:
        image (numpy.ndarray): Input image
        bboxes (list): List of bounding boxes [(x1, y1, x2, y2), ...]
        
    Returns:
        list: List of cropped images
    """
    crops = []
    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        # Ensure coordinates are within image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        crop = image[y1:y2, x1:x2]
        crops.append(crop)
    
    return crops


def normalize_receipt_image(image):
    """
    Normalize receipt image to improve OCR accuracy.
    
    Args:
        image (numpy.ndarray): Input receipt image
        
    Returns:
        numpy.ndarray: Normalized image
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    
    # Apply binary thresholding
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return binary


def correct_skew(image):
    """
    Correct skew in receipt images.
    
    Args:
        image (numpy.ndarray): Input image
        
    Returns:
        numpy.ndarray: Deskewed image
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Apply edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Detect lines using Hough transform
    lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
    
    if lines is not None:
        # Calculate average angle
        angles = []
        for rho, theta in lines[:, 0]:
            angle = theta * 180 / np.pi - 90
            angles.append(angle)
        
        # Get median angle for robustness
        skew_angle = np.median(angles)
        
        # Rotate image to correct skew
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, float(skew_angle), 1.0)
        corrected = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        
        return corrected
    
    return image


# Data transforms for training
def get_detection_transforms(train=True):
    """Get data transforms for detection model."""
    if train:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_recognition_transforms(train=True):
    """Get data transforms for recognition model."""
    if train:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1]
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])


if __name__ == "__main__":
    # Test preprocessing functions
    import matplotlib.pyplot as plt
    
    # Load a sample image (placeholder)
    # image = cv2.imread('sample_receipt.jpg')
    # processed = preprocess_image(image)
    # print(f"Original shape: {image.shape}, Processed shape: {processed.shape}")
    
    print("Image preprocessing utilities loaded successfully")
