"""
Visualization utilities for OCR results.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.figure import Figure
from typing import List, Tuple, Dict, Optional
import json


def visualize_detection_results(image: np.ndarray, 
                               bboxes: List[Tuple], 
                               texts: Optional[List[str]] = None,
                               save_path: Optional[str] = None) -> np.ndarray:
    """
    Visualize text detection results on image.
    
    Args:
        image: Input image
        bboxes: List of bounding boxes [(x1, y1, x2, y2), ...]
        texts: Optional list of recognized texts
        save_path: Optional path to save the visualization
        
    Returns:
        np.ndarray: Image with visualizations
    """
    # Create a copy of the image
    vis_image = image.copy()
    
    # Draw bounding boxes
    for i, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        
        # Draw rectangle
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Add text label if available
        if texts and i < len(texts):
            text = texts[i]
            # Put text above the box
            text_y = max(y1 - 5, 15)
            cv2.putText(vis_image, text, (x1, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Save if path provided
    if save_path:
        cv2.imwrite(save_path, vis_image)
    
    return vis_image


def visualize_training_batch(images: List[np.ndarray], 
                           targets: List[Dict],
                           predictions: Optional[List[Dict]] = None,
                           max_images: int = 4) -> Figure:
    """
    Visualize a training batch with ground truth and predictions.
    
    Args:
        images: List of images
        targets: List of target dictionaries
        predictions: Optional list of predictions
        max_images: Maximum number of images to show
        
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    num_images = min(len(images), max_images)
    
    if predictions:
        fig, axes = plt.subplots(2, num_images, figsize=(15, 8))
        if num_images == 1:
            axes = axes.reshape(2, 1)
    else:
        fig, axes = plt.subplots(1, num_images, figsize=(15, 4))
        if num_images == 1:
            axes = np.array([axes])
    
    for i in range(num_images):
        image = images[i]
        
        # Show original image with ground truth
        if predictions:
            ax = axes[0, i] if num_images > 1 else axes[0]
        else:
            ax = axes[i] if num_images > 1 else axes[0]
        
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Ground Truth {i+1}')
        ax.axis('off')
        
        # Draw ground truth boxes if available
        if 'bboxes' in targets[i]:
            for bbox in targets[i]['bboxes']:
                x1, y1, x2, y2 = bbox
                rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='g', facecolor='none')
                ax.add_patch(rect)
        
        # Show predictions if available
        if predictions:
            ax = axes[1, i] if num_images > 1 else axes[1]
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(f'Predictions {i+1}')
            ax.axis('off')
            
            if 'bboxes' in predictions[i]:
                for bbox in predictions[i]['bboxes']:
                    x1, y1, x2, y2 = bbox
                    rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                           linewidth=2, edgecolor='r', facecolor='none')
                    ax.add_patch(rect)
    
    plt.tight_layout()
    return fig


def visualize_recognition_results(image_crops: List[np.ndarray],
                                pred_texts: List[str],
                                gt_texts: Optional[List[str]] = None,
                                save_path: Optional[str] = None) -> Figure:
    """
    Visualize text recognition results.
    
    Args:
        image_crops: List of cropped text images
        pred_texts: List of predicted texts
        gt_texts: Optional list of ground truth texts
        save_path: Optional path to save the visualization
        
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    num_crops = len(image_crops)
    cols = min(4, num_crops)
    rows = (num_crops + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    
    # Handle different subplot configurations
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])
    
    for i in range(num_crops):
        row = i // cols
        col = i % cols
        
        ax = axes[row][col] if rows > 1 or cols > 1 else axes[0][0]
        
        # Show image crop
        if len(image_crops[i].shape) == 3:
            ax.imshow(cv2.cvtColor(image_crops[i], cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(image_crops[i], cmap='gray')
        
        # Create title with prediction and ground truth
        title = f"Pred: '{pred_texts[i]}'"
        if gt_texts and i < len(gt_texts):
            title += f"\nGT: '{gt_texts[i]}'"
            # Color code based on correctness
            color = 'green' if pred_texts[i] == gt_texts[i] else 'red'
            ax.set_title(title, color=color, fontsize=8)
        else:
            ax.set_title(title, fontsize=8)
        
        ax.axis('off')
    
    # Hide empty subplots
    for i in range(num_crops, rows * cols):
        row = i // cols
        col = i % cols
        ax = axes[row][col] if rows > 1 or cols > 1 else axes[0][0]
        ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def visualize_receipt_structure(receipt_data: Dict, 
                               original_image: Optional[np.ndarray] = None,
                               save_path: Optional[str] = None) -> Figure:
    """
    Visualize structured receipt data.
    
    Args:
        receipt_data: Structured receipt data dictionary
        original_image: Optional original receipt image
        save_path: Optional path to save the visualization
        
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    if original_image is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))
        
        # Show original image
        ax1.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        ax1.set_title('Original Receipt')
        ax1.axis('off')
        
        # Show structured data
        ax = ax2
    else:
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Create text visualization of structured data
    ax.axis('off')
    
    # Format the receipt data as text
    text_lines = []
    
    # Store info
    if 'store_info' in receipt_data:
        store_info = receipt_data['store_info']
        if store_info.get('name'):
            text_lines.append(f"Store: {store_info['name']}")
        if store_info.get('address'):
            text_lines.append(f"Address: {store_info['address']}")
    
    text_lines.append("")  # Empty line
    
    # Transaction info
    if 'transaction_info' in receipt_data:
        trans_info = receipt_data['transaction_info']
        if trans_info.get('date'):
            text_lines.append(f"Date: {trans_info['date']}")
        if trans_info.get('time'):
            text_lines.append(f"Time: {trans_info['time']}")
    
    text_lines.append("")  # Empty line
    text_lines.append("ITEMS:")
    text_lines.append("-" * 40)
    
    # Items
    if 'items' in receipt_data:
        for item in receipt_data['items']:
            name = item.get('name', 'Unknown')
            qty = item.get('quantity', 1)
            price = item.get('total_price', 0)
            text_lines.append(f"{name} (x{qty}): ${price:.2f}")
    
    text_lines.append("-" * 40)
    
    # Totals
    if 'totals' in receipt_data:
        totals = receipt_data['totals']
        if totals.get('subtotal'):
            text_lines.append(f"Subtotal: ${totals['subtotal']:.2f}")
        if totals.get('tax'):
            text_lines.append(f"Tax: ${totals['tax']:.2f}")
        if totals.get('total'):
            text_lines.append(f"TOTAL: ${totals['total']:.2f}")
    
    # Display the text
    text_content = '\n'.join(text_lines)
    ax.text(0.05, 0.95, text_content, transform=ax.transAxes, 
            verticalalignment='top', fontfamily='monospace', fontsize=10)
    ax.set_title('Structured Receipt Data')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_comparison_visualization(original_image: np.ndarray,
                                  detection_results: Dict,
                                  recognition_results: Dict,
                                  structured_data: Dict,
                                  save_path: Optional[str] = None) -> Figure:
    """
    Create a comprehensive comparison visualization showing all pipeline stages.
    
    Args:
        original_image: Original receipt image
        detection_results: Detection stage results
        recognition_results: Recognition stage results  
        structured_data: Final structured data
        save_path: Optional path to save the visualization
        
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    fig = plt.figure(figsize=(20, 12))
    
    # Original image
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    ax1.set_title('1. Original Image')
    ax1.axis('off')
    
    # Detection results
    ax2 = plt.subplot(2, 3, 2)
    detection_vis = visualize_detection_results(
        original_image, 
        detection_results.get('bboxes', [])
    )
    ax2.imshow(cv2.cvtColor(detection_vis, cv2.COLOR_BGR2RGB))
    ax2.set_title('2. Text Detection')
    ax2.axis('off')
    
    # Recognition results (show some crops)
    ax3 = plt.subplot(2, 3, 3)
    if 'crops' in recognition_results and 'texts' in recognition_results:
        crops = recognition_results['crops'][:4]  # Show first 4 crops
        texts = recognition_results['texts'][:4]
        
        # Create a simple grid of crops
        if crops:
            # Concatenate crops horizontally
            crop_height = max(crop.shape[0] for crop in crops)
            padded_crops = []
            for crop in crops:
                if len(crop.shape) == 2:
                    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
                # Pad to same height
                padded = np.zeros((crop_height, crop.shape[1], 3), dtype=crop.dtype)
                padded[:crop.shape[0], :, :] = crop
                padded_crops.append(padded)
            
            combined_crops = np.hstack(padded_crops)
            ax3.imshow(cv2.cvtColor(combined_crops, cv2.COLOR_BGR2RGB))
            ax3.set_title(f'3. Recognition Samples\n{", ".join(texts)}')
        else:
            ax3.text(0.5, 0.5, 'No crops available', ha='center', va='center')
            ax3.set_title('3. Recognition Results')
    else:
        ax3.text(0.5, 0.5, 'No recognition results', ha='center', va='center')
        ax3.set_title('3. Recognition Results')
    ax3.axis('off')
    
    # Structured data visualization
    ax4 = plt.subplot(2, 3, (4, 6))  # Span bottom row
    ax4.axis('off')
    
    # Format structured data
    text_lines = []
    text_lines.append("4. STRUCTURED OUTPUT")
    text_lines.append("=" * 50)
    
    if 'store_info' in structured_data:
        store = structured_data['store_info']
        text_lines.append(f"Store: {store.get('name', 'N/A')}")
        text_lines.append(f"Address: {store.get('address', 'N/A')}")
    
    if 'transaction_info' in structured_data:
        trans = structured_data['transaction_info']
        text_lines.append(f"Date: {trans.get('date', 'N/A')}")
        text_lines.append(f"Time: {trans.get('time', 'N/A')}")
    
    text_lines.append("")
    text_lines.append("ITEMS:")
    text_lines.append("-" * 30)
    
    if 'items' in structured_data:
        for i, item in enumerate(structured_data['items'][:10]):  # Show first 10 items
            name = item.get('name', 'Unknown')[:20]  # Truncate long names
            price = item.get('total_price', 0)
            text_lines.append(f"{i+1:2d}. {name:<20} ${price:>6.2f}")
        
        if len(structured_data['items']) > 10:
            text_lines.append(f"... and {len(structured_data['items']) - 10} more items")
    
    text_lines.append("-" * 30)
    
    if 'totals' in structured_data:
        totals = structured_data['totals']
        text_lines.append(f"Subtotal: ${totals.get('subtotal', 0):>6.2f}")
        text_lines.append(f"Tax:      ${totals.get('tax', 0):>6.2f}")
        text_lines.append(f"TOTAL:    ${totals.get('total', 0):>6.2f}")
    
    # Display the text
    text_content = '\n'.join(text_lines)
    ax4.text(0.05, 0.95, text_content, transform=ax4.transAxes,
             verticalalignment='top', fontfamily='monospace', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def save_results_json(results: Dict, save_path: str):
    """Save results to JSON file."""
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    # Test visualization functions
    print("Visualization utilities loaded successfully")
    
    # Create dummy data for testing
    dummy_image = np.zeros((400, 300, 3), dtype=np.uint8)
    dummy_bboxes = [(50, 50, 150, 80), (50, 100, 200, 130)]
    dummy_texts = ["Sample Text 1", "Sample Text 2"]
    
    # Test detection visualization
    vis_result = visualize_detection_results(dummy_image, dummy_bboxes, dummy_texts)
    print(f"Visualization result shape: {vis_result.shape}")
    
    print("Visualization tests completed!")
