# utils/postprocess.py
import torch
import numpy as np
from .dataset import idx_to_char

def decode_ctc(pred_indices, idx_to_char):
    """CTC decoding exactly like your Colab training"""
    decoded = []
    prev = -1
    for idx in pred_indices:
        if idx != prev and idx != 0:  # Remove blanks and consecutive duplicates
            decoded.append(idx_to_char.get(idx, ''))
        prev = idx
    return ''.join(decoded)

def clean_text(text):
    corrections = {"0": "O", "1": "I", "$": "S"}
    return ''.join([corrections.get(c, c if c is not None else '') for c in text])

def group_boxes_by_y(bboxes, texts, threshold=10):
    """
    Group OCR results by approximate Y position (line clustering).
    """
    combined = sorted(zip(bboxes, texts), key=lambda x: x[0][1])  # sort by top y
    lines = []
    current_line = []
    last_y = None

    for (bbox, text) in combined:
        y = bbox[1]
        if last_y is None or abs(y - last_y) <= threshold:
            current_line.append((bbox, text))
        else:
            lines.append(current_line)
            current_line = [(bbox, text)]
        last_y = y
    if current_line:
        lines.append(current_line)

    return lines

def decode_predictions(logits, idx_to_char, blank_idx=0):
    """Batch CTC decoding"""
    predictions = torch.argmax(logits, dim=2)  # [T, B]
    decoded_texts = []
    
    for b in range(predictions.size(1)):
        pred = predictions[:, b].cpu().numpy()
        text = decode_ctc(pred, idx_to_char)
        decoded_texts.append(text)
    
    return decoded_texts

def simple_ctc_decode(logits, idx_to_char, blank_idx=0):
    """Single prediction CTC decoding"""
    pred_indices = torch.argmax(logits, dim=2).squeeze(0).cpu().numpy()
    return decode_ctc(pred_indices, idx_to_char)
