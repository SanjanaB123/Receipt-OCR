# Data Directory

This directory contains all datasets and data-related files for the OCR receipt processing pipeline.

## Structure
```
data/
├── raw/                    # Original receipt images
│   ├── train/
│   ├── val/
│   └── test/
├── processed/              # Preprocessed images and annotations
│   ├── train/
│   ├── val/
│   └── test/
├── annotations/            # Ground truth annotations
│   ├── detection/          # Text detection annotations (bounding boxes)
│   └── recognition/        # Text recognition annotations (transcriptions)
└── samples/               # Sample data for testing
```

## Data Format
- **Images**: JPG, PNG format
- **Detection Annotations**: JSON format with bounding box coordinates
- **Recognition Annotations**: Text files with transcribed content
- **Structured Output**: JSON format with items, prices, totals
