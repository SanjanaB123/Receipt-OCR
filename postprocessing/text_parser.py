"""
Post-processing utilities for parsing receipt text into structured data.
"""

import re
import json
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class ReceiptItem:
    """Data class for receipt items."""
    name: str
    quantity: float = 1.0
    unit_price: float = 0.0
    total_price: float = 0.0
    confidence: float = 0.0


@dataclass
class ReceiptData:
    """Data class for complete receipt data."""
    store_name: str = ""
    store_address: str = ""
    date: str = ""
    time: str = ""
    from typing import Optional

    items: Optional[List[ReceiptItem]] = None
    subtotal: float = 0.0
    tax: float = 0.0
    total: float = 0.0
    payment_method: str = ""
    
    def __post_init__(self):
        if self.items is None:
            self.items = []


class ReceiptParser:
    """Parser for extracting structured data from receipt text."""
    
    def __init__(self):
        # Common patterns for receipt parsing
        self.price_pattern = re.compile(r'\$?(\d+\.\d{2})')
        self.date_pattern = re.compile(r'(\d{1,2}/\d{1,2}/\d{2,4})')
        self.time_pattern = re.compile(r'(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)')
        self.total_keywords = ['total', 'amount', 'balance', 'sum']
        self.tax_keywords = ['tax', 'hst', 'gst', 'vat']
        self.subtotal_keywords = ['subtotal', 'sub-total', 'sub total']
        
        # Common OCR errors and corrections
        self.ocr_corrections = {
            '0': 'O',  # Zero to letter O
            'O': '0',  # Letter O to zero in prices
            '1': 'I',  # One to letter I
            'I': '1',  # Letter I to one in quantities
            '5': 'S',  # Five to letter S
            'S': '5',  # Letter S to five in prices
        }
    
    def parse_receipt(self, recognized_texts: List[str], bboxes: List[Tuple]) -> Dict:
        """
        Parse recognized text into structured receipt data.
        
        Args:
            recognized_texts: List of recognized text strings
            bboxes: List of bounding boxes corresponding to texts
            
        Returns:
            dict: Structured receipt data
        """
        receipt = ReceiptData()
        
        # Sort texts by y-coordinate (top to bottom)
        text_bbox_pairs = list(zip(recognized_texts, bboxes))
        text_bbox_pairs.sort(key=lambda x: x[1][1])  # Sort by y1 coordinate
        
        # Extract different parts of the receipt
        receipt.store_name = self._extract_store_name(text_bbox_pairs[:3])  # Usually at top
        receipt.store_address = self._extract_store_address(text_bbox_pairs[:5])
        receipt.date = self._extract_date(recognized_texts)
        receipt.time = self._extract_time(recognized_texts)
        receipt.items = self._extract_items(text_bbox_pairs)
        receipt.subtotal = self._extract_subtotal(recognized_texts)
        receipt.tax = self._extract_tax(recognized_texts)
        receipt.total = self._extract_total(recognized_texts)
        receipt.payment_method = self._extract_payment_method(recognized_texts)
        
        return self._receipt_to_dict(receipt)
    
    def _extract_store_name(self, text_bbox_pairs: List[Tuple]) -> str:
        """Extract store name from top of receipt."""
        for text, _ in text_bbox_pairs:
            # Store name is usually the first non-empty line with letters
            if text.strip() and any(c.isalpha() for c in text):
                return text.strip()
        return ""
    
    def _extract_store_address(self, text_bbox_pairs: List[Tuple]) -> str:
        """Extract store address."""
        # Look for address patterns (numbers + street names)
        for text, _ in text_bbox_pairs:
            if re.search(r'\d+.*(?:st|street|ave|avenue|rd|road|blvd|boulevard)', text.lower()):
                return text.strip()
        return ""
    
    def _extract_date(self, texts: List[str]) -> str:
        """Extract date from receipt text."""
        for text in texts:
            match = self.date_pattern.search(text)
            if match:
                return match.group(1)
        return ""
    
    def _extract_time(self, texts: List[str]) -> str:
        """Extract time from receipt text."""
        for text in texts:
            match = self.time_pattern.search(text)
            if match:
                return match.group(1)
        return ""
    
    def _extract_items(self, text_bbox_pairs: List[Tuple]) -> List[ReceiptItem]:
        """Extract items from receipt text."""
        items = []
        
        for text, bbox in text_bbox_pairs:
            # Skip headers and footers
            if self._is_header_or_footer(text):
                continue
            
            # Look for item patterns (text followed by price)
            prices = self.price_pattern.findall(text)
            if prices:
                # Extract item name (everything before the price)
                price_match = self.price_pattern.search(text)
                if price_match:
                    item_name = text[:price_match.start()].strip()
                    price = float(prices[-1])  # Take the last price (total price)
                    
                    if item_name and not self._is_total_line(text):
                        item = ReceiptItem(
                            name=item_name,
                            total_price=price,
                            unit_price=price  # Assume quantity = 1 unless detected otherwise
                        )
                        items.append(item)
        
        return items
    
    def _extract_subtotal(self, texts: List[str]) -> float:
        """Extract subtotal from receipt text."""
        return self._extract_amount_by_keywords(texts, self.subtotal_keywords)
    
    def _extract_tax(self, texts: List[str]) -> float:
        """Extract tax amount from receipt text."""
        return self._extract_amount_by_keywords(texts, self.tax_keywords)
    
    def _extract_total(self, texts: List[str]) -> float:
        """Extract total amount from receipt text."""
        return self._extract_amount_by_keywords(texts, self.total_keywords)
    
    def _extract_payment_method(self, texts: List[str]) -> str:
        """Extract payment method from receipt text."""
        payment_keywords = ['cash', 'credit', 'debit', 'card', 'visa', 'mastercard', 'amex']
        
        for text in texts:
            text_lower = text.lower()
            for keyword in payment_keywords:
                if keyword in text_lower:
                    return keyword.upper()
        return ""
    
    def _extract_amount_by_keywords(self, texts: List[str], keywords: List[str]) -> float:
        """Extract amount associated with specific keywords."""
        for text in texts:
            text_lower = text.lower()
            for keyword in keywords:
                if keyword in text_lower:
                    prices = self.price_pattern.findall(text)
                    if prices:
                        return float(prices[-1])  # Take the last price found
        return 0.0
    
    def _is_header_or_footer(self, text: str) -> bool:
        """Check if text is likely a header or footer."""
        text_lower = text.lower()
        header_footer_keywords = [
            'receipt', 'thank you', 'welcome', 'store hours', 'phone', 'website',
            'survey', 'customer service', 'return policy'
        ]
        return any(keyword in text_lower for keyword in header_footer_keywords)
    
    def _is_total_line(self, text: str) -> bool:
        """Check if text line contains total/subtotal/tax information."""
        text_lower = text.lower()
        total_keywords = self.total_keywords + self.tax_keywords + self.subtotal_keywords
        return any(keyword in text_lower for keyword in total_keywords)
    
    def _receipt_to_dict(self, receipt: ReceiptData) -> Dict:
        """Convert ReceiptData to dictionary."""
        return {
            'store_info': {
                'name': receipt.store_name,
                'address': receipt.store_address
            },
            'transaction_info': {
                'date': receipt.date,
                'time': receipt.time,
                'payment_method': receipt.payment_method
            },
            'items': [
                {
                    'name': item.name,
                    'quantity': item.quantity,
                    'unit_price': item.unit_price,
                    'total_price': item.total_price
                }
                for item in (receipt.items or [])
            ],
            'totals': {
                'subtotal': receipt.subtotal,
                'tax': receipt.tax,
                'total': receipt.total
            },
            'item_count': len(receipt.items) if receipt.items is not None else 0
        }
    
    def correct_ocr_errors(self, text: str) -> str:
        """Apply common OCR error corrections."""
        corrected = text
        
        # Apply character-level corrections
        for incorrect, correct in self.ocr_corrections.items():
            corrected = corrected.replace(incorrect, correct)
        
        # Add more sophisticated corrections here
        # - Dictionary-based word corrections
        # - Context-aware corrections
        
        return corrected


def validate_receipt_data(receipt_dict: Dict) -> Dict:
    """
    Validate and clean receipt data.
    
    Args:
        receipt_dict: Dictionary containing receipt data
        
    Returns:
        dict: Validated receipt data with quality scores
    """
    validation_results = {
        'is_valid': True,
        'errors': [],
        'warnings': [],
        'confidence_score': 0.0
    }
    
    # Check for required fields
    required_fields = ['store_info', 'items', 'totals']
    for field in required_fields:
        if field not in receipt_dict or not receipt_dict[field]:
            validation_results['errors'].append(f"Missing required field: {field}")
            validation_results['is_valid'] = False
    
    # Validate totals consistency
    if 'items' in receipt_dict and 'totals' in receipt_dict:
        calculated_subtotal = sum(item['total_price'] for item in receipt_dict['items'])
        declared_subtotal = receipt_dict['totals'].get('subtotal', 0)
        
        if abs(calculated_subtotal - declared_subtotal) > 0.01:  # Allow small rounding errors
            validation_results['warnings'].append(
                f"Subtotal mismatch: calculated={calculated_subtotal}, declared={declared_subtotal}"
            )
    
    # Calculate confidence score based on completeness
    total_fields = 10  # Approximate number of important fields
    filled_fields = sum([
        bool(receipt_dict.get('store_info', {}).get('name')),
        bool(receipt_dict.get('transaction_info', {}).get('date')),
        bool(receipt_dict.get('items')),
        bool(receipt_dict.get('totals', {}).get('total')),
        # Add more field checks...
    ])
    
    validation_results['confidence_score'] = filled_fields / total_fields
    
    return validation_results


if __name__ == "__main__":
    # Test the parser
    parser = ReceiptParser()
    
    # Sample recognized texts
    sample_texts = [
        "WALMART STORE #1234",
        "123 MAIN ST, ANYTOWN USA",
        "01/15/2024 14:30",
        "MILK 2% GAL $3.99",
        "BREAD WHEAT $2.49", 
        "EGGS LARGE DOZ $4.29",
        "SUBTOTAL $10.77",
        "TAX $0.86",
        "TOTAL $11.63",
        "DEBIT CARD"
    ]
    
    # Sample bounding boxes (x1, y1, x2, y2)
    sample_bboxes = [(0, i*30, 300, (i+1)*30) for i in range(len(sample_texts))]
    
    result = parser.parse_receipt(sample_texts, sample_bboxes)
    print(json.dumps(result, indent=2))
