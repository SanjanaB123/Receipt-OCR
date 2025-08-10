# test_model_loading.py
import torch
import numpy as np
from models.crnn import CRNN
from utils.dataset import char_to_idx, idx_to_char

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load checkpoint
checkpoint_path = "experiments/checkpoints/best_model.pth"
try:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    print("🔍 CHECKPOINT ANALYSIS")
    print("=" * 40)
    print(f"✓ Checkpoint loaded successfully")
    print(f"Keys in checkpoint: {list(checkpoint.keys())}")
    
    if 'model_config' in checkpoint:
        config = checkpoint['model_config']
        print(f"Model config: {config}")
    else:
        print("⚠️  No model config found, using defaults")
        config = {
            'num_classes': len(char_to_idx) + 1,
            'hidden_size': 256,
            'num_layers': 2
        }
    
    # Create and load model
    model = CRNN(
        num_classes=config['num_classes'],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded with {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"✓ Model is on device: {next(model.parameters()).device}")
    
    # Test with dummy input
    print("\n🧪 DUMMY INPUT TEST")
    print("=" * 40)
    
    dummy_input = torch.randn(1, 1, 32, 128).to(device)
    print(f"Input shape: {dummy_input.shape}")
    
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Output shape: {output.shape}")
        print(f"Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
        
        # Test simple decoding
        pred_indices = torch.argmax(output, dim=2).cpu().numpy()[0]
        decoded_chars = []
        prev = 0
        for idx in pred_indices:
            if idx != 0 and idx != prev:  # Remove blanks and duplicates
                decoded_chars.append(idx_to_char.get(idx, '?'))
            prev = idx
        
        decoded_text = ''.join(decoded_chars)
        print(f"Sample prediction: '{decoded_text}'")
        
        if decoded_text.strip():
            print("✓ Model produces non-empty predictions!")
        else:
            print("⚠️  Model produces empty predictions")

except FileNotFoundError:
    print("❌ Checkpoint file not found!")
    print("Please train the model first using:")
    print("python train_enhanced.py")
except Exception as e:
    print(f"❌ Error loading checkpoint: {e}")