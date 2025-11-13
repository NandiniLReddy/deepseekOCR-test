
"""
DeepSeek-OCR Test Inference Script (V100 Compatible)
This script tests the DeepSeek-OCR model on a sample image
Uses standard attention instead of Flash Attention for V100 GPUs
"""

from transformers import AutoModel, AutoTokenizer
import torch
import os

os.environ["CUDA_VISIBLE_DEVICES"] = '0'

print("="*60)
print("DeepSeek-OCR Test Inference (V100 Compatible)")
print("="*60)

# Model configuration
model_name = 'deepseek-ai/DeepSeek-OCR'

print("\n[1/4] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print("✓ Tokenizer loaded")

print("\n[2/4] Loading model (this may take a few minutes)...")
print("  Note: Using eager attention (V100 compatible)")

model = AutoModel.from_pretrained(
    model_name,
    attn_implementation='eager',  # Changed from 'flash_attention_2'
    trust_remote_code=True,
    use_safetensors=True
)
model = model.eval().cuda().to(torch.bfloat16)
print("✓ Model loaded and moved to GPU")

image_file = 'test.png'
output_path = '/tmp/deepseek-output'

prompts = [
    "<image>\n<|grounding|>Convert the document to markdown.",
    "<image>\nFree OCR.",
]

print(f"\n[3/4] Running inference...")
print(f"  Image: {image_file}")
print(f"  Output: {output_path}")

prompt = prompts[0]
print(f"  Prompt: {prompt}")

print("\n[4/4] Processing image...")
print("  Configuration: Gundam mode (base_size=1024, image_size=640, crop_mode=True)")

try:
    res = model.infer(
        tokenizer,
        prompt=prompt,
        image_file=image_file,
        output_path=output_path,
        base_size=1024,      # Base resolution
        image_size=640,      # Crop size
        crop_mode=True,      # Enable dynamic resolution (Gundam mode)
        save_results=True,   # Save results to disk
        test_compress=True   # Test compression
    )

    print("\n" + "="*60)
    print("✓ Inference completed successfully!")
    print("="*60)
    print(f"\nResults saved to: {output_path}")
    print("\nOCR Output:")
    print("-"*60)
    print(res)
    print("-"*60)

except Exception as e:
    print(f"\n✗ Error during inference: {e}")
    import traceback
    traceback.print_exc()
