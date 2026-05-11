"""Detailed VRAM breakdown — which layers are NOT quantized?"""
import torch
from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

MODEL_PATH = r"C:\vscode\nlp\Gemma4\gemma4_e4b_model"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH, quantization_config=bnb, device_map="auto"
)

bf16_total = 0
int4_total = 0

print("=== Large bf16 (unquantized) parameters ===")
for name, p in model.named_parameters():
    size_mb = p.numel() * p.element_size() / 1024**2
    if p.dtype == torch.bfloat16 and size_mb > 1:
        print(f"  {size_mb:8.1f} MB  {str(p.dtype):12s}  {p.shape}  {name}")
        bf16_total += size_mb
    elif p.dtype == torch.uint8:
        int4_total += size_mb

print(f"\nTotal bf16 (unquantized): {bf16_total:.0f} MB")
print(f"Total int4 (quantized):  {int4_total:.0f} MB")
print(f"GPU allocated:           {torch.cuda.memory_allocated()/1024**2:.0f} MB")
