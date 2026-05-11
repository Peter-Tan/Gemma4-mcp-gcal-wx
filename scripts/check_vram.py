"""Check VRAM usage breakdown by model component."""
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

print(f"GPU allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"GPU reserved:  {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
print()

for name, child in model.named_children():
    total_bytes = sum(p.numel() * p.element_size() for p in child.parameters())
    param_count = sum(p.numel() for p in child.parameters())
    q_count = sum(1 for n, p in child.named_parameters() if hasattr(p, "quant_state"))
    all_count = sum(1 for _ in child.parameters())
    print(
        f"{name:30s} {total_bytes/1024**3:.3f} GB"
        f"  |  {param_count/1e6:.1f}M params"
        f"  |  {q_count}/{all_count} layers quantized"
    )

print()
print("Dtype breakdown:")
from collections import Counter
dtype_sizes = Counter()
for n, p in model.named_parameters():
    dtype_sizes[str(p.dtype)] += p.numel() * p.element_size()
for dtype, size in dtype_sizes.most_common():
    print(f"  {dtype:20s} {size/1024**3:.3f} GB")
