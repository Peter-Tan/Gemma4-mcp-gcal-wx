"""Verify VRAM after max_memory offload."""
import torch
from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

MODEL_PATH = r"C:\vscode\nlp\Gemma4\gemma4_e4b_model"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb,
    device_map="auto",
    max_memory={0: "5GiB", "cpu": "24GiB"},
)

print(f"GPU allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"GPU reserved:  {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
print()

gpu_mb = 0
cpu_mb = 0
for name, p in model.named_parameters():
    size_mb = p.numel() * p.element_size() / 1024**2
    if p.device.type == "cuda":
        gpu_mb += size_mb
    else:
        cpu_mb += size_mb

print(f"Params on GPU: {gpu_mb:.0f} MB")
print(f"Params on CPU: {cpu_mb:.0f} MB")
print()
print("Device map (first-level):")
if hasattr(model, "hf_device_map"):
    for k, v in sorted(model.hf_device_map.items()):
        print(f"  {k:60s} -> {v}")
