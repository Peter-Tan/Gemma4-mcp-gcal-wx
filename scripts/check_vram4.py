"""Test explicit device_map: embeddings on CPU, quantized layers on GPU."""
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MODEL_PATH = r"C:\vscode\nlp\Gemma4\gemma4_e4b_model"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    llm_int8_enable_fp32_cpu_offload=True,
)

device_map = {
    "model.language_model.embed_tokens": "cpu",
    "model.language_model.embed_tokens_per_layer": "cpu",
    "model.language_model.per_layer_model_projection": 0,
    "model.language_model.per_layer_projection_norm": 0,
    "model.language_model.layers": 0,
    "model.language_model.norm": 0,
    "model.vision_tower": "cpu",
    "model.audio_tower": "cpu",
    "model.embed_vision": "cpu",
    "model.embed_audio": "cpu",
    "lm_head": "cpu",
}

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb,
    device_map=device_map,
)

print(f"GPU allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"GPU reserved:  {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

gpu_mb = 0
cpu_mb = 0
for name, p in model.named_parameters():
    size_mb = p.numel() * p.element_size() / 1024**2
    if p.device.type == "cuda":
        gpu_mb += size_mb
    else:
        cpu_mb += size_mb

print(f"Params on GPU: {gpu_mb:.0f} MB ({gpu_mb/1024:.2f} GB)")
print(f"Params on CPU: {cpu_mb:.0f} MB ({cpu_mb/1024:.2f} GB)")

# Quick smoke test: generate one token
processor = AutoProcessor.from_pretrained(MODEL_PATH)
messages = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True,
    tokenize=True, return_dict=True, return_tensors="pt",
).to(model.device)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=5, do_sample=False)
    print("Smoke test:", processor.decode(out[0][-5:], skip_special_tokens=True))
print("OK")
