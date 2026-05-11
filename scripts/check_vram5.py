"""Post-load CPU offload: move embed_tokens_per_layer to CPU after loading."""
import time
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MODEL_PATH = r"C:\vscode\nlp\Gemma4\gemma4_e4b_model"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)

# Step 1: Load normally (everything on GPU, ~9 GB)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH, quantization_config=bnb, device_map="auto",
)
model.eval()
print(f"Before offload — GPU: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

# Step 2: Move the massive per-layer embedding to CPU (saves ~5.3 GB)
# Lookup happens on CPU (fast table read), only small result tensor sent to GPU
target = model.model.language_model.embed_tokens_per_layer
target.to("cpu")
target.register_forward_pre_hook(
    lambda _, args: tuple(a.to("cpu") if isinstance(a, torch.Tensor) else a for a in args)
)
target.register_forward_hook(
    lambda _, __, output: output.to("cuda:0") if isinstance(output, torch.Tensor) else output
)
torch.cuda.empty_cache()
print(f"After offload  — GPU: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

# Step 3: Smoke test
processor = AutoProcessor.from_pretrained(MODEL_PATH)
messages = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True,
    tokenize=True, return_dict=True, return_tensors="pt",
).to("cuda:0")

with torch.inference_mode():
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    t1 = time.perf_counter()
    text = processor.decode(out[0][-20:], skip_special_tokens=True)
    print(f"Generated in {t1-t0:.1f}s: {text}")
print("OK")
