# Gemma 4 Tool Calling Skills

Lessons learned from implementing tool calling with Gemma 4 E4B (int4) via HuggingFace transformers. This documents the correct message format, common pitfalls, parsing strategies, and performance considerations.

---

## Model Setup

### Loading Gemma 4 for Tool Use

```python
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)

# Gemma 4 is multimodal — use AutoProcessor, NOT AutoTokenizer
processor = AutoProcessor.from_pretrained(model_path)

# Use AutoModelForImageTextToText, NOT AutoModelForCausalLM
model = AutoModelForImageTextToText.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto",
)
model.eval()
```

**Common mistake:** Using `AutoTokenizer` + `AutoModelForCausalLM`. Gemma 4 architecture is `Gemma4ForConditionalGeneration` (multimodal), even if you only use text.

### Chat Template with Tools

```python
inputs = processor.apply_chat_template(
    messages,
    tools=tools_schema,          # list of tool definitions
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

output_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
raw = processor.decode(new_tokens, skip_special_tokens=False)
```

**Important:** Set `skip_special_tokens=False` — you need the special tokens to detect tool calls.

---

## Tool Schema Format

Pass tools as a list of function definitions:

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "gcal__list_events",
            "description": "List calendar events within a time range",
            "parameters": {
                "type": "object",
                "properties": {
                    "calendarId": {"type": "string", "description": "Calendar ID"},
                    "timeMin": {"type": "string", "description": "ISO datetime"},
                    "timeMax": {"type": "string", "description": "ISO datetime"},
                },
                "required": ["calendarId", "timeMin", "timeMax"],
            },
        },
    }
]
```

---

## Message Format (Critical)

The multi-turn message format for tool-calling conversations has several non-obvious requirements that Gemma 4's chat template enforces.

### Correct Message Structure

```python
messages = [
    # 1. System message — multimodal content format
    {"role": "system", "content": [{"type": "text", "text": system_prompt}]},

    # 2. User message — multimodal content format
    {"role": "user", "content": [{"type": "text", "text": user_prompt}]},

    # 3. Assistant tool-call message
    {
        "role": "assistant",
        "content": [],              # <-- MUST be empty list, not text
        "tool_calls": [
            {
                "type": "function",  # <-- MUST include "type": "function"
                "function": {
                    "name": "tool_name",
                    "arguments": {"key": "value"},  # dict, not JSON string
                },
            }
        ],
    },

    # 4. Tool result message — ONE PER TOOL CALL
    {
        "role": "tool",
        "name": "tool_name",        # <-- MUST match the tool call name
        "content": [{"type": "text", "text": '{"result": "..."}'}],  # multimodal format
    },
]
```

### The Five Critical Rules

These were discovered through trial and error. Getting any one wrong produces broken generation:

#### 1. `content: []` on assistant tool-call messages

```python
# WRONG — causes premature turn-closing <turn|>
{"role": "assistant", "content": "I'll call the tool", "tool_calls": [...]}

# CORRECT — empty list signals "this turn is tool calls only"
{"role": "assistant", "content": [], "tool_calls": [...]}
```

**Why:** If content is non-empty, the chat template inserts a `<turn|>` token that closes the assistant's turn before the tool calls, breaking the conversation flow.

#### 2. `"type": "function"` in tool_calls

```python
# WRONG — missing type field
"tool_calls": [{"function": {"name": "...", "arguments": {...}}}]

# CORRECT
"tool_calls": [{"type": "function", "function": {"name": "...", "arguments": {...}}}]
```

**Why:** The chat template expects OpenAI-compatible tool call format and skips entries without the type field.

#### 3. Separate `role: "tool"` messages with `"name"` field

```python
# WRONG — tool results as assistant content
{"role": "assistant", "content": "Tool returned: {...}"}

# WRONG — tool results without name
{"role": "tool", "content": [{"type": "text", "text": "..."}]}

# CORRECT — each tool result is its own message with name
{"role": "tool", "name": "tool_name", "content": [{"type": "text", "text": "..."}]}
```

**Why:** The model needs the `name` field to associate results with the tool calls it made. One message per tool call.

#### 4. Multimodal content format everywhere

```python
# WRONG — plain string content
{"role": "user", "content": "Hello"}

# CORRECT — list of content parts
{"role": "user", "content": [{"type": "text", "text": "Hello"}]}
```

**Why:** Gemma 4's processor expects multimodal content format (`list[dict]`) on all messages. If you pass a plain string, the chat template may silently produce malformed tokens.

#### 5. `arguments` as dict, not JSON string

```python
# WRONG (OpenAI format stores as string)
"arguments": '{"calendarId": "primary"}'

# CORRECT (Gemma template expects dict)
"arguments": {"calendarId": "primary"}
```

---

## Gemma 4 Tool Call Output Format

Gemma 4 emits tool calls in its native format (NOT OpenAI format):

```
<|tool_call>call:function_name{key:value,key2:value2}<tool_call|>
```

### Parsing Tool Calls

```python
import re

_TOOL_CALL_RE = re.compile(
    r"<\|tool_call>call:([\w_-]+)\{(.*?)\}<tool_call\|>", re.DOTALL
)

def extract_tool_calls(raw_output: str) -> list[dict]:
    matches = _TOOL_CALL_RE.finditer(raw_output)
    calls = []
    for m in matches:
        name = m.group(1)
        args_str = m.group(2).strip()
        arguments = _parse_gemma_args(args_str) if args_str else {}
        calls.append({"name": name, "arguments": arguments})

    # Fallback: sometimes model omits the special token wrapper
    if not calls:
        fallback = re.finditer(r"call:([\w_-]+)\{(.*?)\}", raw_output, re.DOTALL)
        for m in fallback:
            name = m.group(1)
            args_str = m.group(2).strip()
            arguments = _parse_gemma_args(args_str) if args_str else {}
            calls.append({"name": name, "arguments": arguments})
    return calls
```

### Parsing Gemma's Argument Format

Gemma 4 does NOT output JSON. It uses a custom `key:value,key:value` format:

```
calendarId:primary,timeMin:2026-05-11T00:00:00,timeMax:2026-05-11T23:59:59
```

Parser:

```python
def _coerce_value(s: str):
    """Convert string values to appropriate Python types."""
    s = s.replace('<|"|>', "")  # Gemma sometimes wraps strings in special quote tokens
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s

def _parse_gemma_args(args_str: str) -> dict:
    args_str = args_str.replace('<|"|>', "")
    result = {}
    # Split on comma followed by word char (avoids splitting inside values)
    parts = re.split(r",(?=[\w]+:)", args_str)
    for part in parts:
        part = part.strip()
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        result[key.strip()] = _coerce_value(value.strip())
    return result
```

**Gotcha:** The `<|"|>` token is Gemma's way of quoting strings. You must strip it during parsing.

---

## Thinking Mode

### Enabling Thinking

Gemma 4 supports a thinking/reasoning mode activated by prefixing the system prompt:

```python
system_prompt = "<|think|>\n" + your_actual_prompt
```

The model then emits thinking blocks before its response:

```
<|channel>thought
Let me analyze the weather data...
The temperature is 20-28°C...
<channel|>
Here's my recommendation: ...
```

### Why We Removed Thinking

For this project, thinking mode was ultimately **disabled** because:

1. **Token budget consumed by thinking:** With `max_new_tokens=512`, the thinking chain used 400+ tokens, leaving <100 for the actual answer. Result: truncated or empty recommendations.
2. **2x slowdown:** Each round went from 2-3s to 20-30s because the model generated extensive reasoning before each tool call.
3. **No quality improvement:** The recommendations were identical in quality with and without thinking for this simple task.

**Speed impact:** Removing thinking took total runtime from **2.2 min → 56s** (in agentic mode).

### If You Need Thinking

If your use case benefits from reasoning (complex multi-step problems), budget tokens accordingly:

```python
# With thinking: budget 3-4x more tokens
response = gemma.chat(messages, tools=tools, max_new_tokens=2048)
```

And strip thinking from the final output:

```python
_THINK_BLOCKS = re.compile(
    r"<start_of_thought>.*?<end_of_thought>"
    r"|<\|think\|>.*?<\|/think\|>"
    r"|<\|channel>thought.*?(?:<channel\|>|$)",  # handles truncated blocks
    re.DOTALL,
)

def clean_response(raw_output: str) -> str:
    text = _THINK_BLOCKS.sub("", raw_output)
    # ... strip other special tokens
    return text.strip()
```

**Important:** Use `(?:<channel\|>|$)` not just `<channel\|>` — thinking blocks are sometimes truncated when hitting the token limit, leaving unclosed tags.

---

## Cleaning Model Output

Gemma 4 output contains many special tokens that must be stripped:

```python
_TOOL_CALL_RE = re.compile(r"<\|tool_call>call:[\w_-]+\{.*?\}<tool_call\|>", re.DOTALL)
_SPECIAL_RE = re.compile(r"<\|[^>]*>|<[^>]*\|>")

def clean_response(raw_output: str) -> str:
    # Remove tool calls
    text = _TOOL_CALL_RE.sub("", raw_output)
    # Remove tool response echoes
    text = re.sub(r"<\|tool_response>.*?<tool_response\|>", "", text, flags=re.DOTALL)
    # Remove thinking blocks
    text = _THINK_BLOCKS.sub("", text)
    # Remove all remaining special tokens
    text = _SPECIAL_RE.sub("", text)
    # Remove plain turn markers
    for tag in ("end_of_turn", "eos", "bos", "turn"):
        text = text.replace(f"<{tag}>", "")
    return text.strip()
```

---

## Agentic Loop Pattern

The full multi-turn tool-calling loop:

```python
async def run_agentic(gemma, tools, routing, system_prompt, user_prompt):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
    ]

    for round_idx in range(1, MAX_TOOL_ROUNDS + 1):
        response = gemma.chat(messages, tools=tools, max_new_tokens=512)
        tool_calls = extract_tool_calls(response)

        if not tool_calls:
            # No tool calls = final answer
            return clean_response(response)

        # Append assistant's tool-call message
        messages.append({
            "role": "assistant",
            "content": [],
            "tool_calls": [
                {"type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                for tc in tool_calls
            ],
        })

        # Execute each tool and append results
        for tc in tool_calls:
            session, real_name = routing[tc["name"]]
            result = await session.call_tool(real_name, tc["arguments"])
            result_text = result.content[0].text if result.content else "{}"
            messages.append({
                "role": "tool",
                "name": tc["name"],
                "content": [{"type": "text", "text": result_text}],
            })

    raise RuntimeError("Exceeded max tool rounds")
```

---

## Performance Tips

### Token Budget Strategy

| Round type | max_new_tokens | Rationale |
|---|---|---|
| Tool-call rounds | 512 | Tool calls are compact (~50 tokens) |
| Final answer (first try) | 512 | Answer should be ≤200 chars |
| Final answer (retry) | 1024 | Safety margin if first try truncated |

### Short-Answer Detection & Retry

Small models sometimes produce truncated answers. Detect and retry:

```python
final = clean_response(response)
if len(final) < 30:
    messages.append({
        "role": "user",
        "content": [{"type": "text", "text": "請直接給出建議。"}],
    })
    response = gemma.chat(messages, tools=[], max_new_tokens=1024)
    final = clean_response(response)
```

### Parallel Tool Calls

Gemma 4 E4B often makes one tool call per round even when batching is possible. Prompt engineering helps but doesn't guarantee batching:

```
工具使用流程（盡量在同一回合同時呼叫多個工具以節省回合數）：
```

If deterministic tool execution is needed, use **pre-fetch** (call tools in Python code) instead of relying on the model to batch.

### MAX_TOOL_ROUNDS

Set higher than you think you need:

- Ideal: 5 rounds (get-time, list-events, search×2, forecast×2, answer)
- Reality: model often does 1 call/round → needs 7+
- Safe: 10 rounds with cleanup on failure

### VRAM Considerations

| Component | Size | Notes |
|---|---|---|
| Model (int4 NF4) | ~8.9 GB | Floor, cannot reduce further |
| `embed_tokens_per_layer` | 5.3 GB (bf16) | `nn.Embedding`, not quantizable |
| KV cache (per round) | ~200 MB | Grows with context length |

On failure/retry, explicitly free VRAM:

```python
del gemma
gc.collect()
torch.cuda.empty_cache()
```

---

## Common Mistakes Summary

| Mistake | Symptom | Fix |
|---|---|---|
| `content: "text"` on assistant tool messages | Model generates `<turn\|>` prematurely | Use `content: []` |
| Missing `"type": "function"` | Tool calls silently ignored | Add the field |
| Tool results without `name` field | Model can't match results to calls | Add `"name": "tool_name"` |
| Plain string content (not list) | Malformed tokenization | Use `[{"type": "text", "text": "..."}]` |
| `skip_special_tokens=True` on decode | Can't detect tool calls | Use `False` |
| `AutoModelForCausalLM` | Model fails to load | Use `AutoModelForImageTextToText` |
| `AutoTokenizer` | Missing processor features | Use `AutoProcessor` |
| Thinking mode + low token budget | Empty/truncated output | Remove thinking or increase to 2048+ |
| `arguments` as JSON string | Template serialization error | Pass as Python dict |
| Only checking `not final` for retry | Misses short garbage outputs | Check `len(final) < 30` |

---

## Version Compatibility

| Package | Tested Version | Notes |
|---|---|---|
| `transformers` | 5.5.3 | **Do not use** 5.8.0.dev0 (2x inference slowdown) |
| `bitsandbytes` | 0.49+ | Windows CUDA 12.8 support |
| `accelerate` | 1.13+ | Required for `device_map="auto"` |
| `torch` | 2.4+ | CUDA 12.x compatible |

**Warning:** Installing transformers from source (`pip install git+...`) caused a confirmed 2x inference regression in this project. Pin to release versions.
