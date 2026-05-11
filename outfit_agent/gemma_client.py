import json
import logging
import re

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

from outfit_agent.config import GEMMA_MODEL_PATH

log = logging.getLogger(__name__)

_TOOL_CALL_RE = re.compile(
    r"<\|tool_call>call:([\w_-]+)\{(.*?)\}<tool_call\|>", re.DOTALL
)
_THOUGHT_RE = re.compile(r"<\|channel>thought.*?(?:<channel\|>|$)", re.DOTALL)
_SPECIAL_RE = re.compile(r"<\|[^>]*>|<[^>]*\|>")


class GemmaClient:
    def __init__(self):
        self.processor = None
        self.model = None

    def load(self):
        log.info("Loading Gemma 4 E4B (int4 NF4) from %s ...", GEMMA_MODEL_PATH)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        self.processor = AutoProcessor.from_pretrained(GEMMA_MODEL_PATH)
        self.model = AutoModelForImageTextToText.from_pretrained(
            GEMMA_MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self.model.eval()
        log.info("Gemma loaded — GPU: %.1f GB", torch.cuda.memory_allocated() / 1024**3)

    @staticmethod
    def _to_multimodal(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            out.append({**m, "content": content})
        return out

    @torch.inference_mode()
    def chat(self, messages: list[dict], tools: list, max_new_tokens: int = 512) -> str:
        inputs = self.processor.apply_chat_template(
            self._to_multimodal(messages),
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw = self.processor.decode(new_tokens, skip_special_tokens=False)
        log.debug("Raw model output: %s", raw[:500])
        return raw


def _coerce_value(s: str):
    s = s.replace("<|\"|>", "")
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
    args_str = args_str.replace("<|\"|>", "")
    result = {}
    parts = re.split(r",(?=[\w]+:)", args_str)
    for part in parts:
        part = part.strip()
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        result[key.strip()] = _coerce_value(value.strip())
    return result


def extract_tool_calls(raw_output: str) -> list[dict]:
    """Parse Gemma 4 native format: <|tool_call>call:name{args}<tool_call|>"""
    matches = _TOOL_CALL_RE.finditer(raw_output)
    calls = []
    for m in matches:
        name = m.group(1)
        args_str = m.group(2).strip()
        arguments = _parse_gemma_args(args_str) if args_str else {}
        calls.append({"name": name, "arguments": arguments})
    if not calls:
        fallback = re.finditer(r"call:([\w_-]+)\{(.*?)\}", raw_output, re.DOTALL)
        for m in fallback:
            name = m.group(1)
            args_str = m.group(2).strip()
            arguments = _parse_gemma_args(args_str) if args_str else {}
            calls.append({"name": name, "arguments": arguments})
    return calls


_THINK_BLOCKS = re.compile(
    r"<start_of_thought>.*?<end_of_thought>"
    r"|<\|think\|>.*?<\|/think\|>"
    r"|<\|channel>thought.*?(?:<channel\|>|$)",
    re.DOTALL,
)


def clean_response(raw_output: str) -> str:
    text = _TOOL_CALL_RE.sub("", raw_output)
    text = re.sub(r"<\|tool_response>.*?<tool_response\|>", "", text, flags=re.DOTALL)
    text = _THINK_BLOCKS.sub("", text)
    text = _SPECIAL_RE.sub("", text)
    for tag in ("end_of_turn", "eos", "bos", "turn"):
        text = text.replace(f"<{tag}>", "")
    return text.strip()
