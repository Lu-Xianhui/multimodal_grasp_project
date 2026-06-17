"""InternVL-based text knowledge generation for GREAT.

The GREAT model consumes two text inputs:
- text_human: exactly three comma-separated interaction phrases.
- text_object: one object-geometry / affordance knowledge sentence.

This module uses an InternVL image-text model to generate those inputs from the
RGB image, object name, and task instruction, then sanitizes the output so it
matches GREAT's fixed shape contract.

v3 (2026-06-15): Distinguished "graspable contact parts" from "functional working parts".
For grasping tasks, highlight the grip/handle area (NOT blades/bits/nozzles).
"""

from __future__ import annotations

import gc
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from transformers.modeling_utils import PreTrainedModel


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class GreatPrompt:
    text_human: list[str]
    text_object: list[str]
    source: str
    raw_response: str = ""
    model_path: str = ""
    object_contact_parts: list[str] | None = None
    graspable_parts: list[str] | None = None
    interaction_type: str = ""
    person_part: str = ""

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        # Ensure list fields are always valid lists
        if d.get("object_contact_parts") is None:
            d["object_contact_parts"] = []
        if d.get("graspable_parts") is None:
            d["graspable_parts"] = []
        return d


def _to_pil_image(rgb_img: Any) -> Image.Image:
    if isinstance(rgb_img, Image.Image):
        return rgb_img.convert("RGB")
    if isinstance(rgb_img, np.ndarray):
        return Image.fromarray(rgb_img.astype(np.uint8)).convert("RGB")
    if isinstance(rgb_img, (str, os.PathLike)):
        return Image.open(rgb_img).convert("RGB")
    raise TypeError(f"Unsupported image type for InternVL prompt generation: {type(rgb_img)!r}")


def _build_transform(input_size: int):
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))

    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def _image_to_pixel_values(rgb_img: Any, input_size=448, max_num=6):
    image = _to_pil_image(rgb_img)
    transform = _build_transform(input_size=input_size)
    images = _dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(img) for img in images])


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _sanitize_phrase(text: Any) -> str:
    phrase = str(text).strip()
    phrase = re.sub(r"^[\-\*\d\.\)\s]+", "", phrase)
    phrase = re.sub(r",\s*(and|or)\s+", r" \1 ", phrase, flags=re.IGNORECASE)
    phrase = phrase.replace(",", " and")
    phrase = re.sub(r"\s+", " ", phrase)
    phrase = phrase.strip(" .;")
    return phrase


def _sanitize_part(text: Any) -> str:
    part = _sanitize_phrase(text)
    part = re.sub(r"^(the|a|an)\s+", "", part, flags=re.IGNORECASE)
    part = re.sub(r"\b(of|on|from|with)\s+the\s+.*$", "", part, flags=re.IGNORECASE)
    part = part.strip(" .;")
    return part or "graspable part"


def _coerce_three_phrases(value: Any) -> list[str]:
    if isinstance(value, str):
        chunks = value.split(",")
    elif isinstance(value, (list, tuple)):
        chunks = list(value)
    else:
        chunks = []
    return [_sanitize_phrase(chunk) for chunk in chunks if _sanitize_phrase(chunk)][:3]


def _fallback_prompt(instruction_text: str, object_name: str) -> GreatPrompt:
    obj = (object_name or "object").strip() or "object"
    instruction = (instruction_text or f"interact with the {obj}").replace(",", " ").strip()
    phrases = [
        f"a person performs {instruction} using a hand on the {obj}",
        f"the hand contacts the graspable part designed for holding the {obj}",
        f"the affordance region is the graspable contact part of the {obj}",
    ]
    return GreatPrompt(
        text_human=[", ".join(phrases)],
        text_object=[f"the graspable part of the {obj} supports hand contact for the requested interaction"],
        source="template_fallback",
        object_contact_parts=["handle", "grip", "body"],
        graspable_parts=["handle", "grip", "body"],
    )


class InternVLPromptGenerator:
    """Generate GREAT-compatible text knowledge with InternVL."""

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        max_tiles: int = 6,
        max_new_tokens: int = 512,
        max_gpu_memory: str | None = None,
    ):
        self.model_path = model_path or os.environ.get("INTERNVL_MODEL_DIR") or "OpenGVLab/InternVL3_5-4B"
        # Support cuda:N device strings for multi-GPU
        if device.startswith("cuda") and torch.cuda.is_available():
            self.device = device
        elif device == "cpu":
            self.device = "cpu"
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_tiles = int(os.environ.get("INTERNVL_MAX_TILES", max_tiles))
        self.max_new_tokens = int(os.environ.get("INTERNVL_MAX_NEW_TOKENS", max_new_tokens))
        self.max_gpu_memory = max_gpu_memory or os.environ.get("INTERNVL_MAX_GPU_MEMORY")
        self.model = None
        self.tokenizer = None

    def load(self):
        if self.model is not None:
            return

        # InternVL3.5 custom code targets Transformers 4.x. Transformers 5.x
        # expects this attribute during from_pretrained(), before we can touch
        # the model instance, so add a harmless default on the base class.
        if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            PreTrainedModel.all_tied_weights_keys = {}

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "dtype": dtype,
            "use_flash_attn": False,
        }
        if self.device == "cuda" and os.environ.get("INTERNVL_DEVICE_MAP") == "auto":
            kwargs["device_map"] = "auto"
            if self.max_gpu_memory:
                kwargs["max_memory"] = {0: self.max_gpu_memory, "cpu": "64GiB"}

        self.model = AutoModel.from_pretrained(self.model_path, **kwargs).eval()
        if self.device == "cuda" and not hasattr(self.model, "hf_device_map"):
            self.model = self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, use_fast=False
        )

    def unload(self):
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _make_question(self, instruction_text: str, object_name: str) -> str:
        obj = (object_name or "object").strip() or "object"
        instruction = (instruction_text or f"interact with the {obj}").replace(",", " ").strip()
        return f"""
You are generating text knowledge for the GREAT affordance grounding model.
This model will use your output to determine WHERE on a robot should grasp an object.

Image context: an RGB image containing a target object.
Target object: {obj}
Task instruction: {instruction}

Return JSON only. Do not include Markdown.

CRITICAL — Distinguish "graspable contact parts" from "functional working parts":
- For GRASP / PICK-UP / HOLD / CARRY / LIFT tasks:
  Focus on the PHYSICAL GRASPABLE REGION where a human hand naturally grips.
  This is NOT the same as the functional working part!
  Examples:
    * scissors: graspable = handle/finger loops; functional = blades (DO NOT mention blades!)
    * knife: graspable = hilt/handle; functional = blade (DO NOT mention blade!)
    * power drill: graspable = grip/handle; functional = chuck/bit (DO NOT mention bit!)
    * screwdriver: graspable = handle/grip; functional = tip/shaft
    * spray bottle: graspable = trigger handle/neck; functional = nozzle
    * hammer: graspable = handle/grip; functional = head
    * mug/cup: graspable = handle or body; functional = rim (for drinking)
    * box/cracker box: graspable = edges or sides; functional = interior/opening

Rules:
- text_human_phrases: exactly 3 natural English phrases.
- Phrase 1: describe what a person does with the target object (the grasp action).
- Phrase 2: describe which body part touches which GRASPABLE object part.
- Phrase 3: describe which object part is the AFFORDANCE REGION for grasping.
- Use "grasp", "grasps", "graspable" for picking/holding tasks.
- object_contact_parts: exactly 3 physical part names a person TOUCHES during the task.
- graspable_parts: exactly 3 physical part names designed for gripping/holding.
  NEVER include functional working parts (blade, bit, tip, nozzle, head, spout) in graspable_parts!
- Use canonical visible object-part nouns: handle, grip, hilt, rim, edge, body, side, top, bottom, strap.
  NEVER use vague words: "object", "thing", "region", "functional part", "affordance part".
- interaction_type: one short verb phrase.
- person_part: one body part (usually "hand" for grasping).
- text_object: one GREAT-style sentence, e.g. "cup affords grasping by hand at the handle or rim".
  ALWAYS mention the GRASPABLE part, not the functional part.
- No commas inside individual phrases (they are joined with commas later).

Style examples (all grasping tasks):
- Object: cup/mug; Task: pick up the cup
  text_human_phrases:
  ["a person grasps the cup using a hand", "the hand holds the handle or body of the cup", "the graspable part is the handle or body of the cup"]
  object_contact_parts: ["handle", "body", "rim"]
  graspable_parts: ["handle", "body"]
  text_object: "cup affords grasping by hand at the handle or body"

- Object: scissors; Task: pick up the scissors
  text_human_phrases:
  ["a person grasps the scissors using a hand", "the hand holds the handle loops of the scissors", "the graspable part is the handle loops of the scissors"]
  object_contact_parts: ["handle loop", "finger hole", "grip"]
  graspable_parts: ["handle loop", "finger hole", "grip"]
  text_object: "scissors afford grasping by hand at the handle loops"

- Object: power drill; Task: pick up the power drill
  text_human_phrases:
  ["a person grasps the power drill using a hand", "the hand holds the grip handle of the power drill", "the graspable part is the grip handle of the power drill"]
  object_contact_parts: ["grip", "handle", "body"]
  graspable_parts: ["grip", "handle"]
  text_object: "power drill affords grasping by hand at the grip handle"

- Object: cracker box; Task: pick up the cracker box
  text_human_phrases:
  ["a person grasps the cracker box using a hand", "the hand holds the side or top edge of the cracker box", "the graspable part is the side or top edge of the cracker box"]
  object_contact_parts: ["side", "top edge", "corner"]
  graspable_parts: ["side", "top edge", "corner"]
  text_object: "cracker box affords grasping by hand at the side or top edge"

JSON schema:
{{
  "text_human_phrases": [
    "a person ...",
    "the ... contacts ...",
    "the ... part is ..."
  ],
  "interaction_type": "verb phrase",
  "person_part": "body part",
  "object_contact_parts": ["contact part", "contact part", "contact part"],
  "graspable_parts": ["graspable part", "graspable part", "graspable part"],
  "text_object": "object part geometric affordance sentence"
}}
""".strip()

    def generate(self, rgb_img: Any, instruction_text: str, object_name: str) -> GreatPrompt:
        self.load()
        assert self.model is not None and self.tokenizer is not None

        pixel_values = _image_to_pixel_values(rgb_img, max_num=self.max_tiles)
        model_device = next(self.model.parameters()).device
        dtype = torch.bfloat16 if model_device.type == "cuda" else torch.float32
        pixel_values = pixel_values.to(dtype=dtype, device=model_device)

        generation_config = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "temperature": 0.0,
        }
        question = self._make_question(instruction_text, object_name)
        raw_response = self.model.chat(self.tokenizer, pixel_values, question, generation_config)
        prompt = self.parse_response(raw_response, instruction_text, object_name)
        prompt.raw_response = raw_response
        prompt.model_path = self.model_path
        return prompt

    def parse_response(self, raw_response: str, instruction_text: str, object_name: str) -> GreatPrompt:
        obj = (object_name or "object").strip() or "object"
        graspable_parts_list: list[str] = []
        try:
            parsed = _extract_json_object(raw_response)
            parts = parsed.get("object_contact_parts") or parsed.get("affordance_parts") or []
            graspable_parts_list = parsed.get("graspable_parts") or parsed.get("grip_parts") or []
            interaction_type = _sanitize_phrase(parsed.get("interaction_type") or instruction_text)
            person_part = _sanitize_part(parsed.get("person_part") or "hand")
            phrases = _coerce_three_phrases(
                parsed.get("text_human_phrases")
                or parsed.get("text_human")
                or parsed.get("phrases")
                or []
            )
            text_object = parsed.get("text_object") or parsed.get("object_knowledge") or ""
        except Exception:
            lines = [
                _sanitize_phrase(line)
                for line in raw_response.splitlines()
                if _sanitize_phrase(line)
            ]
            parts = []
            graspable_parts_list = []
            interaction_type = _sanitize_phrase(instruction_text)
            person_part = "hand"
            phrases = lines[:3]
            text_object = lines[3] if len(lines) > 3 else ""

        parts = [_sanitize_part(p) for p in parts if _sanitize_part(p)]
        graspable_parts_list = [_sanitize_part(p) for p in graspable_parts_list if _sanitize_part(p)]
        # If no graspable_parts were provided, derive from object_contact_parts
        if not graspable_parts_list and parts:
            graspable_parts_list = parts[:3]
        if len(phrases) >= 3:
            phrases = phrases[:3]
        elif len(parts) >= 3:
            action = interaction_type or f"interact with the {obj}"
            phrases = [
                f"a person wants to {action} the {obj} using a {person_part}",
                f"the {person_part} contacts the {parts[0]} or {parts[1]} of the {obj}",
                f"the graspable part is the {parts[0]} {parts[1]} or {parts[2]} of the {obj}",
            ]
        else:
            phrases = [_sanitize_phrase(p) for p in phrases if _sanitize_phrase(p)]

        if len(phrases) < 3:
            fallback = _fallback_prompt(instruction_text, object_name)
            base = fallback.text_human[0].split(", ")
            phrases = (phrases + base)[:3]
        else:
            phrases = phrases[:3]

        text_object = _sanitize_phrase(text_object)
        if len(parts) >= 3 and (
            not text_object
            or len(text_object.split()) < 5
            or any(vague in text_object.lower() for vague in ["functional part", "object part"])
        ):
            text_object = (
                f"the {parts[0]} {parts[1]} and {parts[2]} of {obj} are rigid contact regions "
                f"that can support {interaction_type or 'interaction'} by the {person_part}"
            )
        if not text_object:
            text_object = _fallback_prompt(instruction_text, object_name).text_object[0]
        text_object = text_object.replace(",", " and").strip(" .;") + "."

        text_human = ", ".join(phrases)
        if text_human.count(",") != 2:
            raise ValueError(f"InternVL prompt must split into exactly 3 phrases: {text_human!r}")

        return GreatPrompt(
            text_human=[text_human],
            text_object=[text_object],
            source="internvl",
            object_contact_parts=parts[:3] if parts else None,
            graspable_parts=graspable_parts_list[:3] if graspable_parts_list else None,
            interaction_type=interaction_type,
            person_part=person_part,
        )
