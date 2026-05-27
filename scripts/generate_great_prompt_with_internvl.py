#!/usr/bin/env python3
"""Generate GREAT text inputs from an RGB image using InternVL."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multimodal_grasping.affordance.internvl_prompt_generator import InternVLPromptGenerator


def parse_args():
    parser = argparse.ArgumentParser(description="Generate GREAT-compatible text knowledge with InternVL.")
    parser.add_argument("--rgb", required=True, help="RGB image path.")
    parser.add_argument("--instruction", required=True, help="Task instruction, e.g. 'pick up the chair'.")
    parser.add_argument("--object", default="object", help="Target object name.")
    parser.add_argument("--model", default=None, help="Local InternVL model dir or Hugging Face model id.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Inference device.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main():
    args = parse_args()
    img = cv2.imread(args.rgb)
    if img is None:
        raise FileNotFoundError(args.rgb)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    generator = InternVLPromptGenerator(model_path=args.model, device=args.device)
    prompt = generator.generate(img, args.instruction, args.object)
    generator.unload()

    payload = prompt.to_json()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")


if __name__ == "__main__":
    main()
