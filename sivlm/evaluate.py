"""CHAIR hallucination and coverage of the speaker, on held-out COCO val2017 images.

The base model and any number of LoRA checkpoints are evaluated on the same fixed random subset of val2017
(seed 0; training uses train2017). Output: one JSON entry per model with the CHAIR metrics and every generated
description (input of the matched-length and difficulty analyses).

Usage: python -m sivlm.evaluate --lora base runs/my_run/lora_step200 --n 500 --out chair_all.json
"""

import argparse
import json
import random
import time

import numpy as np
import torch

from sivlm.chair import CHAIR
from sivlm.coco import COCO_DIR, open_image
from sivlm.vlm import PROMPTS, VLM


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    ap.add_argument(
        "--lora", nargs="*", default=["base"], help="adapter directories; 'base' = the model without adapter"
    )
    ap.add_argument("--n", type=int, default=500, help="number of val2017 images")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--max_new_tokens", type=int, default=60)
    ap.add_argument("--out", default=None, help="JSON file for the results")
    a = ap.parse_args(argv)

    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    chair = CHAIR(COCO_DIR)
    with open(f"{COCO_DIR}/annotations/instances_val2017.json") as fh:
        inst = json.load(fh)
    files = {im["id"]: im["file_name"] for im in inst["images"]}
    ids = sorted(i for i in files if chair.gt_inst.get(i))
    ids = random.Random(0).sample(ids, a.n)
    images = []
    for i in ids:
        im = open_image("val2017", files[i])
        im.thumbnail((768, 768))
        images.append(im)

    vlm = VLM(a.model, dtype=dt)
    vlm.model.eval()
    results = {}
    for lora in a.lora:
        t = time.time()
        if lora == "base":
            model, tag = vlm.model, "base"
        else:
            from peft import PeftModel

            model, tag = PeftModel.from_pretrained(vlm.model, lora).eval(), lora.rstrip("/")
        vlm_model, vlm.model = vlm.model, model
        caps = vlm.describe(images, PROMPTS["short"], max_new_tokens=a.max_new_tokens)
        vlm.model = vlm_model
        if lora != "base":
            vlm.model = model.unload()  # back to the clean base model for the next adapter
        r = chair.score(ids, caps)
        r["mean_words"] = float(np.mean([len(c.split()) for c in caps]))
        print(
            f"{tag}: CHAIRs {r['CHAIRs']:.3f}  CHAIRi {r['CHAIRi']:.3f}  coverage {r['coverage']:.3f}  "
            f"objects/desc {r['objects_per_caption']:.2f}  words {r['mean_words']:.1f}  ({time.time() - t:.0f}s)",
            flush=True,
        )
        results[tag] = r
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
