"""Per-image difficulty of the evaluation images, computed from the BASE model's own descriptions.

For each image n (with the base description d_n):
  listener_logpost  log p(n | d_n) under the frozen base listener (same scoring as training, --tau), among n and its
                    B-1 nearest images by SigLIP image embedding (a hard B-way group; random groups saturate)
  siglip_margin     S[n, n] - max_{j != n} S[n, j] over all images (SigLIP2 description -> image logits)

Input: `sivlm.evaluate` output containing the 'base' entry.
Usage: python -m sivlm.difficulty --input chair_all.json --out difficulty.json
"""

import argparse
import json
import os

import numpy as np
import torch

from sivlm.coco import COCO_DIR, open_image
from sivlm.siglip import SigLIP
from sivlm.vlm import PROMPTS, VLM


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    ap.add_argument("--siglip", default="google/siglip2-so400m-patch16-256")
    ap.add_argument("--B", type=int, default=32, help="group size (the image plus its B-1 nearest neighbours)")
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=0, help="only the first n images (0 = all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    with open(a.input) as fh:
        items = json.load(fh)[a.tag]["per_caption"]
    if a.n:
        items = items[: a.n]
    ids = [it["image_id"] for it in items]
    caps = [it["caption"] for it in items]
    with open(os.path.join(COCO_DIR, "annotations", "instances_val2017.json")) as fh:
        inst = json.load(fh)
    files = {im["id"]: im["file_name"] for im in inst["images"]}
    images = []
    for i in ids:
        im = open_image("val2017", files[i])
        im.thumbnail((768, 768))
        images.append(im.convert("RGB"))

    sig = SigLIP(a.siglip)
    S = sig.score_matrix(images, caps)  # [descriptions, images]
    emb = sig.image_embeds(images)  # L2-normalised numpy array
    off = S.copy()
    np.fill_diagonal(off, -np.inf)
    margin = np.diag(S) - off.max(1)
    sim = emb @ emb.T
    cands = [[n] + [int(j) for j in np.argsort(-sim[n]) if j != n][: a.B - 1] for n in range(len(ids))]
    del sig
    torch.cuda.empty_cache()

    vlm = VLM(a.model, dtype=torch.bfloat16)
    vlm.model.eval()
    cap_ids = [vlm.tok(c, add_special_tokens=False)["input_ids"] or [vlm.pad_id] for c in caps]
    L = np.full((len(ids), len(ids)), -np.inf)
    chunk = 50  # score images in chunks so that pixel tensors of all images are never held at once
    for j0 in range(0, len(ids), chunk):
        js = range(j0, min(j0 + chunk, len(ids)))
        sub = [[j - j0 for j in cands[n] if j in js] for n in range(len(ids))]
        Lc, _ = vlm.score_cached(vlm.prep([images[j] for j in js], PROMPTS["short"]), cap_ids, bs=128, cands=sub)
        L[:, j0 : j0 + len(js)] = Lc.numpy()
        print(f"scored images {j0}-{js[-1]}", flush=True)
    logpost = np.array(
        [L[n, cands[n]][0] / a.tau - np.logaddexp.reduce(L[n, cands[n]] / a.tau) for n in range(len(ids))]
    )
    acc = np.mean([np.argmax(L[n, cands[n]]) == 0 for n in range(len(ids))])
    print(
        f"listener acc@{a.B} (hard groups) {acc:.3f}  mean logpost {logpost.mean():.3f}  "
        f"siglip margin mean {margin.mean():.2f}",
        flush=True,
    )
    with open(a.out, "w") as fh:
        json.dump(
            {
                "image_id": ids,
                "listener_logpost": logpost.tolist(),
                "siglip_margin": margin.tolist(),
                "B": a.B,
                "tau": a.tau,
                "groups": f"self + {a.B - 1} SigLIP-image nearest neighbours",
            },
            fh,
        )


if __name__ == "__main__":
    main()
