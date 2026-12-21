"""Independent-listener (SigLIP2) retrieval of saved descriptions at matched length: full descriptions, first
sentence, and first N words. Retrieval is description -> image among the images of the file (random groups of B),
so it measures how identifying the descriptions are with length held fixed.

Inputs are `sivlm.evaluate` outputs.
Usage: python -m sivlm.matched_siglip --inputs chair_all.json --words 15 20 25 --out siglip_matched.json
"""

import argparse
import json
import os
import re

from sivlm.coco import COCO_DIR, open_image
from sivlm.metrics import report
from sivlm.siglip import SigLIP


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--words", type=int, nargs="+", default=[15, 20, 25])
    ap.add_argument("--siglip", default="google/siglip2-so400m-patch16-256")
    ap.add_argument("--Bs", type=int, nargs="+", default=[32, 128, 500])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    models = {}
    for p in a.inputs:
        with open(p) as fh:
            for tag, v in json.load(fh).items():
                models.setdefault(tag, v["per_caption"])
    ids = [it["image_id"] for it in next(iter(models.values()))]
    for tag, items in models.items():
        assert [it["image_id"] for it in items] == ids, f"{tag}: different image set/order"

    with open(os.path.join(COCO_DIR, "annotations", "instances_val2017.json")) as fh:
        inst = json.load(fh)
    files = {im["id"]: im["file_name"] for im in inst["images"]}
    images = [open_image("val2017", files[i]).convert("RGB") for i in ids]
    sig = SigLIP(a.siglip)

    views = {"full": lambda c: c, "sent1": lambda c: re.split(r"(?<=[.!?])\s", c.strip(), maxsplit=1)[0]}
    for n in a.words:
        views[f"w{n}"] = lambda c, n=n: " ".join(c.split()[:n])
    res = {}
    for tag, items in models.items():
        res[tag] = {}
        for vn, f in views.items():
            caps = [f(it["caption"]) for it in items]
            S = sig.score_matrix(images, caps)  # [descriptions, images]
            r = report(S, Bs=tuple(b for b in a.Bs if b <= len(ids)), seeds=5)
            res[tag][vn] = {
                str(b): {"acc": round(v["acc"], 4), "logpost": round(v["logpost"], 3)} for b, v in r.items()
            }
            print(tag, vn, {b: v["acc"] for b, v in res[tag][vn].items()}, flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
