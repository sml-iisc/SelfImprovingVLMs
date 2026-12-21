"""CHAIR at matched length: re-score saved descriptions truncated to their first N words (and to their first
sentence), so that models that write more are not penalised just for length.

Inputs are `sivlm.evaluate` outputs ({tag: {"per_caption": [{"image_id", "caption"}, ...]}}).
Usage: python -m sivlm.matched_chair --inputs chair_all.json --words 15 20 25 --out chair_matched.json
"""

import argparse
import json
import os
import re

from sivlm.chair import CHAIR


def first_words(text, n):
    return " ".join(text.split()[:n])


def first_sentence(text):
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]


def run_name(tag):
    """'<dir>/<run>/lora_step200' -> '<run>'; 'base' stays 'base'."""
    return "base" if tag == "base" else os.path.basename(os.path.dirname(tag.rstrip("/")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--words", type=int, nargs="+", default=[15, 20, 25])
    ap.add_argument("--coco_dir", default=os.environ.get("COCO_DIR", "data/coco"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    chair = CHAIR(a.coco_dir)
    models = {}
    for p in a.inputs:
        with open(p) as fh:
            for tag, v in json.load(fh).items():
                models.setdefault(tag, v["per_caption"])  # first occurrence wins (base appears in several files)

    views = {"full": lambda c: c, "sent1": first_sentence}
    for n in a.words:
        views[f"w{n}"] = lambda c, n=n: first_words(c, n)
    res = {}
    for tag, items in models.items():
        ids = [it["image_id"] for it in items]
        res[tag] = {}
        for vn, f in views.items():
            caps = [f(it["caption"]) for it in items]
            s = chair.score(ids, caps)
            res[tag][vn] = {k: round(s[k], 4) for k in ("CHAIRs", "CHAIRi", "coverage", "objects_per_caption")}
            res[tag][vn]["words"] = round(sum(len(c.split()) for c in caps) / len(caps), 1)

    print(f"{'model':38s} " + " ".join(f"{vn:>10s}" for vn in views))
    for key in ("CHAIRs", "CHAIRi", "coverage", "words"):
        print(f"--- {key}")
        for tag in res:
            print(f"{run_name(tag):38s} " + " ".join(f"{res[tag][vn][key]:10.3f}" for vn in views))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
