"""Length and hallucination per image-difficulty quintile.

Bins the evaluation images by the BASE model's listener log-posterior (`sivlm.difficulty` output; rank-based
quintiles, Q1 = lowest posterior = hardest, Q5 = highest = easiest), then reports per model the mean number of words,
objects per description, CHAIR-s and CHAIR-i of the full-length descriptions.

Usage: python -m sivlm.quintiles --chair chair_all.json --diff difficulty.json --out quintiles.md
"""

import argparse
import json
import os

import numpy as np

from sivlm.chair import CHAIR


def run_name(tag):
    return "base" if tag == "base" else os.path.basename(os.path.dirname(tag.rstrip("/")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chair", required=True, help="sivlm.evaluate output")
    ap.add_argument("--diff", required=True, help="sivlm.difficulty output")
    ap.add_argument("--coco_dir", default=os.environ.get("COCO_DIR", "data/coco"))
    ap.add_argument("--models", nargs="+", default=None, help="run names (default: all models in --chair)")
    ap.add_argument("--by", default="listener_logpost", choices=["listener_logpost", "siglip_margin"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    with open(a.chair) as fh:
        C = json.load(fh)
    with open(a.diff) as fh:
        D = json.load(fh)
    caps = {run_name(t): v["per_caption"] for t, v in C.items()}
    models = a.models or list(caps)
    ids = D["image_id"]
    x = np.array(D[a.by])
    for m in models:
        assert [it["image_id"] for it in caps[m]] == ids, f"{m}: different image set/order"
    chair = CHAIR(a.coco_dir)
    q = np.empty(len(x), int)
    q[np.argsort(x, kind="stable")] = np.arange(len(x)) * 5 // len(x)

    out = [
        f"Quintiles of the base model's `{a.by}` (n={len(x)}; Q1 = lowest = hardest, Q5 = highest = easiest). "
        "Full-length descriptions.\n",
        f"| quintile | n | {a.by} min..max | mean |",
        "|---|---|---|---|",
    ]
    for k in range(5):
        s = x[q == k]
        out.append(f"| Q{k + 1} | {len(s)} | {s.min():.3f} .. {s.max():.3f} | {s.mean():.3f} |")
    out.append("")
    res = {}
    for m in models:
        res[m] = []
        for k in range(5):
            idx = np.where(q == k)[0]
            r = chair.score([ids[i] for i in idx], [caps[m][i]["caption"] for i in idx])
            res[m].append(
                {
                    "words": float(np.mean([len(caps[m][i]["caption"].split()) for i in idx])),
                    "obj": r["objects_per_caption"],
                    "CHAIRs": r["CHAIRs"],
                    "CHAIRi": r["CHAIRi"],
                }
            )
    for key, title, fmt in (
        ("words", "mean words", "{:.1f}"),
        ("obj", "objects / description", "{:.2f}"),
        ("CHAIRi", "CHAIR-i", "{:.3f}"),
        ("CHAIRs", "CHAIR-s", "{:.3f}"),
    ):
        out += [f"### {title}\n", "| model | Q1 | Q2 | Q3 | Q4 | Q5 |", "|---|---|---|---|---|---|"]
        for m in models:
            out.append(f"| {m} | " + " | ".join(fmt.format(res[m][k][key]) for k in range(5)) + " |")
        out.append("")
    if "base" in models:
        out += [
            "### word increase over base (model - base)\n",
            "| model | Q1 | Q2 | Q3 | Q4 | Q5 | Q5-Q1 |",
            "|---|---|---|---|---|---|---|",
        ]
        for m in models:
            if m == "base":
                continue
            d = [res[m][k]["words"] - res["base"][k]["words"] for k in range(5)]
            out.append(f"| {m} | " + " | ".join(f"{v:+.1f}" for v in d) + f" | {d[4] - d[0]:+.1f} |")
        out.append("")
    with open(a.out, "w") as fh:
        fh.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
