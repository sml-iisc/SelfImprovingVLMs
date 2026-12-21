"""Markdown table of the matched-length evaluation: one block per view (full length, first N words), one row per model.

Inputs: `sivlm.matched_chair` and `sivlm.matched_siglip` outputs (same models).
Usage: python -m sivlm.tables --chair chair_matched.json --siglip siglip_matched.json --out matched_table.md
"""

import argparse
import json
import os


def run_name(tag):
    return "base" if tag == "base" else os.path.basename(os.path.dirname(tag.rstrip("/")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chair", required=True, help="matched_chair output")
    ap.add_argument("--siglip", required=True, help="matched_siglip output")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.chair) as fh:
        C = json.load(fh)
    with open(a.siglip) as fh:
        S = json.load(fh)
    views = [v for v in next(iter(C.values())) if v != "sent1"]
    bs = sorted(int(b) for b in next(iter(S.values()))["full"])
    out = [
        "CHAIR-s / CHAIR-i: lower is better. SigLIP acc = SigLIP2 description -> image retrieval among B random "
        "images (5 seeds). `wN` = descriptions truncated to their first N words.\n"
    ]
    for vn in views:
        title = "full length" if vn == "full" else f"first {vn[1:]} words"
        out += [
            f"### {title}\n",
            "| model | words | obj/desc | coverage | CHAIR-s | CHAIR-i | "
            + " | ".join(f"SigLIP@{b}" for b in bs)
            + " |",
            "|---|---|---|---|---|---|" + "---|" * len(bs),
        ]
        for tag in C:
            c, s = C[tag][vn], S[tag][vn]
            out.append(
                f"| {run_name(tag)} | {c['words']:.1f} | {c['objects_per_caption']:.2f} | {c['coverage']:.3f} | "
                f"{c['CHAIRs']:.3f} | {c['CHAIRi']:.3f} | " + " | ".join(f"{s[str(b)]['acc']:.3f}" for b in bs) + " |"
            )
        out.append("")
    with open(a.out, "w") as fh:
        fh.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
