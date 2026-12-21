"""Hallucination vs KL at the final step: held-out SigLIP2 accuracy, CHAIR-i at N words and CHAIR-i at full length,
each against kl_seq, for every run that has a matched-length evaluation (`sivlm.matched_chair`).

x = kl_seq (mean of the last --win training steps); the base model is plotted at kl 0.
Usage: python -m sivlm.hallucination_frontier --runs runs --evals chair_matched.json siglip_matched.json \
           --step 200 --words 20 --out hallucination_frontier.png --csv hallucination_frontier.csv
"""

import argparse
import json
import os

import matplotlib
import numpy as np

from sivlm.frontier import load_runs, run_label
from sivlm.matched_chair import run_name

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.environ.get("OUTPUT_DIR", "runs"))
    ap.add_argument(
        "--evals",
        nargs=2,
        required=True,
        metavar=("CHAIR_MATCHED", "SIGLIP_MATCHED"),
        help="outputs of sivlm.matched_chair and sivlm.matched_siglip (same models, same order)",
    )
    ap.add_argument("--step", type=int, default=200, help="training step of the evaluated checkpoints")
    ap.add_argument("--words", type=int, default=20, help="truncation length of the middle panel")
    ap.add_argument("--win", type=int, default=10)
    ap.add_argument("--out", default="hallucination_frontier.png")
    ap.add_argument("--csv", default="hallucination_frontier.csv")
    a = ap.parse_args(argv)

    with open(a.evals[0]) as fh:
        chair = json.load(fh)
    with open(a.evals[1]) as fh:
        sig = json.load(fh)
    runs = load_runs(a.runs)
    view = f"w{a.words}"
    rows = {}
    for tag, v in chair.items():
        name = run_name(tag)
        if name == "base":
            kl, label, acc = 0.0, "base", None
            for _, _, evals in runs.values():
                if 0 in evals and "siglip_acc" in evals[0]:
                    acc = evals[0]["siglip_acc"]
                    break
        elif name in runs and a.step in runs[name][2]:
            cfg, train, evals = runs[name]
            vals = [train[t]["kl_seq"] for t in range(a.step - a.win + 1, a.step + 1) if t in train]
            kl, label, acc = float(np.mean(vals)), run_label(cfg), evals[a.step]["siglip_acc"]
        else:
            print(f"skipping {tag}: no training log with step {a.step}")
            continue
        bmax = max(sig[tag]["full"], key=int)  # retrieval among the largest group size
        rows[name] = {
            "label": label,
            "kl_seq": kl,
            "siglip_acc_train_eval": acc,
            "words_full": v["full"]["words"],
            f"CHAIRi_{view}": v[view]["CHAIRi"],
            "CHAIRi_full": v["full"]["CHAIRi"],
            "acc_full": sig[tag]["full"][bmax]["acc"],
            f"acc_{view}": sig[tag][view][bmax]["acc"],
        }
    if not rows:
        raise SystemExit("no run matched the evaluated checkpoints")
    keys = ["run"] + list(next(iter(rows.values())))
    with open(a.csv, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for name, r in rows.items():
            fh.write(
                ",".join([name] + [f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for k in keys[1:]]) + "\n"
            )

    labels = sorted({r["label"] for r in rows.values()})
    colours = {lab: ("black" if lab == "base" else plt.get_cmap("tab10")(i % 10)) for i, lab in enumerate(labels)}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    panels = (
        ("siglip_acc_train_eval", "held-out SigLIP2 accuracy (training-time evaluation)"),
        (f"CHAIRi_{view}", f"CHAIR-i, first {a.words} words"),
        ("CHAIRi_full", "CHAIR-i, full descriptions"),
    )
    for ax, (key, ylabel) in zip(axs, panels):
        for name, r in rows.items():
            if r[key] is None:
                continue
            ax.scatter(r["kl_seq"], r[key], color=colours[r["label"]], s=45)
            ax.annotate(name, (r["kl_seq"], r[key]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel(f"kl_seq at step {a.step} (nats per description; symlog)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    for lab in labels:
        axs[0].scatter([], [], color=colours[lab], label=lab)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out, dpi=160)
    print(f"wrote {a.out} and {a.csv} ({len(rows)} models)")


if __name__ == "__main__":
    main()
