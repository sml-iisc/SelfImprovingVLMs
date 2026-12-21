"""Reward-vs-KL frontier of training runs: one marker per (run, evaluation step).

x = kl_seq, the sampled estimate of KL(pi || base) per description (mean over the --win training steps up to and
including the evaluation step); y = held-out SigLIP2 retrieval accuracy of the training-time evaluation.
Runs are the sub-directories of --runs written by `sivlm.train` (log.jsonl + config.json) and are coloured by
algorithm / advantage normalisation / reward.

Usage: python -m sivlm.frontier --runs runs --out frontier.png --csv frontier.csv
"""

import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def run_label(cfg):
    """Short description of a run's configuration, e.g. 'GRPO + std-norm' or 'REINFORCE (pair baseline)'."""
    label = "GRPO" if cfg.get("algo") == "grpo" else "REINFORCE"
    if cfg.get("adv_std"):
        label += " + std-norm"
    if cfg.get("reward") == "pair":
        label += " (pair baseline)"
    elif cfg.get("reward_kind") == "logprob":
        label += " (log-posterior reward)"
    elif cfg.get("batching") == "nn":
        label += " (nearest-neighbour batches)"
    return label


def load_runs(runs_dir):
    """{name: (config, train rows by step, eval rows by step)} for every run directory with a log."""
    out = {}
    for name in sorted(os.listdir(runs_dir)):
        log_path = os.path.join(runs_dir, name, "log.jsonl")
        cfg_path = os.path.join(runs_dir, name, "config.json")
        if not (os.path.exists(log_path) and os.path.exists(cfg_path)):
            continue
        with open(cfg_path) as fh:
            cfg = json.load(fh)
        with open(log_path) as fh:
            rows = [json.loads(line) for line in fh]
        out[name] = (
            cfg,
            {r["step"]: r for r in rows if not r.get("eval")},
            {r["step"]: r for r in rows if r.get("eval")},
        )
    return out


def window_kl(train, step, win):
    vals = [train[t]["kl_seq"] for t in range(step - win + 1, step + 1) if t in train and "kl_seq" in train[t]]
    return float(np.mean(vals)) if vals else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.environ.get("OUTPUT_DIR", "runs"))
    ap.add_argument("--out", default="frontier.png")
    ap.add_argument("--csv", default="frontier.csv")
    ap.add_argument("--win", type=int, default=10)
    a = ap.parse_args(argv)

    rows = []
    for name, (cfg, train, evals) in load_runs(a.runs).items():
        for step, r in sorted(evals.items()):
            if step == 0 or "siglip_acc" not in r:
                continue
            rows.append(
                {
                    "run": name,
                    "label": run_label(cfg),
                    "step": step,
                    "kl_seq": window_kl(train, step, a.win),
                    "beta": cfg["beta"],
                    "kl_mode": cfg.get("kl_mode", "k3"),
                    "siglip_acc": r["siglip_acc"],
                    "siglip_logpost": r["siglip_logpost"],
                    "mean_words": r["mean_words"],
                }
            )
    if not rows:
        raise SystemExit(f"no evaluated runs found in {a.runs}")
    keys = list(rows[0])
    with open(a.csv, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

    labels = sorted({r["label"] for r in rows})
    colours = {lab: plt.get_cmap("tab10")(i % 10) for i, lab in enumerate(labels)}
    fig, ax = plt.subplots(figsize=(7, 5))
    for run in sorted({r["run"] for r in rows}):
        rs = [r for r in rows if r["run"] == run]
        c = colours[rs[0]["label"]]
        xs, ys = [r["kl_seq"] for r in rs], [r["siglip_acc"] for r in rs]
        ax.plot(xs, ys, "-", color=c, alpha=0.25, lw=1)
        ax.scatter(xs, ys, color=c, s=[20 + r["step"] / 3 for r in rs], alpha=0.8)
        ax.annotate(run, (xs[-1], ys[-1]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    for lab in labels:
        ax.scatter([], [], color=colours[lab], label=lab)
    ax.set_xlabel("kl_seq: KL(pi || base) per description (nats)")
    ax.set_ylabel("held-out SigLIP2 retrieval accuracy")
    ax.set_title("Reward vs KL (marker size grows with the training step)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out, dpi=160)
    print(f"wrote {a.out} and {a.csv} ({len(rows)} points)")


if __name__ == "__main__":
    main()
