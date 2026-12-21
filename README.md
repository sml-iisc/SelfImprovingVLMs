# Self-Improving Vision-Language Models

A vision-language model (VLM) improves itself by playing both roles of a referential game with its own weights.
As the **speaker** it describes an image; as the **listener** (the same model with the adapter switched off, i.e. frozen)
it scores how well a description identifies the true image among distractor images. The speaker is rewarded by the
listener's posterior of the true image (a contrastive, InfoNCE-style reward) and trained with REINFORCE or GRPO under a
KL anchor to the frozen model. No labels, reward model or external teacher are used; an independent SigLIP2 model is used
only for evaluation. This repository contains the training code, the evaluation and analysis tools, and the exact
configurations of the runs in the paper.

## Method in one page

For an image $x$ the speaker $\pi_\theta(\cdot \mid x)$ (base weights $\theta_0$ plus a LoRA adapter) samples $K$
descriptions $d_1,\dots,d_K$. The frozen listener scores each description against a candidate set
$\mathcal{C} = \{x_1,\dots,x_B\}$ containing $x$:

$$
s(d, x_j) = \frac{\log p_{\theta_0}(d \mid x_j)}{|d|^{\alpha}\,\tau},\qquad
r(x, d) = \frac{\exp s(d, x)}{\sum_{j} \exp s(d, x_j)} = P_{\text{listener}}(x \mid d),
$$

where $p_{\theta_0}(d \mid x_j)$ is the base model's likelihood of the description given image $x_j$ and the same
prompt. The training objective is

$$
J(\theta) = \mathbb{E}_{x}\,\mathbb{E}_{d \sim \pi_\theta(\cdot\mid x)}\big[\, r(x,d) - \lambda \max(0, |d| - L)\,\big] \;-\; \beta\, \mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\theta_0}(\cdot\mid x)\big),
$$

with an optional length penalty ($\lambda$, $L$). Within the group of $K$ descriptions of one image the advantage is
$A_k = r_k - \frac1K\sum_{k'} r_{k'}$ (optionally divided by the group standard deviation, `--adv_std`).

* **REINFORCE** (`--algo reinforce`): one on-policy gradient step per sampled batch, $-\sum_k A_k \log \pi_\theta(d_k \mid x)$ plus the KL term.
* **GRPO** (`--algo grpo`): the same batch is used for `--ppo_epochs` passes over `--n_minibatch` minibatches with the
  clipped token-ratio surrogate $\min(\rho_t A, \operatorname{clip}(\rho_t, 1\pm\epsilon) A)$, $\rho_t = \pi_\theta/\pi_{\text{old}}$.
* **KL anchor**: the per-token k3 estimator in the loss (`--kl_mode k3`), or the sequence log-ratio subtracted from the
  reward (`--kl_mode reward`).
* **Reward variants**: `--reward_kind prob` (posterior, default) or `logprob` (log-posterior, optionally clamped from below
  with `--logp_floor`); `--reward pair` is a baseline without negatives (own-image likelihood only).
* **Candidate sets** (`--batching`): random images, images sharing a dominant COCO category (hard negatives), or `nn`: a seed
  image plus its nearest neighbours in SigLIP2 image-embedding space within a fixed pool.
* **Two-stage listener** (`--topm`, `--tail`, `--prefilter`): only the $M$ most similar distractors (by the VLM's own
  prompt embeddings, or SigLIP) plus $R$ random tail distractors are scored exactly; tail terms are importance-weighted,
  so the softmax normaliser stays unbiased. `--topm 0` scores every candidate.

## Installation

```bash
conda env create -f environment.yml        # python 3.12, torch, transformers, peft, ...
conda activate sivlm
# or, in an existing environment:  pip install -e ".[dev]"
pytest                                     # CPU tests; GPU/model tests are skipped unless SIVLM_RUN_MODEL_TESTS=1
```

Tested with Python 3.12, PyTorch 2.14, transformers 5.22, peft 0.22 on an NVIDIA A100 80 GB. Models are downloaded from the
Hugging Face Hub on first use: speaker/listener `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, evaluator
`google/siglip2-so400m-patch16-256`.

## Data

COCO 2017 images and annotations (https://cocodataset.org/#download). Point `COCO_DIR` at a directory with this layout
(images may be unpacked folders or the original zip files):

```
$COCO_DIR/
  annotations/instances_train2017.json  captions_train2017.json
  annotations/instances_val2017.json    captions_val2017.json
  train2017/ (or train2017.zip)
  val2017/   (or val2017.zip)
```

Training samples images from `train2017`; all evaluation uses held-out `val2017` images (the reference captions are used only
for the CIDEr and CHAIR evaluation, never for training). The default is `COCO_DIR=data/coco`. Outputs go to `OUTPUT_DIR`
(default `runs`).

## Training

One configuration per run type in `configs/` (200 steps, $B=32$, $K=5$, seed 0, LoRA rank 16, bf16):

| config | algorithm | reward / candidates | KL anchor |
|---|---|---|---|
| `reinforce_base.yaml` | REINFORCE | contrastive posterior, same-category candidates | k3, β = 0.02 |
| `reinforce_lowkl.yaml` | REINFORCE | same | k3, β = 0.0033 |
| `grpo_stdnorm.yaml` | GRPO (2 epochs × 2 minibatches, ε = 0.2) | same, advantages / group std | k3, β = 0.02 |
| `grpo_nostd.yaml` | GRPO | same, group-mean advantages | k3, β = 0.02 |
| `grpo_pair_baseline.yaml` | GRPO + std-norm | own-image likelihood, no contrast (α = 1, τ = 1) | k3, β = 0.02 |
| `hn_nn.yaml` | REINFORCE | nearest-neighbour candidate sets, all 32 scored exactly | k3, β = 0.0033 |
| `hn_logp.yaml` | REINFORCE | log-posterior reward clamped at −log 32 | k3, β = 0.0033 |

```bash
export COCO_DIR=/path/to/coco OUTPUT_DIR=runs
python -m sivlm.train --config configs/reinforce_base.yaml            # any flag can be overridden, e.g. --steps 50 --seed 1
bash scripts/run.sh configs/grpo_stdnorm.yaml                         # train, then evaluate base vs. final checkpoint
sbatch scripts/slurm_example.sbatch configs/hn_nn.yaml                # cluster template (fill in the #SBATCH placeholders)
python -m sivlm.train --help                                          # all options
```

A run writes `runs/<name>/config.json`, `runs/<name>/log.jsonl` (one JSON line per step with reward, `kl_seq`, listener accuracy,
clip statistics, ...; every `--eval_every` steps a held-out evaluation line with `siglip_acc`, `siglip_logpost`, `cider`,
`mean_words`, ...), and LoRA adapters `runs/<name>/lora_step<N>`. Hardware: one 80 GB GPU fits one or two runs at the same time;
a 200-step run takes about 50–70 minutes on an A100 (about 15–20 s per step, including the periodic evaluation).

Indicative step-200 values of the seed-0 runs (held-out evaluation inside training: SigLIP2 retrieval accuracy among 32
images, mean description length in words, and `kl_seq` = sampled KL(π‖base) per description in nats; single seed, expect
variation of a few points across seeds):

| config | SigLIP2 acc@32 | words | kl_seq |
|---|---|---|---|
| `reinforce_base` | 0.930 | 24.6 | 3.5 |
| `reinforce_lowkl` | 0.981 | 28.7 | 17.4 |
| `grpo_stdnorm` | 0.977 | 29.1 | 29.9 |
| `grpo_nostd` | 0.914 | 25.3 | 3.8 |
| `grpo_pair_baseline` | 0.848 | 17.5 | 6.9 |
| `hn_nn` | 0.973 | 30.6 | 19.9 |
| `hn_logp` | 0.969 | 36.7 | 25.2 |

The base model scores 0.871 on the same held-out set.

## Evaluation and analysis

```bash
# generate descriptions for 500 val2017 images with the base model and checkpoints; CHAIR hallucination + coverage
python -m sivlm.evaluate --lora base runs/a/lora_step200 runs/b/lora_step200 --n 500 --out chair_all.json
# the same descriptions truncated to their first 15/20/25 words (length held fixed)
python -m sivlm.matched_chair  --inputs chair_all.json --words 15 20 25 --out chair_matched.json
python -m sivlm.matched_siglip --inputs chair_all.json --words 15 20 25 --out siglip_matched.json   # SigLIP2 retrieval, B = 32/128/500
python -m sivlm.tables --chair chair_matched.json --siglip siglip_matched.json --out matched_table.md
# reward-vs-KL plot of all runs in OUTPUT_DIR, and the final-step hallucination-vs-KL panels
python -m sivlm.frontier --runs runs --out frontier.png --csv frontier.csv
python -m sivlm.hallucination_frontier --runs runs --evals chair_matched.json siglip_matched.json --step 200
# per-image difficulty (base listener log-posterior in hard groups) and results per difficulty quintile
python -m sivlm.difficulty --input chair_all.json --out difficulty.json
python -m sivlm.quintiles  --chair chair_all.json --diff difficulty.json --out quintiles.md
```

The metrics are the retrieval accuracy of an independent SigLIP2 listener, CIDEr, and CHAIR (Rohrbach et al., EMNLP 2018),
re-implemented in `sivlm/chair.py` (rule-based singularisation instead of `nltk`/`pattern`; the synonym list is the one
published with CHAIR). Evaluation tools write plain JSON/CSV/Markdown/PNG files and need only `COCO_DIR`.

## Repository layout

```
sivlm/       library and command-line tools (vlm, rewards, coco, siglip, metrics, chair, train, evaluate, ...)
configs/     one YAML per run type of the paper
scripts/     run.sh (train + evaluate), slurm_example.sbatch (template)
tests/       pytest suite (CPU; model tests need a GPU)
```

## Citation

```bibtex
@misc{sivlm2026,
  title  = {Self-Improving Vision-Language Models},
  author = {Anonymous},
  year   = {2026},
  note   = {Code: https://github.com/sml-iisc/SelfImprovingVLMs}
}
```

## License

MIT, see `LICENSE`. SmolVLM2 and SigLIP2 are used under their own (Apache-2.0) licences; COCO images are subject to the COCO terms of use.
