<div align="center">

# Self-Improving VLMs with Communication Games

**A vision-language model gets better by describing images to a frozen copy of itself.**<br>
No labels · no reward model · no teacher model

[![arXiv](https://img.shields.io/badge/arXiv-2507.08610-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.08610)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F5ECD.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-1E8A7A.svg?logo=python&logoColor=white)](environment.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Model: SmolVLM2](https://img.shields.io/badge/%F0%9F%A4%97%20Model-SmolVLM2--500M-FFD21E.svg)](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)

Parag Dutta · Ambedkar Dukkipati<br>
Indian Institute of Science, Bengaluru

[**Paper**](https://arxiv.org/abs/2507.08610) · [**Quick start**](#quick-start) · [**Results**](#results) · [**Citation**](#citation)

<img src="assets/teaser.png" width="100%" alt="The communication game: the speaker describes a target image, the frozen listener picks it out among distractors, and the listener's posterior is the reward.">

</div>

## TL;DR

One VLM plays both roles of a referential (Lewis) game. As the **speaker** it describes an image. As the **listener**, the same
model with its adapter switched off (so frozen) scores how well the description singles out the true image among similar
distractors. The listener's posterior on the true image is the reward. The speaker is trained with REINFORCE or GRPO, with a
KL anchor that keeps it close to the frozen model.

- **Self-contained signal.** The reward comes from the model's own frozen judgement. An independent SigLIP2 model is used
  only for evaluation.
- **Better descriptions.** On 500 held-out COCO images, SigLIP2 retrieval accuracy among all 500 images rises from **0.870**
  for the base SmolVLM2-500M to **0.938–0.972** after 200 steps.
- **No collusion.** Because the listener is frozen, the speaker cannot drift into a private code that only it understands.
- **Drift is the dial.** Accuracy and hallucination (CHAIR) both follow the KL distance from the base model, whatever the
  optimiser or reward shape. The KL anchor sets the trade-off.

## How it works

<p align="center"><img src="assets/method.png" width="100%" alt="Method: inputs from a shared category, the speaker samples K messages, the frozen listener scores them against the candidates, and the group-relative reward updates only the LoRA adapter."></p>

1. **Inputs.** A batch of $B$ images is drawn from one coarse COCO category, so naming the category earns nothing.
2. **Speak.** The speaker (base model + LoRA adapter) samples $K$ descriptions per image.
3. **Listen.** The frozen listener scores every description against the candidate images,
   $s_{ij}=\tfrac1\tau\log\pi_0(m\mid x_j)$. A two-stage normaliser scores the target and the top-$M$ candidates exactly and samples
   the rest, which keeps the cost well below $B^2$.
4. **Reward and update.** The reward is $r = P_0(i\mid m) - \lambda\,(|m|-T)_+$. Advantages are taken within each image's group,
   and the update is REINFORCE or GRPO with a KL anchor $\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_0)$. Gradients reach only the adapter.

Reward kinds, advantage normalisation, candidate batching and the listener settings are all flags; see
`python -m sivlm.train --help` and the YAML files in [`configs/`](configs).

## Quick start

```bash
git clone https://github.com/sml-iisc/SelfImprovingVLMs && cd SelfImprovingVLMs
conda env create -f environment.yml && conda activate sivlm      # or: pip install -e ".[dev]"
pytest                                                            # CPU tests; set SIVLM_RUN_MODEL_TESTS=1 for GPU/model tests

export COCO_DIR=/path/to/coco OUTPUT_DIR=runs
bash scripts/run.sh configs/reinforce_base.yaml                   # train 200 steps, then evaluate base vs. final checkpoint
```

> [!NOTE]
> Tested with Python 3.12, PyTorch 2.14, transformers 5.22 and peft 0.22 on an NVIDIA A100 80 GB. A 200-step run takes about
> 50–70 minutes (15–20 s per step, including the periodic evaluation), and one 80 GB GPU fits one or two runs at the same time.
> Models are downloaded from the Hugging Face Hub on first use: speaker/listener
> [`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct), evaluator
> [`google/siglip2-so400m-patch16-256`](https://huggingface.co/google/siglip2-so400m-patch16-256).

### Data

COCO 2017 images and annotations ([download](https://cocodataset.org/#download)). Point `COCO_DIR` at a directory with this
layout (images may be unpacked folders or the original zip files):

```
$COCO_DIR/
  annotations/instances_train2017.json  captions_train2017.json
  annotations/instances_val2017.json    captions_val2017.json
  train2017/ (or train2017.zip)
  val2017/   (or val2017.zip)
```

Training samples images from `train2017`. All evaluation uses held-out `val2017` images. The reference captions are used only
for the CIDEr and CHAIR evaluation, never for training. Defaults: `COCO_DIR=data/coco`, `OUTPUT_DIR=runs`.

## Training

There is one configuration per run type in [`configs/`](configs). All use 200 steps, B = 32 images per batch, K = 5 descriptions per image,
seed 0, LoRA rank 16 and bf16.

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
python -m sivlm.train --config configs/reinforce_base.yaml     # any flag can be overridden, e.g. --steps 50 --seed 1
bash scripts/run.sh configs/grpo_stdnorm.yaml                  # train, then evaluate base vs. final checkpoint
sbatch scripts/slurm_example.sbatch configs/hn_nn.yaml         # cluster template (fill in the #SBATCH placeholders)
```

<details>
<summary><b>Run outputs</b></summary>

A run writes:
- `runs/<name>/config.json`;
- `runs/<name>/log.jsonl`, with one JSON line per step (reward, `kl_seq`, listener accuracy, clip statistics, ...). Every
  `--eval_every` steps it also writes a held-out evaluation line (`siglip_acc`, `siglip_logpost`, `cider`, `mean_words`, ...);
- the LoRA adapters `runs/<name>/lora_step<N>`.

</details>

## Results

The table shows step-200 results for seed 0 on 500 COCO val2017 images, with greedy decoding and full-length descriptions.
Columns:
- `CHAIR-i`: hallucinated share of object mentions (lower is better);
- `acc@B`: SigLIP2 retrieval accuracy of the description among `B` random images of the 500 (mean of 5 draws);
- `kl_seq`: sampled KL(π‖base) per description in nats, from the final in-training evaluation.

| config | words | CHAIR-i ↓ | acc@32 ↑ | acc@500 ↑ | kl_seq |
|---|---|---|---|---|---|
| base model | 19.3 | 0.069 | 0.981 | 0.870 | 0 |
| `reinforce_base` | 24.3 | 0.077 | 0.991 | 0.938 | 3.5 |
| `reinforce_lowkl` | 28.1 | 0.092 | 0.996 | 0.972 | 17.4 |
| `grpo_stdnorm` | 29.4 | 0.101 | 0.995 | 0.970 | 29.9 |
| `grpo_nostd` | 24.6 | 0.074 | 0.995 | 0.952 | 3.8 |
| `grpo_pair_baseline` | 17.5 | 0.055 | 0.981 | 0.862 | 6.9 |
| `hn_nn` | 30.2 | 0.107 | 0.996 | 0.964 | 19.9 |
| `hn_logp` | 38.0 | 0.110 | 0.995 | 0.962 | 25.2 |

> [!IMPORTANT]
> These are single-seed numbers, and they vary by a few points across seeds. The arms also differ in description length, so the
> length-matched comparison (`sivlm-matched-chair`, `sivlm-matched-siglip`, below) is the fairer one. The likelihood-only
> baseline (`grpo_pair_baseline`) does not improve on the base model: the gain comes from the contrast with distractor images.

### Qualitative examples

Greedy descriptions of the base model and of two trained speakers (step 200, seed 0) for COCO val2017 images. The first three
images are the first three of a seeded random draw (`random.Random(0)`) from the 500 evaluation images, not hand-picked. The last
image (bottom right) is a failure case, chosen because the `grpo_stdnorm` speaker hallucinates an object that the base model does not.
Trained speakers tend to name more attributes and relations (and are longer: see the results table), and when they
drift further from the base model they also hallucinate more. The images in this grid are loaded from the COCO site (see the COCO terms of use).

<table>
<tr>
<td width="50%" valign="top">
<img src="http://images.cocodataset.org/val2017/000000193674.jpg" width="100%"><br>
<sub>val2017 #193674</sub><br>
<b>Base model:</b> A person in a wetsuit is standing in the ocean holding a surfboard, with the ocean waves crashing around them.<br>
<b><code>reinforce_base</code>:</b> A person in a wetsuit is standing in the shallow water near the ocean, holding a white surfboard and looking at the ocean.<br>
<b><code>grpo_stdnorm</code>:</b> A person in a black wetsuit is standing on a white surfboard in shallow ocean water, bending over to adjust it, with waves crashing in the background.<br>
</td>
<td width="50%" valign="top">
<img src="http://images.cocodataset.org/val2017/000000042070.jpg" width="100%"><br>
<sub>val2017 #42070</sub><br>
<b>Base model:</b> A large blue and white bus with the word "CROSSTOWN" on the front is driving down a street.<br>
<b><code>reinforce_base</code>:</b> A large blue and white bus with the number 51 on the front is driving down a street in Crosstown, with a building in the background.<br>
<b><code>grpo_stdnorm</code>:</b> A large blue and white Crosstown bus with a 18W11 license tag is driving down a street with a brick building and a pole in the background.<br>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="http://images.cocodataset.org/val2017/000000542776.jpg" width="100%"><br>
<sub>val2017 #542776</sub><br>
<b>Base model:</b> A small bird perched on top of a book, with a person's hand holding it, is the main focus of this image.<br>
<b><code>reinforce_base</code>:</b> A small bird perched on top of an open book, with a person's hand holding it, is the main subject of this image.<br>
<b><code>grpo_stdnorm</code>:</b> A small dark-colored bird perched on top of an open book is perched on a person's hand, surrounded by a wooden bench and red brick wall in the background. <i>(CHAIR flags: bench)</i><br>
</td>
<td width="50%" valign="top">
<img src="http://images.cocodataset.org/val2017/000000289415.jpg" width="100%"><br>
<sub>val2017 #289415</sub><br>
<b>Base model:</b> A chef is preparing a pizza in a kitchen, surrounded by several pizzas on metal trays, with a person in the background.<br>
<b><code>reinforce_base</code>:</b> A chef in a white uniform is preparing pizzas on a countertop, surrounded by several pizzas on white plates, with a person in the background holding a knife. <i>(CHAIR flags: knife)</i><br>
<b><code>grpo_stdnorm</code>:</b> A line of freshly baked pizzas on metal trays are lined on a countertop featuring a person in white chef's attire behind a stand holding a knife. Several slices are missing from the front plates. <i>(CHAIR flags: knife)</i><br>
</td>
</tr>
</table>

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
re-implemented in `sivlm/chair.py` (rule-based singularisation instead of `nltk`/`pattern`; the synonym list published with
CHAIR is downloaded on first use, see below). Evaluation tools write plain JSON/CSV/Markdown/PNG files and need only `COCO_DIR`.

<details>
<summary><b>CHAIR synonym list (downloaded on first use)</b></summary>

The CHAIR synonym list is the work of Rohrbach et al. (2018) and is not redistributed in this repository. On first use it is
downloaded from a pinned commit of [LisaAnne/Hallucination](https://github.com/LisaAnne/Hallucination) (`data/synonyms.txt`)
into `$SIVLM_CACHE` (default `~/.cache/sivlm`, file `chair_synonyms.txt`). If you are offline, fetch it manually:

```bash
mkdir -p ~/.cache/sivlm
curl -L https://raw.githubusercontent.com/LisaAnne/Hallucination/6e4d33c4bedf6dfcd24c61bf527f40714717be47/data/synonyms.txt \
  -o ~/.cache/sivlm/chair_synonyms.txt
```

</details>

## Repository layout

```
sivlm/       library and command-line tools (vlm, rewards, coco, siglip, metrics, chair, train, evaluate, ...)
configs/     one YAML per run type of the paper
scripts/     run.sh (train + evaluate), slurm_example.sbatch (template)
tests/       pytest suite (CPU; model tests need a GPU)
assets/      figures used in this README
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{dutta2025selfimproving,
  title   = {Self-Improving Foundation Models with Communication Games},
  author  = {Dutta, Parag and Dukkipati, Ambedkar},
  journal = {arXiv preprint arXiv:2507.08610},
  year    = {2025},
  url     = {https://arxiv.org/abs/2507.08610}
}
```

## License

The code is released under the [MIT License](LICENSE). SmolVLM2 and SigLIP2 are used under their own Apache-2.0 licences. COCO
images, including the thumbnails in `assets/teaser.png`, are subject to the [COCO terms of use](https://cocodataset.org/#termsofuse).
