# Self-Improving Vision-Language Models

A vision-language model (VLM) improves itself by playing both roles of a referential game with its own weights.
As the **speaker** it describes an image; as the **listener** (the same model with the adapter switched off, i.e. frozen)
it scores how well a description identifies the true image among distractor images. The speaker is rewarded by the
listener's posterior of the true image (a contrastive, InfoNCE-style reward) and trained with REINFORCE or GRPO under a
KL anchor to the frozen model. No labels, reward model or external teacher are used; an independent SigLIP2 model is used
only for evaluation. This repository contains the training code, the evaluation and analysis tools, and the exact
configurations of the runs in the paper.

## Method

The speaker samples several descriptions per image. The frozen listener scores each description against a set of
candidate images that contains the true one, and the reward is the listener's probability for the true image. Descriptions
are reinforced relative to the other descriptions of the same image (`--algo reinforce` or `--algo grpo`), with a KL
penalty that keeps the speaker close to the frozen model. Reward kinds, advantage normalisation, batching of candidate
images and the two-stage listener are selected by flags; see `python -m sivlm.train --help` and the configs in `configs/`.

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

One configuration per run type in `configs/` (200 steps, B=32 images per batch, K=5 descriptions per image, seed 0, LoRA rank 16, bf16):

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

Step-200 results, single seed (seed 0), 500 COCO val2017 images, greedy decoding, full-length descriptions. `CHAIR-i`:
hallucinated share of object mentions (lower is better). `acc@B`: SigLIP2 retrieval accuracy of the description among `B`
random images of the 500 (mean of 5 draws). `kl_seq`: sampled KL(π‖base) per description in nats, from the final
in-training evaluation. Expect variation of a few points across seeds; the length-matched numbers (`sivlm-matched-chair`,
`sivlm-matched-siglip`) are the fairer comparison, since the arms differ in description length.

| config | words | CHAIR-i | acc@32 | acc@500 | kl_seq |
|---|---|---|---|---|---|
| base model | 19.3 | 0.069 | 0.981 | 0.870 | 0 |
| `reinforce_base` | 24.3 | 0.077 | 0.991 | 0.938 | 3.5 |
| `reinforce_lowkl` | 28.1 | 0.092 | 0.996 | 0.972 | 17.4 |
| `grpo_stdnorm` | 29.4 | 0.101 | 0.995 | 0.970 | 29.9 |
| `grpo_nostd` | 24.6 | 0.074 | 0.995 | 0.952 | 3.8 |
| `grpo_pair_baseline` | 17.5 | 0.055 | 0.981 | 0.862 | 6.9 |
| `hn_nn` | 30.2 | 0.107 | 0.996 | 0.964 | 19.9 |
| `hn_logp` | 38.0 | 0.110 | 0.995 | 0.962 | 25.2 |

## Qualitative examples

Greedy descriptions of the base model and of two trained speakers (step 200, seed 0) for COCO val2017 images. The first three
images are the first three of a seeded random draw (`random.Random(0)`) from the 500 evaluation images, not hand-picked. The last
image (bottom right) is a failure case, chosen because the `grpo_stdnorm` speaker hallucinates an object that the base model does not.
Trained speakers tend to name more attributes and relations (and are longer: see the results table), and when they
drift further from the base model they also hallucinate more. Images are loaded from the COCO site and are not redistributed
here (see the COCO terms of use).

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

The CHAIR synonym list is the work of Rohrbach et al. (2018) and is not redistributed in this repository. On first use it is
downloaded from a pinned commit of [LisaAnne/Hallucination](https://github.com/LisaAnne/Hallucination) (`data/synonyms.txt`)
into `$SIVLM_CACHE` (default `~/.cache/sivlm`, file `chair_synonyms.txt`). If you are offline, fetch it manually:

```bash
mkdir -p ~/.cache/sivlm
curl -L https://raw.githubusercontent.com/LisaAnne/Hallucination/6e4d33c4bedf6dfcd24c61bf527f40714717be47/data/synonyms.txt \
  -o ~/.cache/sivlm/chair_synonyms.txt
```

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
