"""COCO 2017 data access: image reading (unpacked folder or zip), the training image sampler (random, same-category or
nearest-neighbour candidate sets), and the held-out evaluation blocks.

Same-category blocks (hard negatives):

Each image gets a dominant category = the category with the largest total instance area.
Images are grouped by dominant category into blocks of `block` images; blocks are taken
round-robin over categories so no single category (e.g. person) dominates.
"""

import json
import os
import random
from collections import defaultdict

import numpy as np
from PIL import Image

COCO_DIR = os.environ.get("COCO_DIR", "data/coco")  # layout: see README
_ZIPS = {}


def open_image(split, fname):
    """Read from {COCO_DIR}/{split}/fname if unpacked, else straight from {split}.zip
    (avoids unpacking 118k small files on a network filesystem)."""
    d = f"{COCO_DIR}/{split}"
    if os.path.isdir(d):
        return Image.open(f"{d}/{fname}").convert("RGB")
    import io
    import zipfile

    if split not in _ZIPS:
        _ZIPS[split] = zipfile.ZipFile(f"{COCO_DIR}/{split}.zip")
    return Image.open(io.BytesIO(_ZIPS[split].read(f"{split}/{fname}"))).convert("RGB")


def load_coco_same_category(n, block, seed=0, size=768, split="val2017"):
    inst = json.load(open(f"{COCO_DIR}/annotations/instances_{split}.json"))
    caps = json.load(open(f"{COCO_DIR}/annotations/captions_{split}.json"))
    cat_name = {c["id"]: c["name"] for c in inst["categories"]}
    area = defaultdict(lambda: defaultdict(float))
    for a in inst["annotations"]:
        area[a["image_id"]][a["category_id"]] += a["area"]
    refs = defaultdict(list)
    for a in caps["annotations"]:
        refs[a["image_id"]].append(a["caption"].strip())
    files = {im["id"]: im["file_name"] for im in inst["images"]}
    by_cat = defaultdict(list)
    for iid, d in area.items():
        by_cat[max(d, key=d.get)].append(iid)
    rng = random.Random(seed)
    blocks = defaultdict(list)
    for c, ids in by_cat.items():
        rng.shuffle(ids)
        for s in range(0, len(ids) - block + 1, block):
            blocks[c].append(ids[s : s + block])
    order, cats = [], sorted(blocks, key=lambda c: -len(blocks[c]))
    while len(order) < n // block and any(blocks[c] for c in cats):
        for c in cats:
            if blocks[c] and len(order) < n // block:
                order.append((c, blocks[c].pop()))
    items = []
    for c, ids in order:
        for iid in ids:
            im = open_image(split, files[iid])
            im.thumbnail((size, size))
            items.append({"id": iid, "image": im, "ref": refs[iid][0], "refs": refs[iid], "cat": cat_name[c]})
    return items


class COCOSampler:
    """Training image sampler. mode='random': uniform images; mode='category': all B images share a
    dominant category; mode='nn': a seed image plus its nearest neighbours in SigLIP embedding space
    (call build_nn_pool first). Images are loaded lazily."""

    def __init__(self, split="train2017", mode="random", exclude=(), seed=0, size=768):
        inst = json.load(open(f"{COCO_DIR}/annotations/instances_{split}.json"))
        area = defaultdict(lambda: defaultdict(float))
        for a in inst["annotations"]:
            area[a["image_id"]][a["category_id"]] += a["area"]
        exclude = set(exclude)
        self.files = {im["id"]: im["file_name"] for im in inst["images"] if im["id"] not in exclude}
        self.by_cat = defaultdict(list)
        for iid, d in area.items():
            if iid in self.files:
                self.by_cat[max(d, key=d.get)].append(iid)
        self.ids = list(self.files)
        self.split, self.mode, self.size = split, mode, size
        self.rng = random.Random(seed)

    def build_nn_pool(self, sig, pool, cache=None, bs=128):
        """mode='nn': embed a fixed random pool of `pool` training images with SigLIP (image tower, L2-normalised),
        cached on disk; batches are then a seed image + its nearest neighbours in that space (hard negatives)."""
        ids = sorted(self.files)
        ids = random.Random(12345).sample(ids, min(pool, len(ids)))
        if cache and os.path.exists(cache):
            z = np.load(cache)
            assert list(z["ids"]) == ids, "nn cache built for a different pool"
            emb = z["emb"]
        else:
            emb = []
            for s0 in range(0, len(ids), bs):
                ims = []
                for iid in ids[s0 : s0 + bs]:
                    im = open_image(self.split, self.files[iid])
                    im.thumbnail((self.size, self.size))
                    ims.append(im)
                emb.append(sig.image_embeds(ims))
                if (s0 // bs) % 20 == 0:
                    print(f"nn pool embed {s0}/{len(ids)}", flush=True)
            emb = np.concatenate(emb).astype("float32")
            if cache:
                np.savez(cache, ids=np.array(ids), emb=emb)
        self.nn_ids, self.nn_emb = ids, emb

    def sample(self, B, nn_topk=0):
        if self.mode == "nn":
            i = self.rng.randrange(len(self.nn_ids))
            sim = self.nn_emb @ self.nn_emb[i]
            order = [int(j) for j in np.argsort(-sim) if int(j) != i][: max(B - 1, nn_topk)]
            pick = order[: B - 1] if nn_topk <= B - 1 else self.rng.sample(order, B - 1)
            ids = [self.nn_ids[i]] + [self.nn_ids[j] for j in pick]
        elif self.mode == "category":
            cats = [c for c, v in self.by_cat.items() if len(v) >= B]
            ids = self.rng.sample(self.by_cat[self.rng.choice(cats)], B)
        else:
            ids = self.rng.sample(self.ids, B)
        ims = []
        for iid in ids:
            im = open_image(self.split, self.files[iid])
            im.thumbnail((self.size, self.size))
            ims.append(im)
        return ids, ims
